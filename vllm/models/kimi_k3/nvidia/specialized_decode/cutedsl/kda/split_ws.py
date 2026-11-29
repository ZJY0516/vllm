# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split wide-row deferred RecoverSSM verify (KdaSplitWS): KdaFusedWS's per-item
math (see `fused_ws`, copied verbatim per item) as two kernels instead of one
persistent warp-specialized kernel, for wide steps (many (request, head) items):

- **prep kernel**, one CTA (128 threads, thread c = channel c) per item: the
  convolution, SiLU, norms, F_B gate projection, decays, chunk vectors, replay
  keys and pair products into the item's operand block (layout `block_layout`),
  the conv state update and the key / gate records. The F_B, conv and dt weights,
  the conv window and the old records are loaded before the grid dependency wait;
  only the projected rows wait for the producer of this step.
- **scan kernel**, one CTA (256 threads) per item, two per SM: the item's state
  page by bulk copy (before the grid dependency wait: the page does not depend on
  the prep), then the operand block; the replay and the checkpoint (staged in the
  shared page, one bulk store), the 2q dot products, the q x q substitution, the
  corrections, the gated RMSNorm and the outputs.

Same operands, the same instructions per item and the same reduction orders as
KdaFusedWS: every output (conv state, state checkpoint, outputs, corrections, key
/ gate records) is bitwise equal. With one item in flight per SM KdaFusedWS's
prep and scan phases do not overlap across items; here the many CTAs per SM hide
the per-item latency (B300 serving, TP8, q6, 4 replayed tokens: 24.5 / 30.5 /
32.9 / 43.1 us per layer at R28 / R40 / R48 / R64 vs 30.9 / 41.3 / 42.2 / 56.8
for KdaFusedWS).

The operand blocks live in a global workspace `blocks` [items, block_bytes]
(uint8), passed after the op's own operands (see prepared.executable). Variants:
KdaSplitWS stages each block in shared memory and writes it with one bulk store
(fewer prep CTAs per SM); KdaSplitWSGlobal writes it straight to global memory
(six prep CTAs per SM), faster at 577-900 items on B300."""

import math

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from ..common.primitives import (
    alloc,
    asm,
    at,
    copy_g2s,
    fma,
    fma2,
    launch,
    mma_into,
    scatter_reduce,
    view,
    wait,
    zeros,
)
from .fused import a_index, b_index, pair_count
from .fused_ws import COPY_BYTES, META, PAGE_BYTES, K, KdaFusedWS, load_shared_f32x4
from .kernel import mul_rn, reciprocal, sqrt_approx, triton_exp, triton_sigmoid
from .specialized import fence_async_shared, load_shared_u32x2, store_bulk, sync_threads
from .wide import load_weight_bf16x4

# As fused_ws: scan thread (g, l) holds rows g + 32 r, keys 4 (l + 8 c) + [0, 4).
ROWS, LANES, CHUNKS = 4, 8, 4
PREP_THREADS, GROUP_THREADS = 128, 256
SCAN_MIN_BLOCKS = 2


@asm()
def store_shared_f32x4(pointer, values):
    return (
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        (pointer, *values),
    )


@asm()
def wait_bulk_all():
    """Every issued bulk store of this thread has completed (written)."""
    return "cp.async.bulk.wait_group 0;", "~{memory}", ()


def block_layout(tokens, rq):
    """(name, byte offset, dtype, shape) of each part of one item's operand block
    (16-byte aligned parts) and the block's size in bytes."""
    p2 = 1 << (pair_count(tokens) - 1).bit_length()
    parts = [
        ("xv", Float32, (1, 2 * tokens, K)),
        ("kp", Float32, (1, rq, K)),
        ("dn", Float32, (1, K)),
        ("u", Float32, (1, rq, K)),
        ("v", Float32, (1, tokens, K)),
        ("g", BFloat16, (1, tokens, K)),
        ("beta", Float32, (1, 8)),
        ("pr", Float32, (1, p2)),
        ("meta", Int32, (1, META)),
    ]
    out, off = [], 0
    for name, dt, shape in parts:
        n = 1
        for d in shape:
            n *= d
        out.append((name, off, dt, shape))
        off += -(-(n * (dt.width // 8)) // 16) * 16
    return out, off


class KdaSplitWS(KdaFusedWS):
    """`items` (request, head) items; `blocks` (operand after the op's own) is the
    operand-block workspace [items, block_bytes] (uint8)."""

    # Shared-memory operand block (bulk-stored), prep CTAs per SM, and whether the
    # second F_B weight half is loaded before the grid dependency wait.
    GLOBAL_BLOCK, PREP_MIN_BLOCKS, EARLY_FB2 = False, 4, True

    def __init__(
        self, heads, tokens, gate_mode, has_bias, conv_dim_first, window, items, rq
    ):
        super().__init__(
            heads, tokens, gate_mode, has_bias, conv_dim_first, window, items
        )
        self.items, self.rq = items, rq
        self.parts, self.block_bytes = block_layout(tokens, rq)

    @cute.jit
    def __call__(self, *args):
        launch(
            self.prep_kernel,
            args,
            self.items,
            PREP_THREADS,
            min_blocks_per_mp=self.PREP_MIN_BLOCKS,
        )
        launch(
            self.scan_kernel,
            args,
            self.items,
            GROUP_THREADS,
            min_blocks_per_mp=SCAN_MIN_BLOCKS,
        )

    @cute.jit
    def block_views(self, base):
        """Row-major views (as `alloc`), not CuTe's default column-major layout."""
        out = []
        for _, off, dt, shape in self.parts:
            stride = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
            out.append(view(base, off, dt, shape, stride))
        return tuple(out)

    # ------------------------------------------------------------------ prep kernel
    @cute.kernel
    def prep_kernel(self, args):
        conv_state, blocks = args[3], args[22]
        T: cutlass.Constexpr = self.tokens
        RQ: cutlass.Constexpr = args[18].shape[2]
        tid, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        if cutlass.const_expr(self.GLOBAL_BLOCK):
            ops = self.block_views(at(blocks, item, 0))
        else:
            raw = alloc(smem, Uint8, self.block_bytes, align=128)
            ops = self.block_views(raw.iterator)
        conv_type: cutlass.Constexpr = conv_state.element_type
        if cutlass.const_expr(self.conv_dim_first):
            convs = alloc(smem, conv_type, (3, K * self.window), align=16)
        else:
            convs = alloc(smem, conv_type, (3, 3 * K), align=16)
        xs = alloc(smem, BFloat16, (T, 3, K), align=16)
        gs = alloc(smem, BFloat16, (T, K), align=16)
        fas = alloc(smem, BFloat16, (T, K), align=16)
        kgs = alloc(smem, BFloat16, (RQ, 2 * K), align=16)
        us = alloc(smem, Float32, (RQ, K), align=16)
        sums = alloc(smem, Float32, (32, 4))
        psums = alloc(smem, Float32, (64, 4))
        staging = (convs, xs, gs, fas, sums, psums, kgs, us)
        head, request, slot, rec, n, offset = self.item_info(args, Int32(item))
        if slot > 0:
            self.stage_conv(args, convs, tid, head, slot, offset)
            if rec >= 0:
                self.stage_records(args, kgs, us, tid, head, rec)
        cute.arch.cp_async_commit_group()
        self.prep_item(args, tid, Int32(item), staging, ops)
        if cutlass.const_expr(not self.GLOBAL_BLOCK):
            fence_async_shared()
            sync_threads(1, PREP_THREADS)
            if tid == 0:
                store_bulk(at(blocks, item, 0), raw.iterator, self.block_bytes)
                wait_bulk_all()
        else:
            if cutlass.const_expr(self.conv_dim_first):  # noqa: SIM102
                if tid == 0:
                    wait_bulk_all()

    @cute.jit
    def prep_item(self, args, p, item, staging, ops):
        x, weights, bias, conv_state, f_a, beta, a_log, dt_bias, slots = args[:9]
        state, output, gate, norm_weight, lower_bound, scale, eps, f_b = args[9:17]
        key_gates = args[19]
        xv_s, kp_s, dn_s, u_s, v_s, g_s, beta_s, pr_s, meta = ops
        convs, xs, gs, fas, sums, psums, kgs, us = staging
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        RQ: cutlass.Constexpr = args[18].shape[2]
        NP: cutlass.Constexpr = pair_count(T)
        P2: cutlass.Constexpr = 1 << (NP - 1).bit_length()
        NS: cutlass.Constexpr = 1 << (2 * T + RQ - 1).bit_length()  # norms
        dim: cutlass.Constexpr = H * K
        lane, warp = p % 32, p // 32
        group_id, quarter = lane >> 2, lane & 3
        c = p
        bar = 1
        conv_type: cutlass.Constexpr = conv_state.element_type
        head, request, slot, rec, n, offset = self.item_info(args, item)
        token = request * T
        blk = 0
        wr = cute.make_rmem_tensor((8, 4), Uint32)
        wr2 = cute.make_rmem_tensor((8, 4), Uint32)
        for chunk in cutlass.range_constexpr(8):
            feature = head * K + 32 * warp + group_id
            col = 16 * chunk + 4 * quarter
            low = load_weight_bf16x4(at(f_b, feature, col))
            high = load_weight_bf16x4(at(f_b, feature + 8, col))
            wr[chunk, 0], wr[chunk, 2] = low
            wr[chunk, 1], wr[chunk, 3] = high
        if cutlass.const_expr(self.EARLY_FB2):
            for chunk in cutlass.range_constexpr(8):
                feature = head * K + 32 * warp + 16 + group_id
                col = 16 * chunk + 4 * quarter
                low = load_weight_bf16x4(at(f_b, feature, col))
                high = load_weight_bf16x4(at(f_b, feature + 8, col))
                wr2[chunk, 0], wr2[chunk, 2] = low
                wr2[chunk, 1], wr2[chunk, 3] = high
        all_coeff = [
            [Float32(weights[part_, i, head * K + c]) for i in range(4)]
            for part_ in range(3)
        ]
        dts = [
            [
                Float32(dt_bias[head * K + 32 * warp + 16 * m_ + group_id + 8 * h_])
                for h_ in range(2)
            ]
            for m_ in range(2)
        ]
        dt_c_pre = Float32(dt_bias[head * K + c])
        a_pre = triton_exp(Float32(a_log[head]))
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if slot > 0:
            self.stage_rows(args, xs, gs, fas, p, head, request)
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        sync_threads(bar, PREP_THREADS)
        if slot > 0:
            beta_value = Float32(0)
            if p < T:
                beta_value = Float32(beta[token + p, head])
            a = a_pre

            # Convolution + SiLU of q, k, v (thread c: channel c of each part).
            values = cute.make_rmem_tensor((3, T), Float32)
            conv_page = conv_state[Int64(slot), None, None]
            for part in cutlass.range_constexpr(3):
                channel = part * dim + head * K + c
                taps = cute.make_rmem_tensor(3, conv_type)
                for t in cutlass.range_constexpr(3):
                    if cutlass.const_expr(self.conv_dim_first):
                        taps[t] = convs[part, c * self.window + offset + t]
                    else:
                        taps[t] = convs[part, t * K + c]
                coeff = all_coeff[part]
                inputs = [xs[t, part, c] for t in range(T)]
                for t in cutlass.range_constexpr(T):
                    accum = Float32(0)
                    if cutlass.const_expr(self.has_bias):
                        accum = Float32(bias[channel])
                    for i in cutlass.range_constexpr(4):
                        tap = t + i
                        term = taps[tap] if tap < 3 else inputs[tap - 3]
                        accum = fma(Float32(term), coeff[i], accum)
                    values[part, t] = self.silu(accum)
                if cutlass.const_expr(self.conv_dim_first):
                    row = c * self.window
                    convs[part, row] = conv_type(taps[1])
                    convs[part, row + 1] = conv_type(taps[2])
                    for t in cutlass.range_constexpr(T):
                        convs[part, row + 2 + t] = conv_type(inputs[t])
                else:
                    conv_page[channel, 0] = conv_type(taps[1])
                    conv_page[channel, 1] = conv_type(taps[2])
                    for t in cutlass.range_constexpr(T):
                        conv_page[channel, 2 + t] = conv_type(inputs[t])
            if cutlass.const_expr(self.conv_dim_first):
                fence_async_shared()
            for t in cutlass.range_constexpr(T):
                v_s[blk, t, c] = values[2, t]
                g_s[blk, t, c] = gs[t, c]
            # The old records (staged) are read; the new key records go out.
            old_keys = cute.make_rmem_tensor(RQ, Float32)
            old_gates = cute.make_rmem_tensor(RQ, Float32)
            for t in cutlass.range_constexpr(RQ):
                live_t = t < n
                old_keys[t] = Float32(0)
                old_gates[t] = Float32(0)
                u_old = Float32(0)
                if live_t:
                    old_keys[t] = Float32(kgs[t, c])
                    old_gates[t] = Float32(kgs[t, K + c])
                    u_old = us[t, c]
                u_s[blk, t, c] = u_old
            if rec >= 0:
                for t in cutlass.range_constexpr(T):
                    key_gates[rec, head, t, c] = BFloat16(values[1, t])

            # q, k and old key norms (one reduction).
            squares = [Float32(0) for _ in range(NS)]
            for t in cutlass.range_constexpr(T):
                squares[2 * t] = values[0, t] * values[0, t]
                squares[2 * t + 1] = values[1, t] * values[1, t]
            for t in cutlass.range_constexpr(RQ):
                squares[2 * T + t] = old_keys[t] * old_keys[t]
            self.block_sums(squares, sums, p, NS)

            # Gate projection: the decays (into the chunk vector rows) and raw
            # gates (records).
            for m in cutlass.range_constexpr(2):
                if cutlass.const_expr(m == 1):
                    if cutlass.const_expr(self.EARLY_FB2):
                        for chunk in cutlass.range_constexpr(8):
                            for e_ in cutlass.range_constexpr(4):
                                wr[chunk, e_] = wr2[chunk, e_]
                    else:
                        for chunk in cutlass.range_constexpr(8):
                            feature = head * K + 32 * warp + 16 + group_id
                            col = 16 * chunk + 4 * quarter
                            low = load_weight_bf16x4(at(f_b, feature, col))
                            high = load_weight_bf16x4(at(f_b, feature + 8, col))
                            wr[chunk, 0], wr[chunk, 2] = low
                            wr[chunk, 1], wr[chunk, 3] = high
                chains: cutlass.Constexpr = 4 if self.gate_mode == 1 else 1
                acc = zeros((chains, 4), Float32)
                for chunk in cutlass.range_constexpr(8):
                    chain: cutlass.Constexpr = chunk // 2 if self.gate_mode == 1 else 0
                    wa = tuple(wr[chunk, e] for e in range(4))
                    ab = load_shared_u32x2(
                        at(fas, group_id % T, 16 * chunk + 4 * quarter)
                    )
                    mma_into(acc[chain, None], wa, ab, bf16=True)
                for e in cutlass.range_constexpr(4):
                    t = 2 * quarter + e % 2
                    feature = 32 * warp + 16 * m + group_id + 8 * (e // 2)
                    value = acc[0, e]
                    if cutlass.const_expr(self.gate_mode == 1):
                        value = Float32(0) + (
                            ((value + acc[1, e]) + acc[2, e]) + acc[3, e]
                        )
                    raw_g = Float32(BFloat16(value))
                    if t < T:
                        dt = dts[m][e // 2]
                        xv_s[blk, t, feature] = self.decay(a, raw_g, dt, lower_bound)
                        if rec >= 0:
                            key_gates[rec, head, t, K + feature] = BFloat16(raw_g)
            if p < T:
                beta_s[blk, p] = triton_sigmoid(beta_value)
            dt_c = dt_c_pre
            old_decays = cute.make_rmem_tensor(RQ, Float32)
            for t in cutlass.range_constexpr(RQ):
                old_decays[t] = self.decay(a, old_gates[t], dt_c, lower_bound)
            sync_threads(bar, PREP_THREADS)  # norm sums, decays
            if cutlass.const_expr(self.conv_dim_first):  # noqa: SIM102
                if p == 0:
                    size: cutlass.Constexpr = K * self.window * conv_type.width // 8
                    for part in cutlass.range_constexpr(3):
                        channel0 = part * dim + head * K
                        store_bulk(at(conv_page, channel0, 0), at(convs, part, 0), size)

            # Normalized q, k; the chunk vectors (over this channel's decays).
            ds = cute.make_rmem_tensor(T, Float32)
            for t in cutlass.range_constexpr(T):
                ds[t] = xv_s[blk, t, c]
            qs = cute.make_rmem_tensor(T, Float32)
            ks = cute.make_rmem_tensor(T, Float32)
            gamma = Float32(1)
            for t in cutlass.range_constexpr(T):
                qn = self.quad_sum(sums[2 * t, None]) + 1.0e-6
                kn = self.quad_sum(sums[2 * t + 1, None]) + 1.0e-6
                fq = reciprocal(sqrt_approx(qn))
                fk = reciprocal(sqrt_approx(kn))
                qs[t] = mul_rn(mul_rn(values[0, t], fq), scale)
                ks[t] = mul_rn(values[1, t], fk)
                gamma = gamma * ds[t]
                xv_s[blk, t, c] = gamma * ks[t]
                xv_s[blk, T + t, c] = gamma * qs[t]
            # The replay keys (zero past n) and D_n.
            fd = Float32(1)
            for r in cutlass.range_constexpr(RQ):
                t = RQ - 1 - r
                weighted = Float32(0)
                if t < n:
                    total = self.quad_sum(sums[2 * T + t, None])
                    kn_old = old_keys[t] * cute.math.rsqrt(total + Float32(1e-6))
                    weighted = kn_old * fd
                    fd = fd * old_decays[t]
                kp_s[blk, t, c] = weighted
            dn_s[blk, c] = fd
            # The pair products, 32 at a time.
            for g in cutlass.range_constexpr(-(-P2 // 32)):
                size_g: cutlass.Constexpr = min(32, P2)
                products = [Float32(0) for _ in range(size_g)]
                for s in cutlass.range_constexpr(T):
                    p_st = Float32(1)
                    for t in cutlass.range_constexpr(s, T):
                        if cutlass.const_expr(t > s):
                            p_st = p_st * ds[t]
                        weighted = ks[s] * p_st
                        if cutlass.const_expr(t > s):
                            idx = a_index(t, s)
                            if cutlass.const_expr(32 * g <= idx < 32 * g + size_g):
                                products[idx - 32 * g] = weighted * ks[t]
                        idx = b_index(T, t, s)
                        if cutlass.const_expr(32 * g <= idx < 32 * g + size_g):
                            products[idx - 32 * g] = weighted * qs[t]
                total, selected = scatter_reduce(products, lane, size_g)
                if lane % (32 // size_g) == 0:
                    psums[32 * g + selected, warp] = total
            sync_threads(bar, PREP_THREADS)
            if p < P2:
                pr_s[blk, p] = self.quad_sum(psums[p, None])
            if p == 0:
                meta[blk, 0] = 1
                meta[blk, 1] = request
                meta[blk, 2] = head
                meta[blk, 3] = token
                meta[blk, 4] = n
                meta[blk, 5] = rec
                meta[blk, 6] = slot
        else:
            if p == 0:
                meta[blk, 0] = 0
            for t in cutlass.range_constexpr(T):
                output[token + t, head * K + c] = BFloat16(0)

    # ------------------------------------------------------------------ scan kernel
    @cute.kernel
    def scan_kernel(self, args):
        state, corrections, blocks = args[9], args[18], args[22]
        T: cutlass.Constexpr = self.tokens
        RQ: cutlass.Constexpr = corrections.shape[2]
        t_g, _, _ = cute.arch.thread_idx()
        item, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        page = alloc(smem, Float32, K * K, align=1024)
        raw = alloc(smem, Uint8, self.block_bytes, align=128)
        dots = alloc(smem, Float32, (K, 2 * T + 1))
        out_sums = alloc(smem, Float32, (2, 8, 4))
        bars = smem.allocate(cutlass.Uint64, 1)
        full = bars
        ops = self.block_views(raw.iterator)
        xv_s, kp_s, dn_s, u_s, v_s, g_s, beta_s, pr_s, meta = ops
        head, request = Int32(item) % self.heads, Int32(item) // self.heads
        slot = Int32(args[8][request, 0])
        if t_g == 0:
            cute.arch.mbarrier_init(full, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if t_g == 0:
            page_bytes = Int32(0)
            if slot > 0:
                page_bytes = Int32(PAGE_BYTES)
            cute.arch.mbarrier_arrive_and_expect_tx(full, page_bytes + self.block_bytes)
            if slot > 0:
                source = state[Int64(slot), None, None, None]
                for i in cutlass.range_constexpr(PAGE_BYTES // COPY_BYTES):
                    rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
                    copy_g2s(
                        page.iterator + i * rows * K,
                        at(source, head, i * rows, 0),
                        COPY_BYTES,
                        full,
                    )
        cute.arch.griddepcontrol_wait()
        if t_g == 0:
            copy_g2s(raw.iterator, at(blocks, item, 0), self.block_bytes, full)
        cute.arch.griddepcontrol_launch_dependents()
        lane_in, base_row = t_g % LANES, t_g // LANES
        nw = args[12][t_g % K]
        b = 0
        j = 0
        wait(full, 0, scope="cta")
        history = cute.make_rmem_tensor((ROWS, CHUNKS, 4), Float32)
        for r in cutlass.range_constexpr(ROWS):
            for c in cutlass.range_constexpr(CHUNKS):
                row = base_row + 32 * r
                values = load_shared_f32x4(
                    page.iterator + row * K + 4 * (lane_in + LANES * c)
                )
                for e in cutlass.range_constexpr(4):
                    history[r, c, e] = values[e]
        if meta[b, 0] != 0:
            head, token, n = meta[b, 2], meta[b, 3], meta[b, 4]
            rec, slot = meta[b, 5], meta[b, 6]
            destination = state[Int64(slot), None, None, None]
            # Replay: S_n = S_0 D_n + sum_t u_t (kn_t P_t), stored when n > 0.
            u = cute.make_rmem_tensor((ROWS, RQ), Float32)
            for r in cutlass.range_constexpr(ROWS):
                for t in cutlass.range_constexpr(RQ):
                    u[r, t] = u_s[b, t, base_row + 32 * r]
            for c in cutlass.range_constexpr(CHUNKS):
                key = 4 * (lane_in + LANES * c)
                d4 = load_shared_f32x4(at(dn_s, b, key))
                final = zeros((ROWS, 4), Float32)
                for t in cutlass.range_constexpr(RQ):
                    k4 = load_shared_f32x4(at(kp_s, b, t, key))
                    for r in cutlass.range_constexpr(ROWS):
                        for pp in cutlass.range_constexpr(2):
                            pair = fma2(
                                (u[r, t], u[r, t]),
                                (k4[2 * pp], k4[2 * pp + 1]),
                                (final[r, 2 * pp], final[r, 2 * pp + 1]),
                            )
                            final[r, 2 * pp], final[r, 2 * pp + 1] = pair
                for r in cutlass.range_constexpr(ROWS):
                    for pp in cutlass.range_constexpr(2):
                        pair = fma2(
                            (history[r, c, 2 * pp], history[r, c, 2 * pp + 1]),
                            (d4[2 * pp], d4[2 * pp + 1]),
                            (final[r, 2 * pp], final[r, 2 * pp + 1]),
                        )
                        history[r, c, 2 * pp], history[r, c, 2 * pp + 1] = pair
                    store_shared_f32x4(
                        page.iterator + (base_row + 32 * r) * K + key,
                        [history[r, c, e] for e in range(4)],
                    )
            # The checkpoint (staged in the shared page): one bulk store.
            fence_async_shared()
            sync_threads(4, GROUP_THREADS)
            if t_g == 0:  # noqa: SIM102
                if n > 0:
                    store_bulk(at(destination, head, 0, 0), page.iterator, PAGE_BYTES)
            # The 2q dot products of each row, two rows at a time.
            for half in cutlass.range_constexpr(2):
                acc = zeros((2, 2 * T, 2), Float32)
                for c in cutlass.range_constexpr(CHUNKS):
                    key = 4 * (lane_in + LANES * c)
                    for jj in cutlass.range_constexpr(2 * T):
                        x4 = load_shared_f32x4(at(xv_s, b, jj, key))
                        for rr in cutlass.range_constexpr(2):
                            r = 2 * half + rr
                            for pp in cutlass.range_constexpr(2):
                                pair = fma2(
                                    (
                                        history[r, c, 2 * pp],
                                        history[r, c, 2 * pp + 1],
                                    ),
                                    (x4[2 * pp], x4[2 * pp + 1]),
                                    (acc[rr, jj, 0], acc[rr, jj, 1]),
                                )
                                acc[rr, jj, 0], acc[rr, jj, 1] = pair
                for rr in cutlass.range_constexpr(2):
                    red = [Float32(0) for _ in range(16)]
                    for jj in cutlass.range_constexpr(2 * T):
                        red[jj] = acc[rr, jj, 0] + acc[rr, jj, 1]
                    selected = Int32(0)
                    size = 16
                    for offset in (4, 2, 1):
                        size //= 2
                        upper = (lane_in & offset) != 0
                        for i in cutlass.range_constexpr(size):
                            send = red[i] if upper else red[i + size]
                            keep = red[i + size] if upper else red[i]
                            red[i] = keep + cute.arch.shuffle_sync_bfly(send, offset)
                        if upper:
                            selected += size
                    row = base_row + 32 * (2 * half + rr)
                    for i in cutlass.range_constexpr(2):
                        if selected + i < 2 * T:
                            dots[row, selected + i] = red[i]
            sync_threads(3, GROUP_THREADS)
            # Per row (thread t_g < 128): the q x q substitution and the outputs
            # (into the block's chunk vectors, read by now).
            if t_g < K:
                us_new = zeros(T, Float32)
                for t in cutlass.range_constexpr(T):
                    total = dots[t_g, t]
                    for s in cutlass.range_constexpr(t):
                        total = fma(pr_s[b, a_index(t, s)], us_new[s], total)
                    us_new[t] = (v_s[b, t, t_g] - total) * beta_s[b, t]
                for t in cutlass.range_constexpr(T):
                    o = dots[t_g, T + t]
                    for s in cutlass.range_constexpr(t + 1):
                        o = fma(pr_s[b, b_index(T, t, s)], us_new[s], o)
                    xv_s[b, t, t_g] = Float32(BFloat16(o))
                    if rec >= 0:
                        corrections[rec, head, t, t_g] = us_new[t]
            self.epilogue(args, t_g, j, b, head, token, xv_s, g_s,
                          out_sums[j % 2, None, None], nw)  # fmt: skip
        if t_g == 0:
            wait_bulk_all()


class KdaSplitWSGlobal(KdaSplitWS):
    """Operand blocks written straight to global memory, six prep CTAs per SM."""

    GLOBAL_BLOCK, PREP_MIN_BLOCKS, EARLY_FB2 = True, 6, False
