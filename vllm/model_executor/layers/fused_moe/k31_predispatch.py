# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-dispatch (M1, opt-in K31_M1=1): the dispatch head of a DeepGEMM NVFP4 MegaMoE launch as its own early kernel.

Right after the router top-k (and the route stage of the input staging, which writes the mapped ids into the symmetric
buffer), one CTA on a side stream does what the head of the MegaMoE kernel does before its token pulls:
  - assigns every (token, top-k) of this rank a slot in its expert's list from this rank and writes the source index
    into the destination rank's workspace,
  - writes this rank's per-expert counts into every destination's [source rank][local expert] table,
  - passes the before-pull NVLink barrier (the same barrier and sequence slot the kernel would use),
  - publishes the receive totals with the arrival tag the kernel's scheduler waits for,
  - bumps the epoch and leaves `kK31PreBit | epoch` for the MegaMoE kernel of this launch (header patched by
    patch_m1.py), which then starts at the token pulls.
The kernel overlaps the latent down projection and the shared expert. It changes which slot a token takes inside its
expert's list (as any order of the stock kernel's block atomics may), not what any token computes.

K31_M1C=1: `predispatch_route` also does the route stage of the input staging in the same kernel (what
prepare_megamoe's route stage does without an EPLB map: the router's ids as int64 and its fp32 weights into the
symmetric buffer, a padding token unrouted with id -1 and weight 0), so the route kernel and its launch gap leave the
path to the MegaMoE kernel. `predispatch` (staged ids) is unchanged.

With EPLB, `predispatch_route` also takes the layer's EPLB state and does what the route stage's
eplb_map_and_record does: a valid logical id picks its replica by the Knuth multiplicative hash of the token index,
maps to the physical id, and a recorded (enabled, in range, unpadded) token adds 1 to that expert's load.
"""
import functools
import os

import torch

_HEADER_MARK = "kK31PreWordIdx"

_CPP = ("void k31_predispatch(torch::Tensor topk_idx, int64_t num_tokens, std::vector<int64_t> peers, int64_t rank);\n"
        "void k31_predispatch_route(torch::Tensor topk_idx, torch::Tensor topk_weights_out, torch::Tensor ids, "
        "torch::Tensor weights, c10::optional<torch::Tensor> padding, int64_t num_tokens, std::vector<int64_t> peers, "
        "int64_t rank, c10::optional<torch::Tensor> eplb_map, c10::optional<torch::Tensor> eplb_replicas, "
        "c10::optional<torch::Tensor> eplb_load, c10::optional<torch::Tensor> eplb_record, "
        "c10::optional<torch::Tensor> eplb_unpadded, int64_t num_logical, int64_t map_stride, int64_t num_physical);\n")

_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>  // not ATen/cuda/CUDAContext.h: the image has no cusparse.h
#include <c10/cuda/CUDAException.h>
#include <vector>

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/ptx/ld_st.cuh>

using namespace deep_gemm;

// Same spare words as the patched MegaMoE header (patch_m1.py)
constexpr uint32_t kK31PreWordIdx = layout::MegaMoESignals::kNumMaxExperts - 1;
constexpr uint32_t kK31EpochWordIdx = layout::MegaMoESignals::kNumMaxExperts - 2;
constexpr uint32_t kK31XReadyBaseIdx = layout::MegaMoESignals::kNumMaxExperts - 128;
constexpr uint64_t kK31PreBit = 1ull << 62;

// Enumerators (prvalues): the layout constructors take `const uint32_t&`, which would odr-use host constexprs
enum : uint32_t {
    kNumRanks = @RANKS@, kNumExperts = @EXPERTS@, kNumTopk = @TOPK@,
    kNumMaxTokensPerRank = @MAXT@, kNumMainSMs = @SMS@, kNumThreads = 512,
    kNumExpertsPerRank = kNumExperts / kNumRanks,
    kBeforeDispatchPullBarrierTag = 1,
};
static_assert(kNumExperts <= kK31XReadyBaseIdx and kNumRanks <= 32, "M1 spare words");

// The route stage's EPLB state (map == nullptr: no EPLB). Integer element widths: 1, 4 or 8 bytes.
struct K31Eplb {
    const void* map; const void* replicas; void* load; const void* record; const void* unpadded;
    int64_t map_stride, num_logical, num_physical;
    int map_bytes, rep_bytes, load_bytes, rec_bytes, unp_bytes;
};

__device__ __forceinline__ int64_t k31_ld_int(const void* p, const int64_t i, const int bytes) {
    if (bytes == 8) return static_cast<const int64_t*>(p)[i];
    if (bytes == 4) return static_cast<int64_t>(static_cast<const int32_t*>(p)[i]);
    return static_cast<int64_t>(static_cast<const uint8_t*>(p)[i]);
}

template <typename id_t, bool kRoute>
__global__ void __launch_bounds__(kNumThreads, 1)
k31_mega_predispatch_kernel(int64_t* topk_idx, float* topk_weights_out, const id_t* route_ids,
                            const float* route_weights, const bool* route_padding, const uint32_t num_tokens,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                            const __grid_constant__ K31Eplb eplb) {
#if defined(__CUDA_ARCH__)  // SymBuffer's map/get_base_ptr exist only in the device pass
    const auto workspace = layout::Workspace(sym_buffer.get_base_ptr(), kNumRanks, kNumExperts,
                                             kNumMaxTokensPerRank, kNumTopk, 0);
    const uint32_t thread_idx = threadIdx.x;
    __shared__ uint32_t count[kNumExperts];
    for (uint32_t i = thread_idx; i < kNumExperts; i += kNumThreads)
        count[i] = 0;
    __syncthreads();

    // Slots and source indices: this CTA claims all of this rank's slots, so each list is 0 .. n - 1
    for (uint32_t i = thread_idx; i < num_tokens * kNumTopk; i += kNumThreads) {
        int expert_idx;
        if constexpr (kRoute) {
            // Route stage (no EPLB map): ids as int64 and fp32 weights into the symmetric buffer; a padding
            // token is unrouted (id -1, weight 0)
            const bool padding = route_padding != nullptr and route_padding[i / kNumTopk];
            int64_t id = padding ? int64_t(-1) : static_cast<int64_t>(route_ids[i]);
            if (eplb.map != nullptr) {
                // EPLB: as eplb_map_and_record (the token index is this rank's local one)
                const int64_t token = static_cast<int64_t>(i / kNumTopk);
                int64_t physical = -1;
                if (id >= 0 and id < eplb.num_logical) {
                    const int64_t replicas = k31_ld_int(eplb.replicas, id, eplb.rep_bytes);
                    const int64_t hashed = (token * int64_t(2654435769)) & int64_t(0xFFFFFFFF);
                    physical = k31_ld_int(eplb.map, id * eplb.map_stride + hashed % replicas, eplb.map_bytes);
                }
                bool record = k31_ld_int(eplb.record, 0, eplb.rec_bytes) != 0 and physical >= 0 and
                              physical < eplb.num_physical;
                if (eplb.unpadded != nullptr)
                    record = record and token < k31_ld_int(eplb.unpadded, 0, eplb.unp_bytes);
                if (record) {
                    if (eplb.load_bytes == 8)
                        atomicAdd(static_cast<unsigned long long*>(eplb.load) + physical, 1ull);
                    else
                        atomicAdd(static_cast<int*>(eplb.load) + physical, 1);
                }
                id = physical;
            }
            topk_idx[i] = id;
            topk_weights_out[i] = padding ? 0.0f : route_weights[i];
            expert_idx = static_cast<int>(id);
        } else {
            expert_idx = static_cast<int>(topk_idx[i]);
        }
        if (expert_idx >= 0) {
            const auto dst_slot_idx = atomicAdd_block(count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            *sym_buffer.map(dst_ptr, expert_idx / kNumExpertsPerRank) = i;
        }
    }
    __syncthreads();

    // This rank's counts into every destination's [source rank][local expert] table
    for (uint32_t i = thread_idx; i < kNumExperts; i += kNumThreads)
        *sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, i % kNumExpertsPerRank),
                        i / kNumExpertsPerRank) = static_cast<uint64_t>(count[i]);
    __syncthreads();

    // The before-pull NVLink barrier of this launch (the MegaMoE kernel skips it when pre-dispatched)
    comm::nvlink_barrier<kNumRanks, 1, kNumThreads, 0, kBeforeDispatchPullBarrierTag>(
        workspace, sym_buffer, 0, thread_idx, []() { __syncthreads(); }, false, false);
    __syncthreads();

    // Receive totals with the arrival tag of the MegaMoE kernel's scheduler (compact dispatch)
    for (uint32_t i = thread_idx; i < kNumExpertsPerRank; i += kNumThreads) {
        uint64_t total = 0;
        #pragma unroll
        for (uint32_t j = 0; j < kNumRanks; ++ j)
            total += *workspace.get_expert_recv_count_ptr(j, i);
        ptx::st_rel(workspace.get_expert_recv_count_sum_ptr(i),
                    (static_cast<uint64_t>(kNumMainSMs * kNumRanks) << 32) | total);
    }

    // Epoch of this launch and the pre-dispatched word for the MegaMoE kernel
    if (thread_idx == 0) {
        auto* words = workspace.signals->expert_send_count;
        const uint64_t epoch = words[kK31EpochWordIdx] + 1;
        words[kK31EpochWordIdx] = epoch;
        words[kK31PreWordIdx] = kK31PreBit | epoch;
    }
#endif
}

void k31_predispatch(torch::Tensor topk_idx, int64_t num_tokens, std::vector<int64_t> peers, int64_t rank) {
    TORCH_CHECK(topk_idx.scalar_type() == torch::kInt64 and topk_idx.is_contiguous());
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    K31Eplb no_eplb{};
    k31_mega_predispatch_kernel<int64_t, false><<<1, kNumThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        topk_idx.data_ptr<int64_t>(), nullptr, nullptr, nullptr, nullptr, static_cast<uint32_t>(num_tokens), sym_buffer,
        no_eplb);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_predispatch_route(torch::Tensor topk_idx, torch::Tensor topk_weights_out, torch::Tensor ids,
                           torch::Tensor weights, c10::optional<torch::Tensor> padding, int64_t num_tokens,
                           std::vector<int64_t> peers, int64_t rank, c10::optional<torch::Tensor> eplb_map,
                           c10::optional<torch::Tensor> eplb_replicas, c10::optional<torch::Tensor> eplb_load,
                           c10::optional<torch::Tensor> eplb_record, c10::optional<torch::Tensor> eplb_unpadded,
                           int64_t num_logical, int64_t map_stride, int64_t num_physical) {
    K31Eplb eplb{};
    if (eplb_map.has_value()) {
        auto int_bytes = [](const torch::Tensor& t) {
            const auto st = t.scalar_type();
            TORCH_CHECK(st == torch::kInt64 or st == torch::kInt32 or st == torch::kUInt8 or st == torch::kBool,
                        "M1d EPLB tensors must be int64, int32, uint8 or bool");
            return static_cast<int>(t.element_size());
        };
        TORCH_CHECK(eplb_replicas.has_value() and eplb_load.has_value() and eplb_record.has_value());
        TORCH_CHECK(eplb_load->scalar_type() == torch::kInt64 or eplb_load->scalar_type() == torch::kInt32);
        TORCH_CHECK(eplb_map->is_contiguous() and eplb_replicas->is_contiguous() and eplb_load->is_contiguous());
        eplb.map = eplb_map->data_ptr();
        eplb.replicas = eplb_replicas->data_ptr();
        eplb.load = eplb_load->data_ptr();
        eplb.record = eplb_record->data_ptr();
        eplb.unpadded = eplb_unpadded.has_value() ? eplb_unpadded->data_ptr() : nullptr;
        eplb.map_stride = map_stride;
        eplb.num_logical = num_logical;
        eplb.num_physical = num_physical;
        eplb.map_bytes = int_bytes(*eplb_map);
        eplb.rep_bytes = int_bytes(*eplb_replicas);
        eplb.load_bytes = static_cast<int>(eplb_load->element_size());
        eplb.rec_bytes = int_bytes(*eplb_record);
        eplb.unp_bytes = eplb_unpadded.has_value() ? int_bytes(*eplb_unpadded) : 8;
    }
    TORCH_CHECK(topk_idx.scalar_type() == torch::kInt64 and topk_idx.is_contiguous());
    TORCH_CHECK(topk_weights_out.scalar_type() == torch::kFloat32 and topk_weights_out.is_contiguous());
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32 and weights.is_contiguous());
    TORCH_CHECK(ids.is_contiguous() and ids.numel() == num_tokens * kNumTopk and weights.numel() == ids.numel());
    TORCH_CHECK(topk_idx.numel() >= ids.numel() and topk_weights_out.numel() >= ids.numel());
    const bool* pad = nullptr;
    if (padding.has_value()) {
        TORCH_CHECK(padding->scalar_type() == torch::kBool and padding->is_contiguous() and padding->numel() >= num_tokens);
        pad = padding->data_ptr<bool>();
    }
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    if (ids.scalar_type() == torch::kInt32) {
        k31_mega_predispatch_kernel<int32_t, true><<<1, kNumThreads, 0, stream>>>(
            topk_idx.data_ptr<int64_t>(), topk_weights_out.data_ptr<float>(), ids.data_ptr<int32_t>(),
            weights.data_ptr<float>(), pad, static_cast<uint32_t>(num_tokens), sym_buffer, eplb);
    } else {
        TORCH_CHECK(ids.scalar_type() == torch::kInt64);
        k31_mega_predispatch_kernel<int64_t, true><<<1, kNumThreads, 0, stream>>>(
            topk_idx.data_ptr<int64_t>(), topk_weights_out.data_ptr<float>(), ids.data_ptr<int64_t>(),
            weights.data_ptr<float>(), pad, static_cast<uint32_t>(num_tokens), sym_buffer, eplb);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


_DG = None


def set_deep_gemm(module) -> None:
    """Use this DeepGEMM package (benches that load one by path) instead of vLLM's."""
    global _DG
    _DG = module


def _dg():
    if _DG is not None:
        return _DG
    from vllm.utils.deep_gemm import _import_deep_gemm

    return _import_deep_gemm()


def _include_dir() -> str:
    return os.path.join(os.path.dirname(_dg().__file__), "include")


def header_supports_m1() -> bool:
    """Whether the loaded DeepGEMM package has the patched (pre-dispatch aware) NVFP4 MegaMoE header."""
    path = os.path.join(_include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh")
    try:
        with open(path) as f:
            return _HEADER_MARK in f.read()
    except OSError:
        return False


@functools.cache
def _module(ranks: int, experts: int, topk: int, maxt: int, sms: int):
    from torch.utils.cpp_extension import load_inline

    src = (_CUDA.replace("@RANKS@", str(ranks)).replace("@EXPERTS@", str(experts)).replace("@TOPK@", str(topk))
           .replace("@MAXT@", str(maxt)).replace("@SMS@", str(sms)))
    inc = _include_dir()
    # Build for this GPU only (the image's arch list includes targets older than some PTX the headers carry)
    major, minor = torch.cuda.get_device_capability()
    old = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    try:
        return _load(src, inc, ranks, experts, topk, maxt, sms)
    finally:
        if old is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old


def _load(src, inc, ranks, experts, topk, maxt, sms):
    from torch.utils.cpp_extension import load_inline

    return load_inline(
        name=f"k31_mega_predispatch_m1d_r{ranks}_e{experts}_k{topk}_t{maxt}_s{sms}",
        cpp_sources=_CPP,
        cuda_sources=src,
        functions=["k31_predispatch", "k31_predispatch_route"],
        extra_include_paths=[inc],
        extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda",
                           "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                           "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"],
        extra_cflags=["-O2", "-std=c++20"],
        verbose=False,
    )


def predispatch(symm_buffer, num_tokens: int) -> None:
    """Launch the early dispatch kernel on the current stream for this rank's `num_tokens` staged top-k ids."""
    dg = _dg()
    ranks = symm_buffer.group.size()
    mod = _module(ranks, symm_buffer.num_experts, symm_buffer.num_topk, symm_buffer.num_max_tokens_per_rank,
                  dg.get_num_sms())
    mod.k31_predispatch(symm_buffer.topk_idx, num_tokens, list(symm_buffer.handle.buffer_ptrs),
                        symm_buffer.group.rank())


def predispatch_route(symm_buffer, topk_ids, topk_weights, is_padding, num_tokens: int, eplb_args=None) -> bool:
    """The route stage (and, given `eplb_args` as prepare_megamoe's _eplb_kernel_args returns them, its EPLB
    map and load record) and the early dispatch of this launch in one kernel on the current stream.

    Returns False (nothing launched) when the inputs do not have the layout the kernel takes; the caller then runs the
    route stage and `predispatch` as before."""
    import torch

    t = num_tokens
    if (topk_ids.dtype not in (torch.int32, torch.int64) or topk_weights.dtype != torch.float32
            or tuple(topk_ids.shape) != (t, symm_buffer.num_topk) or topk_weights.shape != topk_ids.shape
            or not topk_ids.is_contiguous() or not topk_weights.is_contiguous()):
        return False
    idx_out, w_out = symm_buffer.topk_idx[:t], symm_buffer.topk_weights[:t]
    if (idx_out.dtype != torch.int64 or w_out.dtype != torch.float32 or not idx_out.is_contiguous()
            or not w_out.is_contiguous()):
        return False
    if is_padding is not None and (is_padding.dtype != torch.bool or not is_padding.is_contiguous()):
        return False
    dg = _dg()
    ranks = symm_buffer.group.size()
    mod = _module(ranks, symm_buffer.num_experts, symm_buffer.num_topk, symm_buffer.num_max_tokens_per_rank,
                  dg.get_num_sms())
    mapping = replicas = load = record = unpadded = None
    num_logical = map_stride = num_physical = 0
    if eplb_args is not None and eplb_args[0] is not None:
        mapping, replicas, load, record, unpadded, num_logical, map_stride, num_physical = eplb_args
        ints = (torch.int64, torch.int32, torch.uint8, torch.bool)
        if (mapping.dtype not in ints or replicas.dtype not in ints or load.dtype not in (torch.int64, torch.int32)
                or record.dtype not in ints or (unpadded is not None and unpadded.dtype not in ints)
                or not mapping.is_contiguous() or not replicas.is_contiguous() or not load.is_contiguous()):
            return False
    mod.k31_predispatch_route(idx_out, w_out, topk_ids, topk_weights,
                              None if is_padding is None else is_padding[:t], t,
                              list(symm_buffer.handle.buffer_ptrs), symm_buffer.group.rank(),
                              mapping, replicas, load, record, unpadded,
                              int(num_logical), int(map_stride), int(num_physical))
    return True
