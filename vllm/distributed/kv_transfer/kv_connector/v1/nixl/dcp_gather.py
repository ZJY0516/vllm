# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull KV from a non-DCP prefill into a token-interleaved DCP decode.

A DCP decode rank with `cp_kv_cache_interleave_size == 1` holds every
`dcp_size`-th token of a sequence, so the tokens it needs are spread over
every page of a non-DCP prefill. NIXL reads move whole pages, so each decode
rank reads the prefill's attention pages into a staging buffer and copies its
own tokens out of them ("gather"). The prefill block must cover exactly the
tokens of one decode logical block (prefill block size = decode block size x
DCP size), so prefill block `j` pairs with decode block `j`.

State pages (Mamba/KDA) are not DCP-sharded and keep the regular hetero-TP
read path; only attention regions go through the staging buffer.

On by default on a hybrid (Mamba) DCP decode that pulls, which cannot pair
with a non-DCP prefill otherwise; `VLLM_NIXL_DCP_GATHER=1` / `=0` forces it.
"""

from __future__ import annotations

import os
import time
import zlib
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# Tokens per tile of a tiled page (values of the tile's tokens, then their
# scales), as the Kimi-K3.1 indexer key cache lays out its pages.
_INDEXER_TILE_TOKENS = 64
_INDEXER_SCALE_BYTES = 4


def dcp_gather_enabled() -> bool | None:
    """VLLM_NIXL_DCP_GATHER=1 / =0, or None when unset (the worker decides)."""
    value = os.environ.get("VLLM_NIXL_DCP_GATHER")
    return None if value is None else value == "1"


def dcp_gather_num_slots() -> int:
    return max(1, int(os.environ.get("VLLM_NIXL_DCP_GATHER_SLOTS", "8")))


def dcp_gather_scatter_on_model_stream() -> bool:
    """Run the scatter on the model's stream between steps.

    A side-stream scatter can hold SMs that a full-GPU kernel of the next
    layers (e.g. a persistent MoE) needs, and with expert parallelism one
    rank's late start delays every rank. Default; `side` runs it on a side
    stream.
    """
    return os.environ.get("VLLM_NIXL_DCP_GATHER_SCATTER_STREAM", "model") == "model"


def dcp_gather_owner_mode() -> bool:
    """Read each prefill page on one rank of the DCP group only.

    The page's owner copies every rank's tokens out of it: its own into its
    KV cache, the others into a pack buffer that it then writes (NIXL WRITE)
    straight into their KV caches. Every page crosses the network once per
    DCP group instead of once per rank. Default; `0` reads on every rank.
    """
    return os.environ.get("VLLM_NIXL_DCP_GATHER_OWNER", "1") == "1"


def gather_page_owner(req_id: str, pos: int, dcp_size: int) -> int:
    """DCP rank that reads page `pos` of a request (same on every rank)."""
    return (zlib.crc32(req_id.encode()) + pos) % dcp_size


# Notifications between the ranks of a DCP group (owner mode):
# "DG:<positions>:<req>" pages landed, "DGF::<req>" the request failed.
GATHER_PEER_NOTIF = "DG:"
GATHER_PEER_FAIL = "DGF:"


def dcp_gather_num_ctas() -> int:
    """Programs of the scatter kernel."""
    default = "264" if dcp_gather_scatter_on_model_stream() else "132"
    return max(1, int(os.environ.get("VLLM_NIXL_DCP_GATHER_CTAS", default)))


@dataclass(frozen=True)
class PageLayout:
    """How a page orders the bytes of its tokens.

    `tile_tokens == 0`: token-major, `sub_bytes == (bytes_per_token,)`.
    Otherwise each tile of `tile_tokens` tokens stores sub-array 0 of all its
    tokens, then sub-array 1 of all its tokens, and so on.
    """

    sub_bytes: tuple[int, ...]
    tile_tokens: int = 0

    @property
    def bytes_per_token(self) -> int:
        return sum(self.sub_bytes)


@dataclass(frozen=True)
class GatherRegion:
    """One attention region read through the staging buffer."""

    remote_pos: int  # position in the remote's selected region list
    local_region: int
    remote_page_len: int
    remote_page_stride: int
    remote_num_blocks: int
    remote_base_addr: int
    local_page_len: int
    layout: PageLayout
    staging_offset: int  # byte offset of this region's slots in the staging


@dataclass(frozen=True)
class DirectRegion:
    """A head-sharded, non-DCP attention region (e.g. a GQA draft).

    The prefill page holds every KV head of `sub_blocks` local blocks, heads
    outermost, so this rank's head of local sub-block `k` is one contiguous
    range: read directly, no staging.
    """

    remote_pos: int
    local_region: int
    sub_blocks: int  # local blocks per prefill block
    remote_head_addr: int  # this rank's head slice of prefill block 0
    remote_page_stride: int
    remote_num_blocks: int
    local_page_len: int


def scatter_pages(
    src_pages: torch.Tensor,
    local_len: int,
    layout: PageLayout,
    dcp_size: int,
    dcp_rank: int,
) -> torch.Tensor:
    """Pick a DCP rank's tokens out of whole remote pages.

    `src_pages`: (n, remote_page_len) uint8, remote pages of
    `remote_tokens = local_tokens * dcp_size` tokens.
    Returns (n, local_len) uint8: the local pages of rank `dcp_rank`, whose
    local token `l` is remote token `l * dcp_size + dcp_rank`.
    """
    n, remote_len = src_pages.shape
    bpt = layout.bytes_per_token
    remote_tokens = remote_len // bpt
    local_tokens = local_len // bpt
    assert remote_tokens * bpt == remote_len and local_tokens * bpt == local_len
    assert remote_tokens == local_tokens * dcp_size, (
        f"remote page holds {remote_tokens} tokens, expected "
        f"{local_tokens} x DCP {dcp_size}"
    )
    if layout.tile_tokens == 0:
        tokens = src_pages.view(n, remote_tokens, bpt)
        return tokens[:, dcp_rank::dcp_size, :].reshape(n, local_len)

    t = layout.tile_tokens
    assert remote_tokens % t == 0 and local_tokens % t == 0
    remote_tiles = remote_tokens // t
    local_tiles = local_tokens // t
    tiles = src_pages.view(n, remote_tiles, t * bpt)
    parts = []
    offset = 0
    for sub in layout.sub_bytes:
        # (n, remote_tokens, sub) in token order, then this rank's tokens.
        sub_tokens = tiles[:, :, offset * t : (offset + sub) * t].reshape(
            n, remote_tokens, sub
        )
        mine = sub_tokens[:, dcp_rank::dcp_size, :]
        parts.append(mine.reshape(n, local_tiles, t * sub))
        offset += sub
    return torch.cat(parts, dim=2).reshape(n, local_len)


# Columns of a region row of the scatter kernel (int64): staging address of
# the region's slot 0, remote page bytes, address of destination block 0,
# destination block stride, the page layout in 4-byte words (`layout_words`),
# then the DCP rank whose tokens the row copies.
SCATTER_REGION_COLS = 8


def layout_words(layout: PageLayout) -> tuple[int, int, int]:
    """(sub-array 0 words, sub-array 1 words, tile tokens) of a page layout.

    The scatter kernel moves 4-byte words. A token-major page is one
    sub-array with tiles of one token.
    """
    subs = layout.sub_bytes
    if len(subs) > 2 or any(sub % 4 for sub in subs):
        raise NotImplementedError(
            f"DCP gather scatter needs at most two sub-arrays of whole 4-byte "
            f"words per token, got {layout}"
        )
    if layout.tile_tokens == 0 and len(subs) != 1:
        raise NotImplementedError(f"Token-major layout with sub-arrays: {layout}")
    return subs[0] // 4, subs[1] // 4 if len(subs) == 2 else 0, layout.tile_tokens or 1


@triton.jit
def _scatter_rank_tokens_kernel(
    regions,  # (num_regions, SCATTER_REGION_COLS) int64
    index,  # int32: `count` staging slots, then per region `count` local blocks
    count,
    num_regions,
    local_tokens,
    dcp_size,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
):
    """Copy local token `l` of each staged page from remote token `l * dcp + rank`
    (`rank` from the row: a row copies one DCP rank's tokens).

    A page is tiles of `tile` tokens; a tile holds sub-array 0 of its tokens
    (`w0` words each), then sub-array 1 (`w1` words each). Programs stride
    over (page, token block) units; a local block of -1 is no page.
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    blocks = tl.cdiv(local_tokens, BLOCK_TOKENS)
    num_units = num_regions * count * blocks
    rows = tl.arange(0, BLOCK_TOKENS)
    cols = tl.arange(0, BLOCK_WORDS)
    unit = pid
    while unit < num_units:
        page = unit // blocks
        local_block = tl.load(index + count + page)
        if local_block >= 0:
            region = page // count
            slot = tl.load(index + page - region * count)
            row = regions + region * 8
            src = (tl.load(row) + slot * tl.load(row + 1)).to(tl.pointer_type(tl.int32))
            dst = (tl.load(row + 2) + local_block * tl.load(row + 3)).to(
                tl.pointer_type(tl.int32)
            )
            w0 = tl.load(row + 4).to(tl.int32)
            w1 = tl.load(row + 5).to(tl.int32)
            tile = tl.load(row + 6).to(tl.int32)
            dcp_rank = tl.load(row + 7).to(tl.int32)
            tile_words = tile * (w0 + w1)
            local = (unit - page * blocks) * BLOCK_TOKENS + rows
            in_page = local < local_tokens
            remote = local * dcp_size + dcp_rank
            src_tile = (remote // tile) * tile_words
            src_pos = remote % tile
            dst_tile = (local // tile) * tile_words
            dst_pos = local % tile
            for start in range(0, w0, BLOCK_WORDS):
                word = start + cols
                mask = in_page[:, None] & (word < w0)[None, :]
                s = src_tile[:, None] + src_pos[:, None] * w0 + word[None, :]
                d = dst_tile[:, None] + dst_pos[:, None] * w0 + word[None, :]
                tl.store(dst + d, tl.load(src + s, mask=mask), mask=mask)
            for start in range(0, w1, BLOCK_WORDS):
                word = start + cols
                mask = in_page[:, None] & (word < w1)[None, :]
                s = src_tile[:, None] + tile * w0 + src_pos[:, None] * w1
                d = dst_tile[:, None] + tile * w0 + dst_pos[:, None] * w1
                tl.store(
                    dst + d + word[None, :],
                    tl.load(src + s + word[None, :], mask=mask),
                    mask=mask,
                )
        unit += num_programs


def scatter_rank_tokens(
    regions: torch.Tensor,
    index: torch.Tensor,
    count: int,
    local_tokens: int,
    dcp_size: int,
    num_ctas: int,
    block_tokens: int = 128,
    block_words: int = 16,
) -> None:
    """One launch for every staged page of a gather round (see `scatter_pages`).

    `regions`: (R, SCATTER_REGION_COLS) int64 on the device. `index`: int32
    on the device, the round's `count` staging slots, then for each region
    the `count` local blocks the slots go to (-1: none). Remote pages hold
    `local_tokens * dcp_size` tokens; pages are 4-byte aligned.
    """
    num_regions = regions.shape[0]
    units = num_regions * count * triton.cdiv(local_tokens, block_tokens)
    if units == 0:
        return
    _scatter_rank_tokens_kernel[(min(num_ctas, units),)](
        regions,
        index,
        count,
        num_regions,
        local_tokens,
        dcp_size,
        BLOCK_TOKENS=block_tokens,
        BLOCK_WORDS=block_words,
    )


def page_view(
    cache: torch.Tensor, base_addr: int, num_blocks: int, page_len: int, stride: int
) -> torch.Tensor:
    """(num_blocks, page_len) uint8 view of a region's pages."""
    storage = cache.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=cache.device).set_(
        storage,
        base_addr - storage.data_ptr(),
        (num_blocks, page_len),
        (stride, 1),
    )


@dataclass
class GatherJob:
    """Attention pages one request still has to gather from one remote."""

    req_id: str
    engine_id: str
    remote_rank: int
    # Per gather region: (local block, remote block) pairs, in read order.
    items: list[list[tuple[int, int]]]
    next_pos: int = 0
    # Slots read by the round in flight; scattered once its reads finish.
    round_slots: list[int] = field(default_factory=list)
    round_pos: int = 0
    # Completion of the last scatter launched on the gather stream.
    scatter_event: torch.cuda.Event | None = None
    # (regions, positions) local blocks of `items`, -1 past a region's end.
    local_blocks: np.ndarray | None = None
    # Owner mode: positions this rank reads (`next_pos` indexes them), the
    # positions other ranks write into this rank, the round's pack slots and
    # positions, packs waiting for their kernel (event, positions, pack
    # slots), and writes to the other ranks still in flight.
    owned: list[int] | None = None
    peer_needed: frozenset[int] = frozenset()
    round_pack: list[int] = field(default_factory=list)
    round_positions: list[int] = field(default_factory=list)
    packed: list[tuple[torch.cuda.Event, list[int], list[int]]] = field(
        default_factory=list
    )
    pushing: int = 0
    failed_sent: bool = False
    created: float = field(default_factory=time.monotonic)

    @property
    def num_positions(self) -> int:
        return max((len(i) for i in self.items), default=0)

    @property
    def done(self) -> bool:
        return not self.round_slots and self.next_pos >= self.num_positions


class StagingSlots:
    """Free list of staging slots, released once their scatter finished."""

    def __init__(self, num_slots: int):
        self.free: deque[int] = deque(range(num_slots))
        self._releasing: list[tuple[torch.cuda.Event | None, list[int]]] = []

    def reclaim(self) -> None:
        still = []
        for event, slots in self._releasing:
            if event is None or event.query():
                self.free.extend(slots)
            else:
                still.append((event, slots))
        self._releasing = still

    def take(self, count: int) -> list[int]:
        self.reclaim()
        return [self.free.popleft() for _ in range(min(count, len(self.free)))]

    def release_after(self, event: torch.cuda.Event | None, slots: list[int]) -> None:
        if slots:
            self._releasing.append((event, slots))
