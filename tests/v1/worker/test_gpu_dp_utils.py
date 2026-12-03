# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DP batch-descriptor sync, in particular the AND-reduced
allow_skip_drafts flag that lets speculators skip their draft phase
uniformly across DP ranks."""

from unittest import mock

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def _run_sync(local_allow_skip: bool, other_allow_skip: bool) -> bool:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""

    def fake_all_reduce(tensor):
        tensor[0][1] = 8  # rank 1 num_tokens
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[2][1] = 0  # uniform_token_count (0 means None)
        tensor[3][1] = -1  # max_query_len (-1 means None)
        tensor[4][1] = 0  # allow_ubatching
        tensor[5][1] = 2  # rank 1 num_reqs
        tensor[6][1] = int(other_allow_skip)

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desc,
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=local_allow_skip,
        )
    assert sync is not None
    return sync.skip_drafts


def test_skip_drafts_requires_all_ranks():
    assert _run_sync(True, True)
    assert not _run_sync(True, False)
    assert not _run_sync(False, True)
    assert not _run_sync(False, False)


def test_dispatch_dp1_returns_no_sync():
    # With a single rank there is no agreement to make; callers fall back to
    # their local allow_skip_drafts value.
    _, sync = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=None,
        num_reqs=2,
        num_tokens=4,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        allow_skip_drafts=True,
    )
    assert sync is None


def test_sync_cudagraph_and_dp_padding_piggybacks_straggler_timing(tmp_path):
    """When slow-step tracking is enabled, sync_cudagraph_and_dp_padding adds a
    timing row to the existing cpu_all_reduce_ tensor and reports DP stragglers."""
    from vllm.config import WatchdogConfig
    from vllm.utils import straggler as straggler_module
    from vllm.utils.straggler import init_straggler_monitor
    from vllm.utils.watch_dog import ThreadedWatchDog

    logger = mock.MagicMock()
    config = WatchdogConfig(
        dump_dir=str(tmp_path),
        slow_step_threshold_ms=10.0,
        slow_step_cooldown_s=1.0,
    )
    wd = ThreadedWatchDog("worker_0", config, logger)
    seen_shapes: list[tuple[int, ...]] = []
    step = [0]

    def fake_all_reduce(tensor):
        seen_shapes.append(tuple(tensor.shape))
        tensor[0][0] = 32
        tensor[1][0] = CUDAGraphMode.NONE.value
        tensor[2][0] = 0
        tensor[3][0] = -1
        tensor[4][0] = 0
        tensor[5][0] = 2
        tensor[6][0] = 0
        if step[0] == 0:
            # First step: rank 0 anchor is 0 -> skipped.
            tensor[7][0] = 0
        else:
            # Second step: rank 0 took 4ms, rank 1 (this rank) took 40ms.
            tensor[7][0] = 4_000
            tensor[7][1] = 40_000
        step[0] += 1

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=32, num_reqs=2
    )
    orig_mon = straggler_module._straggler_monitor
    init_straggler_monitor("worker_0", config, wd, logger)
    try:
        with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
            mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
            for _ in range(2):
                dp_utils.sync_cudagraph_and_dp_padding(
                    cudagraph_manager=None,
                    desired_batch_desc=desc,
                    num_tokens=32,
                    num_reqs=2,
                    uniform_token_count=None,
                    dp_size=2,
                    dp_rank=1,
                )
    finally:
        straggler_module._straggler_monitor = orig_mon

    assert seen_shapes == [(8, 2), (8, 2)]
    assert logger.warning.call_count == 1
    msg = logger.warning.call_args[0][0] % logger.warning.call_args[0][1:]
    assert "dp_straggler" in msg
    assert "scope=dp_step_sync" in msg
    assert "dp_rank=1" in msg
    assert "skew_ms=36.00" in msg
    assert "tokens=32 baseline_tokens=32" in msg
