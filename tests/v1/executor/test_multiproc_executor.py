# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import weakref
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vllm.v1.executor.multiproc_executor import MultiprocExecutor, WorkerProc
from vllm.v1.outputs import DraftTokenIds


class _ExitWorkerLoop(RuntimeError):
    pass


class _RpcPayload:
    pass


class _PayloadLifetimeCheckingQueue:
    def __init__(self) -> None:
        self.payload_ref: weakref.ReferenceType[_RpcPayload] | None = None
        self.dequeue_count = 0

    def dequeue(self, *, indefinite: bool):
        assert indefinite
        self.dequeue_count += 1
        if self.dequeue_count == 1:
            payload = _RpcPayload()
            self.payload_ref = weakref.ref(payload)
            return "consume", (payload,), {}, None

        assert self.payload_ref is not None
        assert self.payload_ref() is None
        raise _ExitWorkerLoop


def test_worker_rpc_payload_released_before_next_dequeue():
    queue = _PayloadLifetimeCheckingQueue()
    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = queue
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(
        consume=lambda payload: payload, next_kv_transfer_poll_time=lambda: None
    )
    worker_proc.handle_output = lambda output: None
    with pytest.raises(_ExitWorkerLoop):
        worker_proc.worker_busy_loop()

    assert queue.dequeue_count == 2


def test_execute_worker_rpc_returns_worker_exception():
    def fail():
        raise RuntimeError("test error")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(fail=fail)
    outputs: list[Any] = []
    worker_proc.handle_output = outputs.append
    worker_proc._execute_worker_rpc(("fail", (), {}, None))

    assert len(outputs) == 1
    assert isinstance(outputs[0], RuntimeError)
    assert str(outputs[0]) == "test error"


@pytest.mark.parametrize("stalled", [False, True])
@pytest.mark.parametrize(
    "method,result",
    [
        ("take_draft_token_ids", DraftTokenIds(["req"], [[1, 2, 3]])),
        ("execute_dummy_batch", ["iteration record"]),
    ],
)
def test_model_rpc_uses_execute_model_timeout(monkeypatch, method, result, stalled):
    """A wedged model RPC must not block EngineCore forever. For
    execute_dummy_batch this is an idle DP rank stuck in a collective with a
    hung peer."""
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "7")

    def dequeue(*, timeout=None):
        assert timeout is not None and 0 < timeout <= 7
        if stalled:
            raise TimeoutError
        return WorkerProc.ResponseStatus.SUCCESS, result

    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.is_failed = False
    executor.output_rank = 1
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=lambda payload: None)
    executor.response_mqs = [None, SimpleNamespace(dequeue=dequeue)]

    if stalled:
        with pytest.raises(TimeoutError, match=f"{method} timed out"):
            getattr(executor, method)()
    else:
        assert getattr(executor, method)() is result


@pytest.mark.parametrize(
    "inherited_fds, local_world_size, is_cpu, numa_bind, expected",
    [
        (None, 8, False, False, True),  # spawn, GPU: start concurrently
        ([], 8, False, False, False),  # fork carries fds between workers
        (None, 1, False, False, False),  # nothing to overlap
        (None, 8, True, False, False),  # CPU backend sets OpenMP envs per worker
        (None, 8, False, True, False),  # NUMA wrapper patches the executable
    ],
)
def test_can_start_workers_concurrently(
    monkeypatch, inherited_fds, local_world_size, is_cpu, numa_bind, expected
):
    import vllm.v1.executor.multiproc_executor as mp_executor

    monkeypatch.setattr(
        mp_executor, "current_platform", SimpleNamespace(is_cpu=lambda: is_cpu)
    )
    executor: Any = SimpleNamespace(
        local_world_size=local_world_size,
        parallel_config=SimpleNamespace(numa_bind=numa_bind),
    )

    assert (
        MultiprocExecutor._can_start_workers_concurrently(executor, inherited_fds)
        is expected
    )


def test_start_workers_concurrently_keeps_started_workers_on_failure():
    """Workers that started must reach cleanup, in rank order, if one fails."""
    executor: Any = SimpleNamespace(local_world_size=4)
    handles = {rank: object() for rank in (0, 1, 3)}

    def start_worker(local_rank):
        if local_rank == 2:
            raise RuntimeError("boom")
        return handles[local_rank]

    unready_workers: list[Any] = []
    with pytest.raises(RuntimeError, match="boom"):
        MultiprocExecutor._start_workers_concurrently(
            executor, start_worker, unready_workers
        )

    assert unready_workers == [handles[0], handles[1], handles[3]]


def test_execute_worker_rpc_feeds_watchdog():
    """Verify the watchdog is fed immediately before and after each RPC."""

    def ok():
        calls.append("rpc")

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(ok=ok)
    worker_proc.handle_output = lambda output: None
    calls: list[str] = []
    watchdog = MagicMock()
    watchdog.feed.side_effect = lambda: calls.append("feed")

    with patch(
        "vllm.v1.executor.multiproc_executor.get_watch_dog",
        return_value=watchdog,
    ):
        worker_proc._execute_worker_rpc(("ok", (), {}, None))

    assert calls == ["feed", "rpc", "feed"]


def test_step_rpc_stamps_timestamp_and_flags_local_late_start():
    """Step RPCs carry an enqueue timestamp when slow-step tracking is enabled,
    and local workers flag late starts while remote workers ignore clock skew."""
    enqueued: list[tuple[Any, ...]] = []
    executor: Any = MultiprocExecutor.__new__(MultiprocExecutor)
    executor.is_failed = False
    executor.output_rank = 0
    executor._slow_step_enabled = True
    executor.futures_queue = deque()
    executor.rpc_broadcast_mq = SimpleNamespace(enqueue=enqueued.append)
    executor.response_mqs = [
        SimpleNamespace(
            dequeue=lambda timeout=None: (WorkerProc.ResponseStatus.SUCCESS, None)
        )
    ]

    executor.collective_rpc("execute_model", unique_reply_rank=0)
    executor.collective_rpc("load_model", unique_reply_rank=0)
    assert len(enqueued[0]) == 5 and isinstance(enqueued[0][4], float)
    assert len(enqueued[1]) == 4  # Non-step RPC stays 4-tuple.

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(execute_model=lambda: "ok")
    worker_proc.handle_output = lambda output: None
    straggler = MagicMock()

    # Local reader with 25ms lag triggers record_late_start.
    worker_proc.rpc_broadcast_mq = SimpleNamespace(is_local_reader=True)
    stale_ts = enqueued[0][4] - 0.025
    with patch(
        "vllm.v1.executor.multiproc_executor.get_straggler_monitor",
        return_value=straggler,
    ):
        worker_proc._execute_worker_rpc(("execute_model", (), {}, 0, stale_ts))
    straggler.record_late_start.assert_called_once()
    assert straggler.record_late_start.call_args[0][0] == "execute_model"
    assert straggler.record_late_start.call_args[0][1] >= 25.0
    straggler.phase.assert_called_once_with("rpc:execute_model")

    # Remote reader must not compare cross-node monotonic clocks.
    straggler.reset_mock()
    worker_proc.rpc_broadcast_mq = SimpleNamespace(is_local_reader=False)
    with patch(
        "vllm.v1.executor.multiproc_executor.get_straggler_monitor",
        return_value=straggler,
    ):
        worker_proc._execute_worker_rpc(("execute_model", (), {}, 0, stale_ts))
    straggler.record_late_start.assert_not_called()


def test_worker_busy_loop_marks_poll_kv_transfers_phase():
    """poll_kv_transfers runs inside a straggler phase so stalled KV polling is
    captured live."""
    polled = [False]

    def next_poll():
        return 0.0 if not polled[0] else None

    def poll():
        polled[0] = True

    class _FakeQueue:
        shutting_down = False

        def spin_until_readable(self, pending, deadline):
            pass

        def readable(self):
            return False

        def dequeue(self, *, indefinite: bool):
            raise _ExitWorkerLoop

    worker_proc: Any = WorkerProc.__new__(WorkerProc)
    worker_proc.rpc_broadcast_mq = _FakeQueue()
    worker_proc.rank = 0
    worker_proc.worker = SimpleNamespace(
        next_kv_transfer_poll_time=next_poll,
        poll_kv_transfers=poll,
    )
    straggler = MagicMock()
    with (
        patch(
            "vllm.v1.executor.multiproc_executor.get_straggler_monitor",
            return_value=straggler,
        ),
        pytest.raises(_ExitWorkerLoop),
    ):
        worker_proc.worker_busy_loop()

    straggler.phase.assert_called_once_with("poll_kv_transfers")
