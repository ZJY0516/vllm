# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time
from unittest.mock import MagicMock, patch

import pytest
import regex as re

from vllm.config import WatchdogConfig
from vllm.utils import straggler as straggler_module
from vllm.utils import watch_dog as watch_dog_module
from vllm.utils.straggler import (
    StragglerMonitor,
    get_straggler_monitor,
    init_straggler_monitor,
)
from vllm.utils.watch_dog import (
    NoopWatchDog,
    ThreadedWatchDog,
    get_watch_dog,
    start_watch_dog,
)


@pytest.fixture(autouse=True)
def _reset_global_watch_dog():
    original_singleton = watch_dog_module._watch_dog
    original_handler = ThreadedWatchDog.handler
    original_monitor = straggler_module._straggler_monitor
    yield
    watch_dog_module._watch_dog = original_singleton
    ThreadedWatchDog.handler = original_handler
    straggler_module._straggler_monitor = original_monitor


def _make_watch_dog(dump_dir, **kwargs) -> ThreadedWatchDog:
    config = WatchdogConfig(dump_dir=str(dump_dir), **kwargs)
    return ThreadedWatchDog("engine_0", config, MagicMock())


def _run_check_loop(wd: ThreadedWatchDog, ticks: int) -> int:
    """Run the check loop for `ticks` checks; return the dump count."""
    with (
        patch.object(wd.stop_event, "wait", side_effect=[False] * ticks + [True]),
        patch.object(wd, "handle_failure") as handle_failure,
    ):
        wd._check_loop()
    return handle_failure.call_count


def test_check_loop_dumps_once_per_stall(tmp_path):
    wd = _make_watch_dog(tmp_path)
    wd.timeout = 0
    assert _run_check_loop(wd, ticks=3) == 1
    # A new feed followed by another stall dumps again.
    wd.feed()
    assert _run_check_loop(wd, ticks=3) == 1


def test_check_loop_stays_quiet_while_fed(tmp_path):
    wd = _make_watch_dog(tmp_path)
    wd.feed()
    assert _run_check_loop(wd, ticks=3) == 0


def test_disable_suspends_detection_and_restarts_window(tmp_path):
    wd = _make_watch_dog(tmp_path, timeout=60)
    wd.last_feed_time = time.monotonic() - 3600
    with wd.disable():
        assert _run_check_loop(wd, ticks=3) == 0
    assert _run_check_loop(wd, ticks=3) == 0


def test_handle_failure_appends_numbered_dumps(tmp_path):
    wd = _make_watch_dog(tmp_path / "dumps")
    wd.handle_failure("feed timeout")
    wd.handle_failure("SIGTERM")

    with open(wd.dump_file) as f:
        content = f.read()
    assert "dump #1" in content and "due to feed timeout" in content
    assert "dump #2" in content and "due to SIGTERM" in content
    assert test_handle_failure_appends_numbered_dumps.__name__ in content
    # New per-thread header format: "--- {name}thread {tid} ---".
    assert re.search(r"--- thread \d+ ---", content)


@pytest.mark.timeout(10)
def test_handle_failure_is_reentrant(tmp_path):
    # A second SIGTERM can re-enter handle_failure() while a dump holds the lock.
    wd = _make_watch_dog(tmp_path)
    with wd.lock:
        wd.handle_failure("SIGTERM")
    with open(wd.dump_file) as f:
        assert "due to SIGTERM" in f.read()


def test_handle_failure_does_not_raise_on_error(tmp_path):
    logger = MagicMock()
    config = WatchdogConfig(dump_dir=str(tmp_path))
    wd = ThreadedWatchDog("engine_0", config, logger)
    with patch("builtins.open", side_effect=OSError("boom")):
        wd.handle_failure("feed timeout")
    logger.warning.assert_called_once()


def test_start_watch_dog_without_dump_dir_stays_noop():
    logger = MagicMock()
    wd = start_watch_dog("engine_0", WatchdogConfig(), logger)
    assert isinstance(wd, NoopWatchDog)
    assert wd is get_watch_dog()
    logger.info.assert_not_called()


def test_start_watch_dog_with_dump_dir(tmp_path):
    config = WatchdogConfig(dump_dir=str(tmp_path))
    with patch("faulthandler.enable") as enable:
        wd = start_watch_dog("worker_1", config, MagicMock())
    assert isinstance(wd, ThreadedWatchDog)
    try:
        assert wd is get_watch_dog()
        enable.assert_called_once_with(all_threads=True)
        assert wd.thread is not None
        assert wd.thread.is_alive() and wd.thread.daemon
        wd.handle_failure("shutdown")
        assert os.path.exists(
            tmp_path / f"VLLM_STACK_DUMP_for_worker_1_{os.getpid()}.log"
        )
    finally:
        wd.stop()


def test_dump_stack_writes_threads_in_reverse_order(tmp_path, monkeypatch):
    wd = _make_watch_dog(tmp_path)
    # Inject a known insertion order so the expected reverse sequence is exact.
    fake_frames = {11: None, 22: None, 33: None}
    monkeypatch.setattr("vllm.utils.watch_dog.sys._current_frames", lambda: fake_frames)

    wd.dump_stack("feed timeout")

    with open(wd.dump_file) as f:
        content = f.read()
    tids = [int(m) for m in re.findall(r"--- ?thread (\d+) ---", content)]
    assert tids == [33, 22, 11]


def test_set_handler_is_classmethod_shared_across_instances(tmp_path):
    calls = []

    def handler(reason):
        calls.append(reason)

    wd_a = _make_watch_dog(tmp_path / "a")
    wd_b = _make_watch_dog(tmp_path / "b")
    # Install via the classmethod; the handler is shared on the class.
    # Use `type(wd_b).handler` to bypass the function descriptor, which would
    # otherwise auto-bind a plain function into a fresh bound method.
    wd_a.set_handler(handler)
    assert ThreadedWatchDog.handler is handler
    assert type(wd_b).handler is handler

    wd_a.handle_failure("reason-a")
    wd_b.handle_failure("reason-b")
    assert calls == ["reason-a", "reason-b"]


def test_handle_failure_invokes_class_installed_handler(tmp_path):
    handler = MagicMock()
    ThreadedWatchDog.set_handler(handler)
    wd = _make_watch_dog(tmp_path)
    wd.handle_failure("feed timeout")
    handler.assert_called_once_with("feed timeout")
    assert os.path.exists(wd.dump_file)


def test_handle_failure_invokes_plain_function_handler(tmp_path):
    # Regression: installing a plain `def` (or lambda) on `cls.handler` must
    # not be auto-bound by the function descriptor into a bound method, which
    # would make `handler(reason)` become `handler(self, reason)` and raise
    # TypeError. See vllm/utils/watch_dog.py::handle_failure.
    calls = []

    def handler(reason):
        calls.append(reason)

    ThreadedWatchDog.set_handler(handler)
    wd = _make_watch_dog(tmp_path)
    wd.handle_failure("feed timeout")
    assert calls == ["feed timeout"]


def test_handle_failure_invokes_lambda_handler(tmp_path):
    # Same descriptor-binding pitfall as
    # test_handle_failure_invokes_plain_function_handler, exercised through
    # a lambda since lambdas are a common real-world handler.
    calls = []
    ThreadedWatchDog.set_handler(lambda reason: calls.append(reason))
    wd = _make_watch_dog(tmp_path)
    wd.handle_failure("feed timeout")
    assert calls == ["feed timeout"]


def test_dump_stack_marks_main_thread(tmp_path, monkeypatch):
    wd = _make_watch_dog(tmp_path)
    wd.main_thread_id = 22
    frames = {11: None, 22: None, 33: None}
    monkeypatch.setattr("vllm.utils.watch_dog.sys._current_frames", lambda: frames)

    wd.dump_stack("feed timeout")

    with open(wd.dump_file) as f:
        content = f.read()
    headers = re.findall(r"--- .*?thread (\d+) ---", content)
    assert headers == ["33", "22", "11"]
    # Only the main-thread header carries the (Main) annotation.
    assert "--- (Main)thread 22 ---" in content
    assert "--- (Main)thread 11 ---" not in content
    assert "--- (Main)thread 33 ---" not in content


@pytest.mark.timeout(60)
def test_dump_stack_finds_main_thread_among_200_threads(tmp_path):
    # Concurrency smoke: with 200 real threads blocked on a barrier, the
    # dump produced on the main thread must (a) include the real main-thread
    # tid, (b) have exactly one "(Main)" header, and (c) carry at least one
    # worker thread in the output.
    import threading as _threading

    num = 200
    barrier = _threading.Barrier(num + 1)

    def worker():
        barrier.wait(timeout=5)
        barrier.wait(timeout=5)

    threads = [
        _threading.Thread(target=worker, name=f"wd_probe_{i}") for i in range(num)
    ]
    for t in threads:
        t.start()

    main_tid = _threading.get_ident()
    wd = _make_watch_dog(tmp_path)
    wd.main_thread_id = main_tid

    try:
        barrier.wait(timeout=5)  # all 200 workers are now blocked
        wd.dump_stack("feed timeout")
        barrier.wait(timeout=5)  # release workers
    finally:
        for t in threads:
            t.join(timeout=5)
            assert not t.is_alive()

    with open(wd.dump_file) as f:
        content = f.read()

    main_headers = re.findall(r"--- \(Main\)thread \d+ ---", content)
    assert len(main_headers) == 1, main_headers

    main_tid_in_dump = f"--- (Main)thread {main_tid} ---" in content
    sample_headers = re.findall(r"--- .*?thread \d+ ---", content)[:20]
    assert main_tid_in_dump, (
        f"main thread {main_tid} missing from dump; headers sampled: {sample_headers}"
    )

    all_tids = set(re.findall(r"--- (?:\(Main\))?thread (\d+) ---", content))
    assert len(all_tids) >= 2, "expected at least the main thread plus a worker"


def test_start_watch_dog_with_slow_step_without_dump_dir():
    """Slow-step detection starts ThreadedWatchDog and StragglerMonitor even
    when dump_dir is empty."""
    logger = MagicMock()
    config = WatchdogConfig(slow_step_threshold_ms=10.0)
    with patch("faulthandler.enable") as enable:
        wd = start_watch_dog("worker_0", config, logger)
    assert isinstance(wd, ThreadedWatchDog)
    try:
        assert isinstance(get_straggler_monitor(), StragglerMonitor)
        assert get_straggler_monitor().enabled
        assert wd.dump_file == ""
        enable.assert_not_called()
        wd.handle_failure("feed timeout")
        assert any(
            "dump_dir not configured" in str(call)
            for call in logger.warning.call_args_list
        )
    finally:
        wd.stop()


def test_slow_phase_samples_live_stack_with_cooldown(tmp_path):
    """A slow local phase captures the executing stack, respects cooldown,
    and does not invoke the fatal failure handler."""
    import threading as _threading

    logger = MagicMock()
    config = WatchdogConfig(
        dump_dir=str(tmp_path),
        slow_step_threshold_ms=10.0,
        slow_step_cooldown_s=60.0,
    )
    wd = ThreadedWatchDog("worker_3", config, logger)
    wd.main_thread_id = _threading.get_ident()
    mon = init_straggler_monitor("worker_3", config, wd, logger)
    assert isinstance(mon, StragglerMonitor)
    handler = MagicMock()
    ThreadedWatchDog.set_handler(handler)

    def simulated_check_xfer_state():
        # Pretend the phase started 25ms ago so _check_loop fires deterministically.
        st = mon._phase_state
        mon._phase_state = straggler_module._PhaseState(
            st.name, st.start_s - 0.025, st.seq, st.peer_wait_depth
        )
        with patch.object(wd.stop_event, "wait", side_effect=[False, False, True]):
            wd._check_loop()

    with mon.phase("poll_kv_transfers"):
        simulated_check_xfer_state()

    # Second slow phase within cooldown must not dump again.
    with mon.phase("poll_kv_transfers"):
        simulated_check_xfer_state()

    handler.assert_not_called()
    assert wd.dump_seq == 2  # Exactly one dump written despite two slow phases.
    assert logger.warning.call_count == 1
    warn_msg = logger.warning.call_args[0][0] % logger.warning.call_args[0][1:]
    assert "slow_phase" in warn_msg
    assert "phase=poll_kv_transfers" in warn_msg
    assert "simulated_check_xfer_state" in warn_msg

    with open(wd.dump_file) as f:
        dump_content = f.read()
    assert "due to slow step (poll_kv_transfers" in dump_content
    assert "simulated_check_xfer_state" in dump_content


def test_wait_peer_excludes_victims_but_keeps_hang_detection(tmp_path):
    """Time spent inside wait_peer() must not trigger slow-step sampling or
    bleed into the enclosing phase's elapsed time, while feed timeout stays on."""
    now = [100.0]

    with (
        patch("vllm.utils.watch_dog.time.monotonic", side_effect=lambda: now[0]),
        patch("vllm.utils.straggler.time.monotonic", side_effect=lambda: now[0]),
    ):
        logger = MagicMock()
        config = WatchdogConfig(
            dump_dir=str(tmp_path),
            timeout=60,
            slow_step_threshold_ms=10.0,
            slow_step_cooldown_s=1.0,
        )
        wd = ThreadedWatchDog("worker_0", config, logger)
        mon = init_straggler_monitor("worker_0", config, wd, logger)
        assert isinstance(mon, StragglerMonitor)
        wd.feed()

        with mon.phase("rpc:execute_model"):
            now[0] += 0.003  # 3ms local work before collective
            with mon.wait_peer():
                now[0] += 0.050  # 50ms waiting on a straggler peer
                with patch.object(wd.stop_event, "wait", side_effect=[False, True]):
                    wd._check_loop()
            now[0] += 0.004  # 4ms local work after collective (7ms total local)
            with patch.object(wd.stop_event, "wait", side_effect=[False, True]):
                wd._check_loop()

        # Victim rank was never flagged as slow.
        logger.warning.assert_not_called()
        assert mon._last_completed_phase[0] == "rpc:execute_model"
        assert mon._last_completed_phase[1] == pytest.approx(7.0, abs=0.01)

        # Hang detection remains active inside wait_peer().
        with mon.phase("rpc:execute_model"), mon.wait_peer():
            now[0] += 120.0
            with (
                patch.object(wd.stop_event, "wait", side_effect=[False, True]),
                patch.object(wd, "handle_failure") as handle_failure,
            ):
                wd._check_loop()
        handle_failure.assert_called_once_with("feed timeout")


def test_record_late_start_and_local_summary(tmp_path):
    """Late RPC starts report last_phase, honor cooldown, and appear in summary."""
    now = [100.0]

    with (
        patch("vllm.utils.watch_dog.time.monotonic", side_effect=lambda: now[0]),
        patch("vllm.utils.straggler.time.monotonic", side_effect=lambda: now[0]),
    ):
        logger = MagicMock()
        config = WatchdogConfig(
            dump_dir=str(tmp_path),
            slow_step_threshold_ms=10.0,
            slow_step_cooldown_s=5.0,
            straggler_summary_interval_s=10.0,
        )
        wd = ThreadedWatchDog("worker_2", config, logger)
        mon = init_straggler_monitor("worker_2", config, wd, logger)

        with mon.phase("poll_kv_transfers"):
            now[0] += 0.022
        mon.record_late_start("execute_model", 23.5)
        # Second call within cooldown is counted for summary but not re-logged.
        now[0] += 1.0
        mon.record_late_start("execute_model", 30.0)

        assert logger.warning.call_count == 1
        first_msg = logger.warning.call_args[0][0] % logger.warning.call_args[0][1:]
        assert "rpc_late_start" in first_msg
        assert "method=execute_model" in first_msg
        assert "last_phase=poll_kv_transfers" in first_msg
        assert "last_phase_ms=22.00" in first_msg

        # Advance past summary window and tick once.
        now[0] += 10.0
        wd.feed()
        with patch.object(wd.stop_event, "wait", side_effect=[False, True]):
            wd._check_loop()

        assert logger.warning.call_count == 2
        summary_msg = logger.warning.call_args[0][0] % logger.warning.call_args[0][1:]
        assert "local_summary" in summary_msg
        assert "late_starts=execute_model(n=2,max=30.0ms)" in summary_msg

        # Next healthy window emits no summary.
        now[0] += 15.0
        wd.feed()
        with patch.object(wd.stop_event, "wait", side_effect=[False, True]):
            wd._check_loop()
        assert logger.warning.call_count == 2


def test_dp_straggler_attribution_culprit_victim_and_summary(tmp_path):
    """DP straggler tracker attributes culprit vs victim, respects live_ranks
    under fault tolerance, and logs periodic cluster summary on the leader."""
    logger_leader = MagicMock()
    logger_culprit = MagicMock()
    config = WatchdogConfig(
        dump_dir=str(tmp_path),
        slow_step_threshold_ms=10.0,
        slow_step_cooldown_s=5.0,
        straggler_summary_interval_s=20.0,
    )
    mon_leader = StragglerMonitor(
        "worker_0",
        config,
        ThreadedWatchDog("worker_0", config, logger_leader),
        logger_leader,
    )
    mon_culprit = StragglerMonitor(
        "worker_0",
        config,
        ThreadedWatchDog("worker_0", config, logger_culprit),
        logger_culprit,
    )
    tracker_leader = straggler_module._DPSyncTracker("dp_step_sync", mon_leader)
    tracker_culprit = straggler_module._DPSyncTracker("dp_step_sync", mon_culprit)

    # First step with 0 anchor is ignored.
    tracker_leader.finish(
        dp_rank=0, t_enter=100.0, t_exit=100.001, elapsed_us=[0, 0, 0, 0]
    )
    logger_leader.warning.assert_not_called()

    # Step with dp_rank=3 straggling (45ms vs 4ms baseline); rank 1 is dead.
    live_ranks = [0, 2, 3]
    full_elapsed_us = [4_000, 0, 4_200, 45_000]
    live_tokens = [32, 32, 32]
    t0 = tracker_leader._window_start_s
    tracker_leader.finish(
        dp_rank=0,
        t_enter=t0 + 1.0,
        t_exit=t0 + 1.041,
        elapsed_us=full_elapsed_us,
        live_ranks=live_ranks,
        num_tokens=live_tokens,
    )
    tracker_culprit.finish(
        dp_rank=3,
        t_enter=t0 + 1.0408,
        t_exit=t0 + 1.041,
        elapsed_us=full_elapsed_us,
        live_ranks=live_ranks,
        num_tokens=live_tokens,
    )

    # Victim (rank 0) does not emit per-event dp_straggler warning.
    logger_leader.warning.assert_not_called()
    # Culprit (rank 3) emits dp_straggler with skew, low sync_wait, and tokens.
    assert logger_culprit.warning.call_count == 1
    culprit_msg = (
        logger_culprit.warning.call_args[0][0] % logger_culprit.warning.call_args[0][1:]
    )
    assert "dp_straggler" in culprit_msg
    assert "dp_rank=3" in culprit_msg
    assert "skew_ms=40.80" in culprit_msg
    assert "tokens=32 baseline_tokens=32" in culprit_msg

    # Leader emits periodic cluster summary once summary window elapses.
    tracker_leader.finish(
        dp_rank=0,
        t_enter=t0 + 25.0,
        t_exit=t0 + 25.001,
        elapsed_us=[4_000, 0, 4_100, 4_200],
        live_ranks=live_ranks,
        num_tokens=live_tokens,
    )
    assert logger_leader.warning.call_count == 1
    summary_msg = (
        logger_leader.warning.call_args[0][0] % logger_leader.warning.call_args[0][1:]
    )
    assert "dp_summary" in summary_msg
    assert "dp_rank=3(n=1,max_skew=40.8ms,avg_skew=40.8ms)" in summary_msg


@pytest.mark.timeout(10)
def test_live_background_watchdog_captures_slow_phase_stack(tmp_path):
    """End-to-end with the real watchdog thread: a blocked main thread inside a
    slow phase is caught live with the offending function on the stack."""
    import threading as _threading

    sampled = _threading.Event()
    logger = MagicMock()
    logger.warning.side_effect = lambda *a, **kw: sampled.set()

    config = WatchdogConfig(
        dump_dir=str(tmp_path),
        slow_step_threshold_ms=10.0,
        slow_step_cooldown_s=10.0,
    )
    wd = start_watch_dog("worker_7", config, logger)
    assert isinstance(wd, ThreadedWatchDog)

    def _simulated_slow_check_xfer_state():
        assert sampled.wait(timeout=5.0), "watchdog thread did not sample slow phase"

    try:
        with get_straggler_monitor().phase("poll_kv_transfers"):
            _simulated_slow_check_xfer_state()
    finally:
        wd.stop()

    warn_msg = logger.warning.call_args[0][0] % logger.warning.call_args[0][1:]
    assert "slow_phase" in warn_msg
    assert "_simulated_slow_check_xfer_state" in warn_msg
    with open(wd.dump_file) as f:
        content = f.read()
    assert "_simulated_slow_check_xfer_state" in content
    assert (
        "[MainThread]" in content
        or f"--- (Main)thread {_threading.get_ident()} ---" in content
    )


def test_sync_dp_state_piggybacks_straggler_timing(tmp_path, monkeypatch):
    """ParallelConfig.sync_dp_state keeps a 2-element tensor when disabled and
    piggybacks per-rank elapsed times when slow-step detection is enabled."""
    from vllm.config import ParallelConfig

    parallel_config = ParallelConfig()
    dp_group = MagicMock()
    dp_group.size.return_value = 2
    dp_group.rank.return_value = 1

    seen_lens: list[int] = []
    step = [0]

    def fake_all_reduce(tensor, group, timeout=None):
        seen_lens.append(tensor.numel())
        if tensor.numel() == 4:
            if step[0] == 0:
                tensor[2] = 0
            else:
                tensor[2] = 5_000
                tensor[3] = 35_000
            step[0] += 1
        return tensor

    monkeypatch.setattr("vllm.config.parallel.cpu_all_reduce_", fake_all_reduce)

    # Disabled: 2-element tensor unchanged.
    has_unfinished, pause = parallel_config.sync_dp_state(dp_group, True, False)
    assert has_unfinished and not pause
    assert seen_lens == [2]

    # Enabled: 2 + dp_size tensor attributes straggler rank 1.
    logger = MagicMock()
    config = WatchdogConfig(
        dump_dir=str(tmp_path),
        slow_step_threshold_ms=10.0,
        slow_step_cooldown_s=1.0,
    )
    wd = ThreadedWatchDog("engine_1", config, logger)
    init_straggler_monitor("engine_1", config, wd, logger)
    parallel_config.sync_dp_state(dp_group, True, False)
    parallel_config.sync_dp_state(dp_group, True, False)

    assert seen_lens == [2, 4, 4]
    assert logger.warning.call_count == 1
    msg = logger.warning.call_args[0][0] % logger.warning.call_args[0][1:]
    assert "dp_straggler" in msg
    assert "scope=dp_state_sync" in msg
    assert "dp_rank=1" in msg
    assert "skew_ms=30.00" in msg
