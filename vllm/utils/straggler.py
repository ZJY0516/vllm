# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slow-step stack sampling and cross-rank straggler detection.

Reuses `ThreadedWatchDog`'s background thread and stack-dumping machinery while
keeping straggler state, peer-wait victim filtering, RPC late-start tracking,
and DP cross-rank skew attribution isolated from `watch_dog.py`.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from logging import Logger
from typing import Any

from vllm.config.watchdog_config import WatchdogConfig
from vllm.utils.watch_dog import ThreadedWatchDog

_NOOP_CM: AbstractContextManager[None] = nullcontext()
# Cap DP inter-sync elapsed time at 1000s in microseconds to fit in signed int32.
_MAX_DP_ELAPSED_US = 1_000_000_000
_MIN_POLL_INTERVAL_S = 0.002
_MAX_TRACKED_STACKS = 64
_TOP_RANKS = 5
_TOP_STACKS = 3


def _to_int_list(values: Any) -> list[int]:
    return [int(v) for v in (values.tolist() if hasattr(values, "tolist") else values)]


def _lower_median(values: Sequence[int]) -> int:
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2]


@dataclass(slots=True)
class _Metric:
    count: int = 0
    max_ms: float = 0.0
    sum_ms: float = 0.0

    def record(self, value_ms: float) -> None:
        self.count += 1
        if value_ms > self.max_ms:
            self.max_ms = value_ms
        self.sum_ms += value_ms

    @property
    def avg_ms(self) -> float:
        return self.sum_ms / self.count if self.count else 0.0


class _Cooldown:
    __slots__ = ("_interval_s", "_last_ts")

    def __init__(self, interval_s: float) -> None:
        self._interval_s = interval_s
        self._last_ts: float | None = None

    def ready(self, now: float) -> bool:
        if self._last_ts is not None and now - self._last_ts < self._interval_s:
            return False
        self._last_ts = now
        return True


@dataclass(frozen=True, slots=True)
class _PhaseState:
    name: str = ""
    start_s: float = 0.0
    seq: int = 0
    peer_wait_depth: int = 0


class _PhaseContext:
    __slots__ = ("_mon", "_name", "_prev", "_start_s", "_start_peer_wait_s")

    def __init__(self, mon: StragglerMonitor, name: str) -> None:
        self._mon = mon
        self._name = name
        self._prev = _PhaseState()
        self._start_s = 0.0
        self._start_peer_wait_s = 0.0

    def __enter__(self) -> None:
        mon = self._mon
        now = time.monotonic()
        self._prev = mon._phase_state
        self._start_s = now
        self._start_peer_wait_s = mon._peer_wait_accum_s
        mon._phase_seq += 1
        mon._phase_state = _PhaseState(
            name=self._name,
            start_s=now,
            seq=mon._phase_seq,
            peer_wait_depth=self._prev.peer_wait_depth,
        )

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        mon = self._mon
        now = time.monotonic()
        peer_wait_delta = mon._peer_wait_accum_s - self._start_peer_wait_s
        local_ms = max(0.0, (now - self._start_s - peer_wait_delta) * 1000.0)
        mon._last_completed_phase = (self._name, local_ms)
        depth = mon._phase_state.peer_wait_depth
        if self._prev.name:
            mon._phase_state = _PhaseState(
                name=self._prev.name,
                start_s=self._prev.start_s + peer_wait_delta,
                seq=self._prev.seq,
                peer_wait_depth=depth,
            )
        else:
            mon._phase_state = _PhaseState(peer_wait_depth=depth)


class _PeerWaitContext:
    __slots__ = ("_mon", "_wait_start_s")

    def __init__(self, mon: StragglerMonitor) -> None:
        self._mon = mon
        self._wait_start_s = 0.0

    def __enter__(self) -> None:
        mon = self._mon
        st = mon._phase_state
        if st.peer_wait_depth == 0:
            self._wait_start_s = time.monotonic()
        mon._phase_state = _PhaseState(
            st.name, st.start_s, st.seq, st.peer_wait_depth + 1
        )

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        mon = self._mon
        st = mon._phase_state
        new_depth = max(0, st.peer_wait_depth - 1)
        start_s = st.start_s
        if new_depth == 0:
            wait_delta = max(0.0, time.monotonic() - self._wait_start_s)
            mon._peer_wait_accum_s += wait_delta
            if st.name:
                start_s += wait_delta
        mon._phase_state = _PhaseState(st.name, start_s, st.seq, new_depth)


@dataclass(slots=True)
class PendingDPSync:
    """Deferred DP straggler report for callers that filter `dead_dp_ranks`."""

    _tracker: _DPSyncTracker
    dp_rank: int
    t_enter: float
    t_exit: float
    elapsed_us: Any

    def report(
        self,
        live_ranks: Sequence[int] | None = None,
        num_tokens: Any = None,
    ) -> None:
        self._tracker.finish(
            dp_rank=self.dp_rank,
            t_enter=self.t_enter,
            t_exit=self.t_exit,
            elapsed_us=self.elapsed_us,
            live_ranks=live_ranks,
            num_tokens=num_tokens,
        )


class _DPSyncTracker:
    """Tracks cross-rank DP timing skew piggybacked on an existing collective."""

    def __init__(self, scope: str, mon: StragglerMonitor) -> None:
        self.scope = scope
        self._mon = mon
        self._prev_exit_s: float | None = None
        self._event_cooldown = _Cooldown(mon.cooldown_s)
        self._window_start_s = time.monotonic()
        self._steps = 0
        self._straggler_steps = 0
        self._rank_stats: dict[int, _Metric] = {}

    def prepare(self) -> tuple[float, int]:
        now = time.monotonic()
        if self._prev_exit_s is None:
            return now, 0
        elapsed_us = int((now - self._prev_exit_s) * 1_000_000)
        return now, max(1, min(_MAX_DP_ELAPSED_US, elapsed_us))

    def reset(self) -> None:
        self._prev_exit_s = None

    def finish(
        self,
        dp_rank: int,
        t_enter: float,
        t_exit: float,
        elapsed_us: Any,
        live_ranks: Sequence[int] | None = None,
        num_tokens: Any = None,
    ) -> None:
        self._prev_exit_s = t_exit
        values = _to_int_list(elapsed_us)
        if live_ranks is not None:
            ranks = list(live_ranks)
            if len(values) > len(ranks):
                values = [values[r] for r in ranks]
        else:
            ranks = list(range(len(values)))

        if len(values) < 2 or len(values) != len(ranks) or any(v <= 0 for v in values):
            return

        baseline_us = _lower_median(values)
        threshold_ms = self._mon.threshold_ms
        self._steps += 1

        stragglers: list[tuple[int, float]] = []
        my_idx: int | None = None
        for idx, (r, val_us) in enumerate(zip(ranks, values)):
            if r == dp_rank:
                my_idx = idx
            skew_ms = (val_us - baseline_us) / 1000.0
            if skew_ms > threshold_ms:
                stragglers.append((r, skew_ms))

        leader_rank = ranks[0]
        if stragglers:
            self._straggler_steps += 1
            if dp_rank == leader_rank:
                for r, skew_ms in stragglers:
                    self._rank_stats.setdefault(r, _Metric()).record(skew_ms)

            if my_idx is not None:
                my_skew_ms = (values[my_idx] - baseline_us) / 1000.0
                if my_skew_ms > threshold_ms and self._event_cooldown.ready(t_exit):
                    self._log_culprit(
                        dp_rank=dp_rank,
                        local_ms=values[my_idx] / 1000.0,
                        baseline_ms=baseline_us / 1000.0,
                        skew_ms=my_skew_ms,
                        sync_wait_ms=max(0.0, (t_exit - t_enter) * 1000.0),
                        my_idx=my_idx,
                        num_tokens=num_tokens,
                    )

        if dp_rank == leader_rank:
            self._maybe_log_summary(t_exit)

    def _log_culprit(
        self,
        dp_rank: int,
        local_ms: float,
        baseline_ms: float,
        skew_ms: float,
        sync_wait_ms: float,
        my_idx: int,
        num_tokens: Any,
    ) -> None:
        tokens_note = ""
        if num_tokens is not None:
            tok_vals = _to_int_list(num_tokens)
            if tok_vals and my_idx < len(tok_vals):
                tokens_note = (
                    f" tokens={tok_vals[my_idx]}"
                    f" baseline_tokens={_lower_median(tok_vals)}"
                )
        prev_phase, prev_ms = self._mon._last_completed_phase
        self._mon.logger.warning(
            "[Watchdog][Straggler] dp_straggler scope=%s process=%s pid=%d "
            "dp_rank=%d local_ms=%.2f baseline_ms=%.2f skew_ms=%.2f "
            "sync_wait_ms=%.2f%s last_phase=%s last_phase_ms=%.2f",
            self.scope,
            self._mon.name,
            os.getpid(),
            dp_rank,
            local_ms,
            baseline_ms,
            skew_ms,
            sync_wait_ms,
            tokens_note,
            prev_phase or "none",
            prev_ms,
        )

    def _maybe_log_summary(self, now: float) -> None:
        interval = self._mon.summary_interval_s
        if interval <= 0.0 or now - self._window_start_s < interval:
            return
        if self._straggler_steps and self._rank_stats:
            ranked = sorted(
                self._rank_stats.items(),
                key=lambda kv: (-kv[1].count, -kv[1].max_ms),
            )
            top = ",".join(
                f"dp_rank={r}(n={m.count},max_skew={m.max_ms:.1f}ms,"
                f"avg_skew={m.avg_ms:.1f}ms)"
                for r, m in ranked[:_TOP_RANKS]
            )
            self._mon.logger.warning(
                "[Watchdog][Straggler] dp_summary scope=%s process=%s pid=%d "
                "window_s=%.1f steps=%d straggler_steps=%d top_ranks=%s",
                self.scope,
                self._mon.name,
                os.getpid(),
                now - self._window_start_s,
                self._steps,
                self._straggler_steps,
                top,
            )
        self._window_start_s = now
        self._steps = 0
        self._straggler_steps = 0
        self._rank_stats.clear()


class NoopStragglerMonitor:
    """Zero-overhead default monitor when `slow_step_threshold_ms == 0`."""

    enabled: bool = False
    threshold_ms: float = 0.0

    def phase(self, name: str) -> AbstractContextManager[None]:
        return _NOOP_CM

    def wait_peer(self) -> AbstractContextManager[None]:
        return _NOOP_CM

    def record_late_start(self, method: str, lag_ms: float) -> None:
        return None

    def run_dp_sync(
        self,
        scope: str,
        tensor: Any,
        dp_rank: int,
        all_reduce: Callable[[Any], Any],
        dp_size: int | None = None,
        auto_report: bool = True,
    ) -> PendingDPSync | None:
        all_reduce(tensor)
        return None

    def reset_dp_sync(self, scope: str) -> None:
        return None


class StragglerMonitor(NoopStragglerMonitor):
    """Detects slow local phases, late RPC starts, and cross-rank DP skew."""

    enabled: bool = True

    def __init__(
        self,
        name: str,
        config: WatchdogConfig,
        watchdog: ThreadedWatchDog,
        logger: Logger,
    ) -> None:
        self.name = name
        self.threshold_ms = float(config.slow_step_threshold_ms)
        self.threshold_s = self.threshold_ms / 1000.0
        self.cooldown_s = float(config.slow_step_cooldown_s)
        self.summary_interval_s = float(config.straggler_summary_interval_s)
        self.watchdog = watchdog
        self.logger = logger

        self._lock = threading.Lock()
        self._phase_state = _PhaseState()
        self._phase_seq = 0
        self._peer_wait_accum_s = 0.0
        self._last_completed_phase: tuple[str, float] = ("", 0.0)
        self._last_sampled_seq = 0

        self._slow_cooldown = _Cooldown(self.cooldown_s)
        self._late_cooldown = _Cooldown(self.cooldown_s)
        self._summary_start_s = time.monotonic()
        self._phase_stats: dict[str, _Metric] = {}
        self._late_stats: dict[str, _Metric] = {}
        self._stack_counts: dict[str, int] = {}
        self._dp_trackers: dict[str, _DPSyncTracker] = {}

        poll_s = max(_MIN_POLL_INTERVAL_S, self.threshold_s / 2.0)
        watchdog.register_tick(self.on_watchdog_tick, poll_s)

    def _is_monitored_thread(self) -> bool:
        main_tid = self.watchdog.main_thread_id
        return not main_tid or threading.get_ident() == main_tid

    def phase(self, name: str) -> AbstractContextManager[None]:
        return _PhaseContext(self, name) if self._is_monitored_thread() else _NOOP_CM

    def wait_peer(self) -> AbstractContextManager[None]:
        return _PeerWaitContext(self) if self._is_monitored_thread() else _NOOP_CM

    def record_late_start(self, method: str, lag_ms: float) -> None:
        if lag_ms <= self.threshold_ms:
            return
        now = time.monotonic()
        with self._lock:
            self._late_stats.setdefault(method, _Metric()).record(lag_ms)
            if not self._late_cooldown.ready(now):
                return
            prev_phase, prev_ms = self._last_completed_phase
            self.logger.warning(
                "[Watchdog][Straggler] rpc_late_start process=%s pid=%d "
                "method=%s lag_ms=%.2f threshold_ms=%.2f "
                "last_phase=%s last_phase_ms=%.2f",
                self.name,
                os.getpid(),
                method,
                lag_ms,
                self.threshold_ms,
                prev_phase or "none",
                prev_ms,
            )

    def run_dp_sync(
        self,
        scope: str,
        tensor: Any,
        dp_rank: int,
        all_reduce: Callable[[Any], Any],
        dp_size: int | None = None,
        auto_report: bool = True,
    ) -> PendingDPSync | None:
        tracker = self._dp_trackers.setdefault(scope, _DPSyncTracker(scope, self))
        t_enter, local_elapsed_us = tracker.prepare()
        if tensor.ndim == 2:
            buf = tensor.new_zeros((tensor.shape[0] + 1, tensor.shape[1]))
            buf[:-1].copy_(tensor)
            buf[-1, dp_rank] = local_elapsed_us
            with self.wait_peer():
                all_reduce(buf)
            t_exit = time.monotonic()
            tensor.copy_(buf[:-1])
            elapsed_us = buf[-1]
        else:
            assert dp_size is not None
            k = tensor.shape[0]
            buf = tensor.new_zeros((k + dp_size,))
            buf[:k].copy_(tensor)
            buf[k + dp_rank] = local_elapsed_us
            with self.wait_peer():
                all_reduce(buf)
            t_exit = time.monotonic()
            tensor.copy_(buf[:k])
            elapsed_us = buf[k:]

        pending = PendingDPSync(tracker, dp_rank, t_enter, t_exit, elapsed_us)
        if auto_report:
            pending.report()
            return None
        return pending

    def reset_dp_sync(self, scope: str) -> None:
        if (tracker := self._dp_trackers.get(scope)) is not None:
            tracker.reset()

    def on_watchdog_tick(self, now: float, active: bool) -> None:
        if active:
            st = self._phase_state
            if (
                st.name
                and st.peer_wait_depth == 0
                and st.seq != self._last_sampled_seq
                and (elapsed_s := now - st.start_s) > self.threshold_s
            ):
                self._last_sampled_seq = st.seq
                self._sample_slow_phase(st.name, elapsed_s * 1000.0, now)
        self._maybe_log_local_summary(now)

    def _sample_slow_phase(
        self, phase_name: str, elapsed_ms: float, now: float
    ) -> None:
        with self._lock:
            self._phase_stats.setdefault(phase_name, _Metric()).record(elapsed_ms)
            if not self._slow_cooldown.ready(now):
                return
            reason = f"slow step ({phase_name}, {elapsed_ms:.2f}ms)"
            top_stack, seq = self.watchdog.sample_stack(reason)
            if (
                top_stack in self._stack_counts
                or len(self._stack_counts) < _MAX_TRACKED_STACKS
            ):
                self._stack_counts[top_stack] = self._stack_counts.get(top_stack, 0) + 1
            dump_note = f" dump={self.watchdog.dump_file}#{seq}" if seq else ""
            self.logger.warning(
                "[Watchdog][Straggler] slow_phase process=%s pid=%d "
                "phase=%s elapsed_ms=%.2f threshold_ms=%.2f stack=%s%s",
                self.name,
                os.getpid(),
                phase_name,
                elapsed_ms,
                self.threshold_ms,
                top_stack,
                dump_note,
            )

    def _maybe_log_local_summary(self, now: float) -> None:
        if self.summary_interval_s <= 0.0:
            return
        if now - self._summary_start_s < self.summary_interval_s:
            return
        with self._lock:
            if now - self._summary_start_s < self.summary_interval_s:
                return
            if self._phase_stats or self._late_stats:
                parts: list[str] = []
                if self._phase_stats:
                    parts.append("slow_phases=" + _fmt_metrics(self._phase_stats))
                if self._late_stats:
                    parts.append("late_starts=" + _fmt_metrics(self._late_stats))
                if self._stack_counts:
                    top_stacks = sorted(
                        self._stack_counts.items(), key=lambda kv: -kv[1]
                    )[:_TOP_STACKS]
                    stacks = "; ".join(f"{s} (n={c})" for s, c in top_stacks)
                    parts.append(f"top_stacks=[{stacks}]")
                self.logger.warning(
                    "[Watchdog][Straggler] local_summary process=%s pid=%d "
                    "window_s=%.1f %s",
                    self.name,
                    os.getpid(),
                    now - self._summary_start_s,
                    " ".join(parts),
                )
            self._summary_start_s = now
            self._phase_stats.clear()
            self._late_stats.clear()
            self._stack_counts.clear()


def _fmt_metrics(stats: dict[str, _Metric]) -> str:
    ranked = sorted(stats.items(), key=lambda kv: (-kv[1].count, -kv[1].max_ms))
    return ",".join(f"{k}(n={m.count},max={m.max_ms:.1f}ms)" for k, m in ranked)


_NOOP_MONITOR = NoopStragglerMonitor()
_straggler_monitor: NoopStragglerMonitor = _NOOP_MONITOR


def get_straggler_monitor() -> NoopStragglerMonitor:
    """Return the process-wide straggler monitor singleton."""
    return _straggler_monitor


def init_straggler_monitor(
    name: str,
    config: WatchdogConfig,
    watchdog: ThreadedWatchDog,
    logger: Logger,
) -> NoopStragglerMonitor:
    """Initialize and attach the process-wide `StragglerMonitor` to `watchdog`."""
    global _straggler_monitor
    if config.slow_step_threshold_ms <= 0.0:
        _straggler_monitor = _NOOP_MONITOR
        return _straggler_monitor
    _straggler_monitor = StragglerMonitor(name, config, watchdog, logger)
    return _straggler_monitor
