# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import faulthandler
import os
import sys
import threading
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
from logging import Logger
from typing import Any

from vllm.config.watchdog_config import WatchdogConfig


def format_top_stack(frame: Any, max_frames: int = 6) -> str:
    """Format a compact `caller -> ... -> leaf (file:line)` summary."""
    if frame is None:
        return "<no frame>"
    chain: list[tuple[str, str, int]] = []
    cur = frame
    while cur is not None and len(chain) < max_frames:
        code = cur.f_code
        chain.append((code.co_name, os.path.basename(code.co_filename), cur.f_lineno))
        cur = cur.f_back
    if not chain:
        return "<no frame>"
    _, leaf_file, leaf_line = chain[0]
    names = " -> ".join(name for name, _, _ in reversed(chain))
    return f"{names} ({leaf_file}:{leaf_line})"


class WatchDog(ABC):
    @abstractmethod
    def feed(self) -> None:
        """Mark that the process is making progress."""

    @abstractmethod
    def disable(self) -> AbstractContextManager[None]:
        """Suspend timeout detection, e.g. while blocking on idle input."""

    @abstractmethod
    def handle_failure(self, reason: str) -> None:
        """Record the state of all threads for debugging."""


class NoopWatchDog(WatchDog):
    def feed(self) -> None:
        pass

    @contextmanager
    def disable(self) -> Generator[None]:
        yield

    def handle_failure(self, reason: str) -> None:
        pass


class ThreadedWatchDog(WatchDog):
    """Dumps the stacks of all threads when not fed within the timeout."""

    # Reentrant: handle_failure() may be re-entered from a signal handler.
    lock = threading.RLock()
    handler = None

    def __init__(self, name: str, watchdog_config: WatchdogConfig, logger: Logger):
        self.name = name
        self.timeout = watchdog_config.timeout
        self.check_interval = watchdog_config.check_interval
        self.dump_dir = watchdog_config.dump_dir
        self.dump_file = (
            os.path.join(self.dump_dir, f"VLLM_STACK_DUMP_for_{name}_{os.getpid()}.log")
            if self.dump_dir
            else ""
        )
        self.dump_seq = 1
        self.logger = logger
        self.last_feed_time = time.monotonic()
        # 0.0 so that the first timeout is always dumped.
        self.last_timeout_log = 0.0
        self.active = True
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.main_thread_id = 0
        self._tick_callback: Callable[[float, bool], None] | None = None
        self._tick_interval_s: float | None = None

    def feed(self) -> None:
        self.last_feed_time = time.monotonic()

    @contextmanager
    def disable(self) -> Generator[None]:
        assert self.active, "WatchDog.disable() is not re-entrant"
        self.active = False
        try:
            yield
        finally:
            self.active = True

    def register_tick(
        self, callback: Callable[[float, bool], None], interval_s: float
    ) -> None:
        """Register a periodic callback invoked by the watchdog check loop."""
        self._tick_callback = callback
        self._tick_interval_s = interval_s

    def handle_failure(self, reason: str) -> None:
        """Append a numbered dump of all thread stacks to the dump file."""
        with self.lock:
            if self.dump_file:
                self.dump_stack(reason)
            else:
                self.logger.warning(
                    "[Watchdog]Failure detected for %s (pid=%d) due to %s "
                    "(dump_dir not configured)",
                    self.name,
                    os.getpid(),
                    reason,
                )
            # Read via the class to bypass the function descriptor, so a
            # plain `def handler(reason)` or lambda installed on `cls.handler`
            # is invoked as `handler(reason)`, not `handler(self, reason)`.
            handler = type(self).handler
            if handler is not None:
                handler(reason)

    def sample_stack(self, reason: str) -> tuple[str, int | None]:
        """Capture a live stack snapshot without invoking the failure handler."""
        with self.lock:
            frames = sys._current_frames()
            main_frame = frames.get(self.main_thread_id)
            if main_frame is None and not self.main_thread_id and frames:
                main_frame = next(iter(frames.values()))
            top_stack = format_top_stack(main_frame)
            seq = self.dump_stack(reason, frames=frames, log_info=False)
            return top_stack, seq

    def dump_stack(
        self,
        reason: str,
        frames: dict[int, Any] | None = None,
        log_info: bool = True,
    ) -> int | None:
        if not self.dump_file:
            return None
        try:
            os.makedirs(self.dump_dir, exist_ok=True)
            if frames is None:
                frames = sys._current_frames()
            thread_names = {
                t.ident: t.name for t in threading.enumerate() if t.ident is not None
            }
            seq = self.dump_seq
            with open(self.dump_file, "a") as f:
                f.write(
                    f"\n>>> Call stack dump #{seq} at "
                    f"{time.ctime()} due to {reason}\n\n"
                )
                for tid, frame in reversed(list(frames.items())):
                    name = "(Main)" if tid == self.main_thread_id else ""
                    tname = thread_names.get(tid)
                    label = f" [{tname}]" if tname else ""
                    f.write(f"--- {name}thread {tid} ---{label}\n")
                    traceback.print_stack(frame, file=f)
                f.write("\n" + "=" * 64 + "\n")
            self.dump_seq += 1
            if log_info:
                self.logger.info(
                    "[Watchdog]Dumped stack to %s due to %s", self.dump_file, reason
                )
            return seq
        except Exception as e:
            self.logger.warning(
                "[Watchdog]Failed to dump stack trace to %s: %s",
                self.dump_file,
                e,
            )
            return None

    @classmethod
    def set_handler(cls, handler) -> None:
        with cls.lock:
            cls.handler = handler

    def _check_loop(self) -> None:
        poll_interval: float = self.check_interval
        if self._tick_interval_s is not None:
            poll_interval = min(float(self.check_interval), self._tick_interval_s)
        while not self.stop_event.wait(poll_interval):
            now = time.monotonic()
            # While disabled, treat the watchdog as continuously fed so the
            # timeout window restarts once it is re-enabled.
            if not self.active:
                self.last_feed_time = now
            elif (
                now - self.last_feed_time > self.timeout
                and self.last_timeout_log < self.last_feed_time
            ):
                self.last_timeout_log = now
                self.handle_failure("feed timeout")

            if self._tick_callback is not None:
                self._tick_callback(now, self.active)

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.main_thread_id = threading.get_ident()
        self.thread = threading.Thread(
            target=self._check_loop,
            daemon=True,
            name=f"WatchDog_{self.name}",
        )
        self.feed()
        self.thread.start()
        self.logger.info(
            "[Watchdog]Started thread for %s (pid=%d)", self.name, os.getpid()
        )

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            # Keep a still-alive thread so a later start() won't spawn another.
            if not self.thread.is_alive():
                self.thread = None


_watch_dog: WatchDog = NoopWatchDog()


def get_watch_dog() -> WatchDog:
    """Return the process-wide WatchDog singleton."""
    return _watch_dog


def start_watch_dog(
    name: str,
    watchdog_config: WatchdogConfig,
    logger: Logger,
) -> WatchDog:
    """Start the process-wide watchdog if `watchdog_config.dump_dir` or
    `watchdog_config.slow_step_threshold_ms > 0` is set.

    Returns the WatchDog singleton either way.
    """
    global _watch_dog
    if not watchdog_config.dump_dir and watchdog_config.slow_step_threshold_ms <= 0:
        return _watch_dog

    logger.info(
        "[Watchdog]Start with timeout=%s check_interval=%s dump_dir=%s "
        "slow_step_threshold_ms=%s slow_step_cooldown_s=%s "
        "straggler_summary_interval_s=%s",
        watchdog_config.timeout,
        watchdog_config.check_interval,
        watchdog_config.dump_dir,
        watchdog_config.slow_step_threshold_ms,
        watchdog_config.slow_step_cooldown_s,
        watchdog_config.straggler_summary_interval_s,
    )
    if watchdog_config.dump_dir:
        faulthandler.enable(all_threads=True)
    wd = ThreadedWatchDog(name, watchdog_config, logger)
    if watchdog_config.slow_step_threshold_ms > 0:
        from vllm.utils.straggler import init_straggler_monitor

        init_straggler_monitor(name, watchdog_config, wd, logger)
    _watch_dog = wd
    _watch_dog.start()
    return _watch_dog
