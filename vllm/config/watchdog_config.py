# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pydantic import Field

from vllm.config.utils import config

_DEFAULT_TIMEOUT = 300
_DEFAULT_CHECK_INTERVAL = 10
_DEFAULT_SLOW_STEP_THRESHOLD_MS = 0.0
_DEFAULT_SLOW_STEP_COOLDOWN_S = 10.0
_DEFAULT_STRAGGLER_SUMMARY_INTERVAL_S = 60.0


@config
class WatchdogConfig:
    """Configuration for the stack-dump watchdog and straggler detector.

    The watchdog runs a background thread that periodically checks whether the
    main thread has fed it in time. If not, it dumps the stack traces of all
    threads to a dump file for debugging.

    When `slow_step_threshold_ms` is set to a positive value, the watchdog also
    identifies stragglers in large-scale deployments via rate-limited live stack
    sampling during slow local phases, local worker RPC late-start detection,
    and cross-rank DP skew attribution.
    """

    timeout: int = Field(default=_DEFAULT_TIMEOUT, gt=0)
    """Timeout in seconds after which the watchdog considers the process to be
    stuck and dumps stack traces. Must be greater than 0."""

    check_interval: int = Field(default=_DEFAULT_CHECK_INTERVAL, gt=0)
    """Interval in seconds at which the watchdog checks for feed timeouts."""

    dump_dir: str = ""
    """Directory to save stack dump files. Empty string disables hang stack
    dumps (and file dumps for slow steps, though slow-step warnings still log
    when `slow_step_threshold_ms > 0`)."""

    slow_step_threshold_ms: float = Field(
        default=_DEFAULT_SLOW_STEP_THRESHOLD_MS, ge=0.0, allow_inf_nan=False
    )
    """Threshold in milliseconds for slow-step and straggler detection. When
    greater than 0, the watchdog samples live thread stacks (rate-limited)
    whenever local step work exceeds this threshold, flags late worker RPC
    starts, and attributes cross-rank DP stragglers. Must be configured
    consistently across DP ranks when DP is enabled. 0 disables slow-step and
    straggler detection."""

    slow_step_cooldown_s: float = Field(
        default=_DEFAULT_SLOW_STEP_COOLDOWN_S, gt=0.0, allow_inf_nan=False
    )
    """Minimum interval in seconds between rate-limited slow-step stack samples
    and straggler warnings per process."""

    straggler_summary_interval_s: float = Field(
        default=_DEFAULT_STRAGGLER_SUMMARY_INTERVAL_S, ge=0.0, allow_inf_nan=False
    )
    """Interval in seconds for logging a periodic summary of observed slow steps
    and cross-rank stragglers. 0 disables periodic summaries."""
