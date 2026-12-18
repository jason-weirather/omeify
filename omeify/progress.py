from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps

from .terminal import escape_terminal

# Writer calls may be nested in a workflow. Keep bars local to that call,
# without reconfiguring the application's logging handlers or verbosity.
_bars: ContextVar[set | None] = ContextVar("omeify_progress_bars", default=None)


def with_progress[**P, R](operation: Callable[P, R]) -> Callable[P, R]:
    """Enable progress for a public operation with a keyword-only verbose flag."""
    @wraps(operation)
    def run(*args: P.args, **kwargs: P.kwargs) -> R:
        verbose = kwargs.get("verbose", False)
        if not isinstance(verbose, bool):
            raise TypeError("verbose must be a boolean")
        if not verbose or _bars.get() is not None:
            return operation(*args, **kwargs)
        active = set()
        token = _bars.set(active)
        try:
            return operation(*args, **kwargs)
        finally:
            _bars.reset(token)
            for bar in active:
                bar.close()

    return run


def _format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "unknown"
    hours, remainder = divmod(float(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if hours >= 1:
        return f"{int(hours):02d}:{int(minutes):02d}:{int(secs):02d}"
    return f"{int(minutes):02d}:{int(secs):02d}"


def _format_quantity(value: float, unit: str) -> str:
    if unit == "bytes":
        size = float(value)
        units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
        for label in units:
            if abs(size) < 1024.0 or label == units[-1]:
                if label == "B":
                    return f"{int(size):,} {label}"
                return f"{size:.2f} {label}"
            size /= 1024.0

    numeric = float(value)
    if numeric.is_integer():
        rendered = f"{int(numeric):,}"
    elif abs(numeric) < 10:
        rendered = f"{numeric:.2f}"
    else:
        rendered = f"{numeric:.1f}"
    return f"{rendered} {unit}"


class ProgressLogger:
    """Emit bounded progress through standard logging.

    INFO mode emits short progress records suitable for the CLI's single-line
    ``-v`` display. DEBUG mode retains the detailed line-oriented diagnostics
    used by ``-vv``. INFO progress updates at most every five seconds; DEBUG
    shortens the interval to one second.
    """

    def __init__(
        self,
        logger: logging.Logger,
        label: str,
        total: int,
        *,
        unit: str = "items",
        min_interval_seconds: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._logger = logger
        self.label = str(label)
        self.total = max(0, int(total))
        self.unit = str(unit)
        self._clock = clock
        self._enabled = logger.isEnabledFor(logging.INFO)
        self._debug = logger.isEnabledFor(logging.DEBUG)
        default_interval = 1.0 if self._debug else 5.0
        self._interval = (
            default_interval
            if min_interval_seconds is None
            else max(0.0, float(min_interval_seconds))
        )
        self._started = self._clock()
        self._last_log = self._started
        self._completed = 0
        self._finished = False
        self._stage = object()
        self._active = _bars.get()
        self._bar = None
        if self._active is not None:
            from tqdm.auto import tqdm

            self._bar = tqdm(total=self.total, desc=escape_terminal(self.label), unit=self.unit)
            self._active.add(self._bar)
        if self._enabled:
            if self._debug:
                self._logger.info(
                    "%s: starting (%s)",
                    self.label,
                    _format_quantity(self.total, self.unit),
                )
            else:
                self._log(self._started)
                if self.total == 0:
                    self._finished = True

    def update(self, completed: int, *, force: bool = False) -> None:
        """Record an absolute completed count and log when the interval expires."""

        if self._finished or (not self._enabled and self._bar is None):
            return
        normalized = max(self._completed, min(self.total, int(completed)))
        if self._bar is not None:
            self._bar.update(normalized - self._completed)
            if normalized == self.total:
                self.close()
        self._completed = normalized
        if not self._enabled:
            return
        now = self._clock()
        if not force and normalized < self.total and now - self._last_log < self._interval:
            return
        self._log(now)
        if normalized == self.total:
            self._finished = True

    def close(self) -> None:
        """Close a library bar without implying completion of a partial scan."""
        if self._bar is not None:
            self._active.discard(self._bar)
            self._bar.close()
            self._bar = None

    def finish(self) -> None:
        """Emit the final 100 percent line after a successful stage."""
        self.update(self.total)

    def _log(self, now: float) -> None:
        elapsed = max(0.0, now - self._started)
        fraction = 1.0 if self.total == 0 else self._completed / self.total
        rate = self._completed / elapsed if elapsed > 0 and self._completed > 0 else None
        remaining = self.total - self._completed
        eta = remaining / rate if rate not in {None, 0.0} else None

        if self._debug:
            rate_text = "unknown" if rate is None else f"{_format_quantity(rate, self.unit)}/s"
            self._logger.info(
                "%s: %5.1f%% (%s of %s, %s, elapsed %s, ETA %s)",
                self.label,
                100.0 * fraction,
                _format_quantity(self._completed, self.unit),
                _format_quantity(self.total, self.unit),
                rate_text,
                _format_duration(elapsed),
                _format_duration(eta),
            )
        else:
            suffix = (
                f" {_format_duration(elapsed)}"
                if fraction >= 1.0
                else ("" if eta is None else f" ETA {_format_duration(eta)}")
            )
            self._logger.info(
                "%s: %3.0f%%%s",
                self.label,
                100.0 * fraction,
                suffix,
                extra={
                    "omeify_progress": {
                        "stage": self._stage, "label": self.label, "total": self.total,
                        "unit": self.unit, "completed": self._completed,
                        "complete": fraction >= 1.0,
                    },
                },
            )
        self._last_log = now
