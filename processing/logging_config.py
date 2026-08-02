# processing/logging_config.py
"""
Production-grade logging for the RSS Intelligence Platform.

One function to rule them all:  ``setup_logging()``
Call it exactly once at every program entry point (pipeline.py, api_backend.py,
chat_cli.py, graph_sync.py, Airflow DAG tasks, ...).  Library modules must NOT
call it — they just do::

    import logging
    logger = logging.getLogger(__name__)

and rely on the root configuration the entry point installed.

Features
--------
* Dual sink: colored console (dev) + rotating file (prod) + dedicated errors.log
* Format switch: ``console`` (human, colored) or ``json`` (one JSON doc per line
  — ready for ELK / Datadog / CloudWatch / Loki ingestion)
* Config-driven from ``config/settings.yaml`` ``logging:`` block, with env-var
  overrides: ``LOG_LEVEL``, ``LOG_FORMAT``, ``LOG_DIR``, ``LOG_JSON``
* Idempotent — calling it twice will NOT duplicate handlers
* Silences chatty third-party libraries (urllib3, transformers, neo4j, cmdstanpy…)
* Captures uncaught exceptions through the logger (``sys.excepthook``)
* Captures ``warnings.warn()`` through the logger (``logging.captureWarnings``)
* Per-logger context via the standard ``extra={...}`` kwarg — extras are
  preserved in JSON mode and shown inline in console mode
* Zero external dependencies (stdlib only — no python-json-logger, no structlog)

Usage
-----
Entry point::

    from logging_config import setup_logging
    setup_logging(component="pipeline")

Library module::

    import logging
    logger = logging.getLogger(__name__)
    logger.info("processed %d articles", n, extra={"batch_id": batch_id})
"""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

# Reserved LogRecord attributes — anything outside this set in record.__dict__
# is treated as a user-supplied `extra=` field and emitted in the output.
_RESERVED_LOGRECORD_ATTRS = {
    "args", "asctime", "created", "exc_info", "exc_text", "filename",
    "funcName", "levelname", "levelno", "lineno", "message", "module",
    "msecs", "msg", "name", "pathname", "process", "processName",
    "relativeCreated", "stack_info", "thread", "threadName", "taskName",
}

# ANSI colors for console formatter (no colorama dependency — these are supported
# by modern Windows terminals, Linux TTYs, and every CI log viewer).
_LEVEL_COLORS = {
    "DEBUG":    "\033[36m",  # cyan
    "INFO":     "\033[32m",  # green
    "WARNING":  "\033[33m",  # yellow
    "ERROR":    "\033[31m",  # red
    "CRITICAL": "\033[1;41m",  # white on red
}
_COLOR_RESET = "\033[0m"
_COLOR_DIM = "\033[2m"

# Module-level flag so repeated calls to setup_logging() stay idempotent
_CONFIGURED: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Formatters
# ─────────────────────────────────────────────────────────────────────────────

class ConsoleFormatter(logging.Formatter):
    """Human-readable, colorized console output.

    Layout: ``HH:MM:SS.mmm LEVEL    logger.name :: message {extras}``
    Tracebacks are indented and dimmed for readability.
    """

    _USE_COLOR = sys.stderr.isatty() or os.environ.get("FORCE_COLOR") == "1"

    def format(self, record: logging.LogRecord) -> str:
        ts = time.strftime("%H:%M:%S", self.converter(record.created))
        ts = f"{ts}.{int(record.msecs):03d}"

        level = record.levelname
        if self._USE_COLOR:
            color = _LEVEL_COLORS.get(level, "")
            level_str = f"{color}{level:<8}{_COLOR_RESET}"
            name_str = f"{_COLOR_DIM}{record.name}{_COLOR_RESET}"
        else:
            level_str = f"{level:<8}"
            name_str = record.name

        message = record.getMessage()

        # Surface user `extra=` fields inline so they're visible in dev
        extras = {
            k: v for k, v in record.__dict__.items()
            if k not in _RESERVED_LOGRECORD_ATTRS and not k.startswith("_")
        }
        extras_str = ""
        if extras:
            pairs = " ".join(f"{k}={v!r}" for k, v in extras.items())
            extras_str = f" {_COLOR_DIM}[{pairs}]{_COLOR_RESET}" if self._USE_COLOR else f" [{pairs}]"

        line = f"{ts} {level_str} {name_str} :: {message}{extras_str}"

        if record.exc_info:
            tb = self.formatException(record.exc_info)
            indented = "\n".join("    " + ln for ln in tb.splitlines())
            if self._USE_COLOR:
                indented = f"{_COLOR_DIM}{indented}{_COLOR_RESET}"
            line = f"{line}\n{indented}"
        if record.stack_info:
            line = f"{line}\n{record.stack_info}"
        return line


class JsonFormatter(logging.Formatter):
    """One-JSON-doc-per-line formatter for structured log ingestion.

    Fields are stable and indexable: timestamp, level, logger, message, module,
    function, line, process, thread, plus any ``extra=`` fields the caller passed,
    plus ``exception`` with the full traceback when present.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: Dict[str, Any] = {
            "timestamp": time.strftime(
                "%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)
            ) + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "process": record.process,
            "thread": record.threadName,
        }

        # Preserve user-supplied extras (request_id, component, batch_id, ...)
        for key, value in record.__dict__.items():
            if key in _RESERVED_LOGRECORD_ATTRS or key.startswith("_"):
                continue
            payload[key] = _json_safe(value)

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack"] = record.stack_info

        return json.dumps(payload, ensure_ascii=False, default=str)


def _json_safe(value: Any) -> Any:
    """Best-effort coercion of arbitrary values into JSON-serializable form."""
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return repr(value)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(
    component: Optional[str] = None,
    level: Optional[str] = None,
    log_dir: Optional[str] = None,
    json_mode: Optional[bool] = None,
    force: bool = False,
) -> logging.Logger:
    """Configure the root logger. Call once per process.

    Parameters
    ----------
    component : str, optional
        Short name of the running program (``"pipeline"``, ``"api"``,
        ``"graph_sync"``). Injected into every record as ``extra={"component": ...}``
        so logs from a multi-service deployment can be attributed to a source.
    level : str, optional
        Override log level (``DEBUG`` / ``INFO`` / …). Falls back to env var
        ``LOG_LEVEL`` and then to ``settings.yaml``.
    log_dir : str, optional
        Override log directory. Falls back to env var ``LOG_DIR``, then settings.
    json_mode : bool, optional
        Force JSON format. Falls back to env var ``LOG_JSON`` / ``LOG_FORMAT``,
        then settings.
    force : bool
        Re-run setup even if already configured. Use only in tests.

    Returns
    -------
    logging.Logger
        The root logger, already configured.
    """
    global _CONFIGURED
    if _CONFIGURED and not force:
        return logging.getLogger()

    cfg = _load_logging_config()

    # Env vars always win — easy tuning in containers without rebuilds
    level_name = (
        level
        or os.environ.get("LOG_LEVEL")
        or cfg.get("level", "INFO")
    ).upper()
    log_level = getattr(logging, level_name, logging.INFO)

    fmt_env = os.environ.get("LOG_FORMAT")
    json_env = os.environ.get("LOG_JSON")
    if json_mode is None:
        if json_env is not None:
            json_mode = json_env.lower() in ("1", "true", "yes", "on")
        elif fmt_env:
            json_mode = fmt_env.lower() == "json"
        else:
            json_mode = cfg.get("format", "console").lower() == "json"

    log_dir_path = Path(
        log_dir
        or os.environ.get("LOG_DIR")
        or cfg.get("log_dir", "logs")
    )

    formatter: logging.Formatter = JsonFormatter() if json_mode else ConsoleFormatter()

    root = logging.getLogger()
    # Clear any pre-existing handlers (e.g. from a stray basicConfig) so we
    # don't double-log. This is why setup_logging() must own the root logger.
    for h in list(root.handlers):
        root.removeHandler(h)
    root.setLevel(log_level)

    # ── Console handler ─────────────────────────────────────────────────────
    if cfg.get("console_enabled", True):
        console_h = logging.StreamHandler(stream=sys.stderr)
        console_h.setLevel(log_level)
        console_h.setFormatter(formatter)
        root.addHandler(console_h)

    # ── Rotating file handler (main log) ────────────────────────────────────
    file_handlers_ok = False
    if cfg.get("file_enabled", True):
        try:
            log_dir_path.mkdir(parents=True, exist_ok=True)

            main_path = log_dir_path / cfg.get("log_file", "platform.log")
            file_h = logging.handlers.RotatingFileHandler(
                filename=str(main_path),
                maxBytes=int(cfg.get("max_bytes", 10 * 1024 * 1024)),
                backupCount=int(cfg.get("backup_count", 10)),
                encoding="utf-8",
            )
            file_h.setLevel(log_level)
            # File handler always uses JSON when json_mode — otherwise a plain
            # non-colored console format for grep-ability.
            file_h.setFormatter(
                JsonFormatter() if json_mode else logging.Formatter(
                    fmt="%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            root.addHandler(file_h)

            # Dedicated errors file — fast triage when something breaks
            err_path = log_dir_path / cfg.get("error_file", "errors.log")
            err_h = logging.handlers.RotatingFileHandler(
                filename=str(err_path),
                maxBytes=int(cfg.get("max_bytes", 10 * 1024 * 1024)),
                backupCount=int(cfg.get("backup_count", 10)),
                encoding="utf-8",
            )
            err_h.setLevel(logging.ERROR)
            err_h.setFormatter(
                JsonFormatter() if json_mode else logging.Formatter(
                    fmt="%(asctime)s [%(levelname)-8s] %(name)s (%(filename)s:%(lineno)d): %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S",
                )
            )
            root.addHandler(err_h)
            file_handlers_ok = True
        except OSError as e:
            # Disk full, read-only FS, missing permissions — log to console
            # and keep running. Never let logging setup crash the process.
            sys.stderr.write(
                f"[logging_config] WARN: could not create log files in {log_dir_path}: {e}\n"
            )

    # ── Component tag (injected into every record via a filter) ─────────────
    if component:
        root.addFilter(_ComponentFilter(component))

    # ── Silence chatty third-party loggers ──────────────────────────────────
    for name, lvl in (cfg.get("quiet_loggers") or {}).items():
        try:
            logging.getLogger(name).setLevel(getattr(logging, str(lvl).upper(), logging.WARNING))
        except Exception:
            pass

    if cfg.get("capture_warnings", True):
        logging.captureWarnings(True)
        # Suppress noisy SWIG C-extension DeprecationWarnings (SwigPyPacked /
        # SwigPyObject have no __module__ attribute). These come from lxml and
        # similar libraries on Python 3.12+ and are completely harmless.
        warnings.filterwarnings(
            "ignore",
            message=r".*SwigPy.*has no __module__.*",
            category=DeprecationWarning,
        )
        warnings.filterwarnings(
            "ignore",
            message=r".*builtin type.*has no __module__.*",
            category=DeprecationWarning,
        )
        warnings.simplefilter("default")  # show each other warning once

    # ── Uncaught exception hook ─────────────────────────────────────────────
    sys.excepthook = _log_uncaught_exception

    _CONFIGURED = True

    boot = logging.getLogger("logging_config")
    boot.info(
        "logging initialized",
        extra={
            "level": level_name,
            "format": "json" if json_mode else "console",
            "log_dir": str(log_dir_path) if file_handlers_ok else None,
            "component": component or "-",
        },
    )
    return root


def get_logger(name: str) -> logging.Logger:
    """Convenience wrapper. Equivalent to ``logging.getLogger(name)``.

    Kept as a public symbol so callers have one obvious import path::

        from logging_config import get_logger
        logger = get_logger(__name__)
    """
    return logging.getLogger(name)


# ─────────────────────────────────────────────────────────────────────────────
# Internals
# ─────────────────────────────────────────────────────────────────────────────

class _ComponentFilter(logging.Filter):
    """Inject a static ``component`` field onto every record."""

    def __init__(self, component: str) -> None:
        super().__init__()
        self._component = component

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "component"):
            record.component = self._component
        return True


def _load_logging_config() -> Dict[str, Any]:
    """Pull the ``logging:`` block out of settings.yaml. Safe to fail — we
    fall back to sensible defaults if the file or block is missing."""
    try:
        # Lazy import so that logging_config itself has no runtime dependency
        # on database.py (which imports psycopg2 etc.).
        from database import load_config  # type: ignore
        cfg = load_config() or {}
    except Exception:
        return {}
    return cfg.get("logging", {}) or {}


def _log_uncaught_exception(exc_type, exc_value, exc_traceback):
    """Route otherwise-unhandled exceptions through the logger so they land in
    the error file and any JSON sink — instead of vanishing to stderr."""
    if issubclass(exc_type, KeyboardInterrupt):
        # Preserve normal Ctrl-C behavior
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    logging.getLogger("uncaught").critical(
        "Uncaught exception",
        exc_info=(exc_type, exc_value, exc_traceback),
    )


if __name__ == "__main__":
    # Smoke test: python logging_config.py
    setup_logging(component="selftest")
    log = get_logger("logging_config.selftest")
    log.debug("debug message (hidden unless LOG_LEVEL=DEBUG)")
    log.info("info message", extra={"batch_id": 42, "source": "smoke-test"})
    log.warning("warning message")
    log.error("error message — this also goes to errors.log")
    try:
        1 / 0
    except ZeroDivisionError:
        log.exception("caught an exception with traceback")
    log.info("done")
