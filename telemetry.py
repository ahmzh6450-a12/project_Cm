"""Structured logging and optional Sentry observability for project_Cm."""

import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import uuid


LOG_DIR_NAME = "logs"
LOG_FILE_NAME = "project_cm.log"


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event = getattr(record, "event", None)
        if event:
            payload["event"] = event
        session_id = getattr(record, "session_id", None)
        if session_id:
            payload["session_id"] = session_id
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_observability(project_dir: Path, session_id: str | None = None) -> tuple[logging.Logger, str]:
    """Configure rotating JSON file logging and optional Sentry error reporting."""
    active_session = session_id or uuid.uuid4().hex[:12]
    log_dir = project_dir / LOG_DIR_NAME
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / LOG_FILE_NAME

    logger = logging.getLogger("project_cm")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        file_handler = RotatingFileHandler(
            log_path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(_JsonFormatter())
        logger.addHandler(file_handler)

    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if dsn:
        try:
            import sentry_sdk  # type: ignore

            sentry_sdk.init(
                dsn=dsn,
                traces_sample_rate=0.0,
                send_default_pii=False,
            )
            log_event(logger, "info", "sentry_initialized", session_id=active_session)
        except Exception as exc:  # pragma: no cover - optional dependency
            log_event(
                logger,
                "warning",
                "sentry_init_failed",
                session_id=active_session,
                error=type(exc).__name__,
            )

    return logger, active_session


def log_event(
    logger: logging.Logger,
    level: str,
    event: str,
    session_id: str | None = None,
    **fields,
) -> None:
    """Emit a structured log event without logging sensitive secrets or raw PII."""
    log_fn = getattr(logger, level.lower(), logger.info)
    log_fn(
        event,
        extra={
            "event": event,
            "session_id": session_id,
            "fields": fields,
        },
    )
