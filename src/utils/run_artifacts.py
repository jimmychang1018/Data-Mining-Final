"""Timestamped run directories and console/file logs shared by both entrypoints."""

from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import logging
from zoneinfo import ZoneInfo

from src.utils.config import load_logging_config
from src.utils.logger import DEFAULT_LOGGING, setup_logger, close_logger


def local_time() -> datetime:
    return datetime.now(ZoneInfo("Asia/Taipei"))


class LogStream:
    """Route complete stdout/stderr lines through the configured logger."""

    def __init__(self, logger, level):
        self.logger, self.level = logger, level
        self.pending = ""

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            if line:
                self.logger.log(self.level, line)
        return len(text)

    def flush(self):
        if self.pending:
            self.logger.log(self.level, self.pending)
            self.pending = ""


@contextmanager
def run_artifacts(output_root: str | Path, kind: str, arguments: dict):
    """Yield a new timestamped directory; record status, stdout, stderr and errors."""
    root = Path(output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    while True:
        started = local_time()
        folder = root / (started.strftime("%Y%m%d_%H%M%S") + "_" + kind)
        try:
            folder.mkdir()  # atomic: never share an existing run directory
            break
        except FileExistsError:
            # Preserve the exact naming format when runs start in the same second.
            time.sleep(0.05)
    metadata = {
        "kind": kind, "status": "running", "started_at": started.isoformat(),
        "timezone": "Asia/Taipei", "python_executable": sys.executable,
        "arguments": arguments, "run_dir": str(folder),
    }
    manifest = folder / "run.json"
    def save_manifest():
        manifest.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str)
                            + "\n", encoding="utf-8")
    config_error = None
    try:
        settings = load_logging_config(arguments["config"])
    except Exception as exc:
        # Invalid configs still get a persistent failure log using default settings.
        settings, config_error = DEFAULT_LOGGING.copy(), exc
    logger = setup_logger(kind, run_dir=folder, config=settings)
    metadata["logging"] = settings
    metadata["log_path"] = str(folder / settings["log_dir"] / f"{kind}.log")
    save_manifest()
    timer = time.perf_counter()
    stdout, stderr = LogStream(logger, logging.INFO), LogStream(logger, logging.ERROR)
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            print(f"[{started.isoformat()}] START {kind}")
            print(f"Run directory: {folder}")
            print(f"Python: {sys.executable}")
            print("Arguments: " + json.dumps(arguments, ensure_ascii=False, default=str))
            try:
                if config_error is not None:
                    raise config_error
                yield folder
            except BaseException as exc:
                metadata["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
                metadata["error"] = f"{type(exc).__name__}: {exc}"
                logger.exception("Run failed")
                raise
            else:
                metadata["status"] = "completed"
            finally:
                metadata["finished_at"] = local_time().isoformat()
                metadata["elapsed_seconds"] = time.perf_counter() - timer
                save_manifest()
                print(f"[{metadata['finished_at']}] {metadata['status'].upper()} "
                      f"({metadata['elapsed_seconds']:.3f}s)")
    finally:
        stdout.flush()
        stderr.flush()
        close_logger(logger)
