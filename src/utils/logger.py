import logging
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo


DEFAULT_LOGGING = {
    "log_level": "INFO", "log_dir": "logs", "log_to_console": True,
    "console_log_level": "INFO",
}


class TaipeiFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):
        return datetime.fromtimestamp(record.created, ZoneInfo("Asia/Taipei")).isoformat(
            timespec="milliseconds"
        )

def get_log_level(level_str: str) -> int:
    level_str = level_str.upper()
    mapping = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    return mapping.get(level_str, logging.INFO)


def setup_logger(method: str, *, run_dir: str | Path, config: dict | None = None):
    """Create a per-run logger without modifying the application's root logger.

    ``config`` contains the four fields under config.json's logging section.
    Files live inside run_dir/log_dir; file and console levels are independent.
    """
    settings = DEFAULT_LOGGING if config is None else config
    folder = Path(run_dir).resolve()
    logger = logging.getLogger(f"topoma.{method}.{folder.name}")
    close_logger(logger)
    logger.propagate = False
    level = get_log_level(settings["log_level"])
    console_level = get_log_level(settings["console_log_level"])
    logger.setLevel(min(level, console_level) if settings["log_to_console"] else level)
    formatter = TaipeiFormatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # console
    if settings["log_to_console"]:
        ch = logging.StreamHandler()
        ch.setLevel(console_level)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    # file
    log_dir = folder / settings["log_dir"]
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_dir / f"{method}.log", encoding="utf-8")
    fh.setLevel(level)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger

def close_logger(logger):
    logfile = None
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            logfile =  handler.baseFilename
    
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    return logfile
