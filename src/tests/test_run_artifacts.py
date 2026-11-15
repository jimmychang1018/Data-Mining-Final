"""Check run isolation, logs, failure records, and logger handler ownership."""

from datetime import datetime, timedelta
import io
import json
import logging
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from src.utils.run_artifacts import run_artifacts
from src.utils.logger import setup_logger, close_logger

CONFIG = Path(__file__).resolve().parents[2] / "config.json"


class RunArtifactsTests(unittest.TestCase):
    def test_same_timestamp_runs_are_isolated_and_logged(self):
        fixed_time = datetime(2026, 10, 10, 9, 0, tzinfo=ZoneInfo("Asia/Taipei"))
        with tempfile.TemporaryDirectory() as root:
            with patch("src.utils.run_artifacts.local_time", return_value=fixed_time):
                with run_artifacts(root, "detect", {"config": CONFIG}) as first:
                    print("first 中文")
                    print("stderr message", file=sys.stderr)
            next_second = fixed_time + timedelta(seconds=1)
            with patch("src.utils.run_artifacts.local_time", side_effect=[fixed_time, next_second, next_second]), \
                 patch("src.utils.run_artifacts.time.sleep"):
                with run_artifacts(root, "detect", {"config": CONFIG}) as second:
                    print("second only")
            self.assertNotEqual(first, second)
            self.assertEqual(first.name, "20261010_090000_detect")
            self.assertEqual(second.name, "20261010_090001_detect")
            text = (first / "logs/detect.log").read_text()
            self.assertIn("first 中文", text)
            self.assertIn("ERROR", text)
            self.assertIn("stderr message", text)
            self.assertNotIn("second only", text)
            metadata = json.loads((first / "run.json").read_text())
            self.assertEqual(metadata["status"], "completed")
            self.assertIn("+08:00", metadata["started_at"])

    def test_failure_persists_traceback_and_status(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "broken input"):
                with run_artifacts(root, "detect", {"config": CONFIG}) as folder:
                    raise ValueError("broken input")
            text = (folder / "logs/detect.log").read_text()
            self.assertIn("Traceback", text)
            self.assertIn("ValueError: broken input", text)
            self.assertEqual(json.loads((folder / "run.json").read_text())["status"], "failed")

    def test_logger_respects_config_and_preserves_root_handlers(self):
        root_logger = logging.getLogger()
        handler = logging.StreamHandler(io.StringIO())
        root_logger.addHandler(handler)
        try:
            with tempfile.TemporaryDirectory() as folder:
                logger = setup_logger("test", run_dir=folder, config={
                    "log_level": "DEBUG", "log_dir": "custom_logs",
                    "log_to_console": False, "console_log_level": "ERROR",
                })
                logger.debug("debug detail")
                path = close_logger(logger)
                self.assertIn("debug detail", Path(path).read_text())
                self.assertEqual(Path(path).parent.name, "custom_logs")
                self.assertEqual(logger.handlers, [])
                self.assertIn(handler, root_logger.handlers)
        finally:
            root_logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    unittest.main()
