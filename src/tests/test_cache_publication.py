from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.step1.cache import CACHE_FILES, stage_cache


def write_bundle(folder, content=b"prepared"):
    with stage_cache(folder) as staging:
        for name in CACHE_FILES:
            (staging / name).write_bytes(content)


class CachePublicationTests(unittest.TestCase):
    def test_partial_publication_rolls_back_and_retry_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = folder / "measurements.csv"
            raw.write_text("raw")
            replace = Path.replace

            def fail_at_second_array(source, target):
                if source.name == "test.npz":
                    raise OSError("simulated disk error")
                return replace(source, target)

            with patch.object(Path, "replace", fail_at_second_array):
                with self.assertRaisesRegex(OSError, "disk error"):
                    write_bundle(folder)
            self.assertEqual(list(folder.iterdir()), [raw])
            write_bundle(folder)
            self.assertTrue(all((folder / name).read_bytes() == b"prepared" for name in CACHE_FILES))

    def test_competing_publication_preserves_first_complete_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "prepared"
            with self.assertRaises(FileExistsError):
                with stage_cache(folder) as staging:
                    for name in CACHE_FILES:
                        (staging / name).write_bytes(b"loser")
                    write_bundle(folder, b"winner")
            self.assertTrue(all((folder / name).read_bytes() == b"winner" for name in CACHE_FILES))
