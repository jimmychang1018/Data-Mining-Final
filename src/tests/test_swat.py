from pathlib import Path
import tempfile
import unittest

import numpy as np
from openpyxl import Workbook

from src.step1.data import load_array, prepare_data
from src.step1.swat import load_swat_excel, prepare_swat, timestamp_audit, validate_reference_versions


def write_workbook(path, values, labels, *, reverse=False, stage_header=True):
    workbook = Workbook()
    sheet = workbook.active
    order = list(range(51))
    if reverse:
        order.reverse()
    if stage_header:
        sheet.append(["P1", "P2"])
    else:
        sheet.append([])
    sheet.append([" Timestamp", *[f" S{i} " for i in order], "Normal/Attack"])
    for i, (row, label) in enumerate(zip(values, labels)):
        sheet.append([f"28/12/2015 10:00:{i:02d} AM", *[row[j] for j in order], label])
    workbook.save(path)
    workbook.close()


class SWaTTests(unittest.TestCase):
    def test_v1_must_remove_exactly_the_first_1800_rows(self):
        v0 = np.arange(1810).reshape(-1, 1)
        self.assertEqual(validate_reference_versions(v0, v0[1800:]), 1800)
        for v1 in (v0, v0[1799:], v0[1801:], v0[1800:][::-1]):
            with self.subTest(rows=len(v1)), self.assertRaisesRegex(ValueError, "1,800"):
                validate_reference_versions(v0, v1)

    def test_raw_cache_aligns_columns_and_downsamples_exactly_once(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train = np.arange(20 * 51, dtype=float).reshape(20, 51)
            test = np.arange(21 * 51, dtype=float).reshape(21, 51) + 10000
            labels = ["Normal"] * 5 + ["A ttack"] * 5 + ["Attack"] * 6 + ["Normal"] * 5
            write_workbook(root / "SWaT_Dataset_Normal_v0.xlsx", train, ["Normal"] * 20)
            write_workbook(root / "SWaT_Dataset_Attack_v0.xlsx", test, labels,
                           reverse=True, stage_header=False)
            folder = root / "prepared"
            manifest = prepare_swat(root, folder)
            self.assertEqual(manifest["stored_downsample"], 1)
            self.assertEqual(manifest["train_header_row"], 2)
            self.assertEqual(manifest["test_header_row"], 2)
            actual_train, _ = load_array(folder / "train.npy")
            actual_test, y = load_array(folder / "test.npz")
            np.testing.assert_array_equal(actual_train, train)
            np.testing.assert_array_equal(actual_test, test)
            self.assertTrue(manifest["test_timestamps"]["consecutive_one_second"])
            prepared = prepare_data(actual_train, actual_test, y, downsample=10)
            self.assertEqual(prepared.test.shape, (2, 51))
            np.testing.assert_array_equal(prepared.labels, [0, 1])
            np.testing.assert_allclose(prepared.mean, train.mean(axis=0))
            expected = np.median(test[:20].reshape(2, 10, 51), axis=1)
            np.testing.assert_allclose(prepared.test, (expected-train.mean(0))/train.std(0))
            self.assertEqual(prepare_swat(root, folder), manifest)
            moved = root / "moved_inputs"
            moved.mkdir()
            for original in root.glob("*.xlsx"):
                original.rename(moved / original.name)
            self.assertEqual(prepare_swat(moved, folder), manifest)
            with (folder / "train.npy").open("ab") as handle:
                handle.write(b"modified")
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare_swat(moved, folder)

    def test_unknown_partial_cache_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            x = np.ones((2, 51))
            for split in ("Normal", "Attack"):
                write_workbook(root / f"SWaT_Dataset_{split}_v0.xlsx", x, ["Normal"] * 2)
            folder = root / "prepared"
            folder.mkdir()
            np.save(folder / "train.npy", x)
            before = (folder / "train.npy").read_bytes()
            with self.assertRaises(FileExistsError):
                prepare_swat(root, folder)
            self.assertEqual((folder / "train.npy").read_bytes(), before)

    def test_training_attacks_and_changed_sources_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_path = root / "SWaT_Dataset_Normal_v0.xlsx"
            test_path = root / "SWaT_Dataset_Attack_v0.xlsx"
            x = np.ones((2, 51))
            write_workbook(train_path, x, ["Normal", "Attack"])
            write_workbook(test_path, x, ["Normal", "Attack"])
            folder = root / "prepared"
            with self.assertRaisesRegex(ValueError, "normal reference"):
                prepare_swat(root, folder)
            self.assertFalse(folder.exists())
            write_workbook(train_path, x, ["Normal"] * 2)
            prepare_swat(root, folder)
            write_workbook(train_path, x * 2, ["Normal"] * 2)
            with self.assertRaisesRegex(FileExistsError, "source/version mismatch"):
                prepare_swat(root, folder)

    def test_bad_values_and_labels_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.xlsx"
            values = np.ones((2, 51), dtype=object)
            for labels in (["Normal", "unknown"], ["Normal", None]):
                write_workbook(path, values, labels)
                with self.assertRaises(ValueError):
                    load_swat_excel(path)
            values[0, 0] = None
            write_workbook(path, values, ["Normal"] * 2)
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                load_swat_excel(path)

    def test_duplicate_sensor_names_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "duplicate.xlsx"
            workbook = Workbook()
            workbook.active.append(["Timestamp", *(["sensor"] * 51), "Normal/Attack"])
            workbook.save(path)
            workbook.close()
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_swat_excel(path)

    def test_time_irregularities_reported_without_changing_rows(self):
        times = np.array(["2015-12-28T10:00:00", "2015-12-28T10:00:01",
                          "2015-12-28T10:00:01", "2015-12-28T10:00:03"], dtype="datetime64[s]")
        audit = timestamp_audit(times)
        self.assertEqual(audit["duplicate_steps"], 1)
        self.assertEqual(audit["other_steps"], 1)
        self.assertFalse(audit["consecutive_one_second"])


if __name__ == "__main__":
    unittest.main()
