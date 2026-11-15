import unittest

import numpy as np

from src.warmup_experiment import apply_warmup, warmup_table


class WarmupExperimentTests(unittest.TestCase):
    def setUp(self):
        #                      0  1  2  3  4  5  6  7
        self.labels = np.array([0, 1, 0, 0, 0, 1, 1, 0])
        self.predictions = np.array([1, 1, 1, 0, 0, 1, 0, 1], dtype=np.int8)

    def test_apply_warmup_masks_prefix_without_changing_input(self):
        masked = apply_warmup(self.predictions, 3)
        self.assertEqual(masked.tolist(), [0, 0, 0, 0, 0, 1, 0, 1])
        self.assertEqual(self.predictions.tolist(), [1, 1, 1, 0, 0, 1, 0, 1])   # 原本的沒被改

    def test_table_counts(self):
        rows = warmup_table(self.predictions, self.labels, [3, 0])
        self.assertEqual([r["n"] for r in rows], [0, 3])                 # 自動排序
        base, warm = rows
        self.assertEqual((base["tp"], base["fp"], base["fn"]), (2, 3, 1))
        # 前 3 步：index 0、2 的誤報消失，index 1 的攻擊也一起被藏掉
        self.assertEqual((warm["tp"], warm["fp"], warm["fn"]), (1, 1, 2))
        self.assertEqual(warm["attack_in_warmup"], 1)
        self.assertEqual(warm["fp_removed"], 2)
        self.assertEqual(warm["tp_lost"], 1)

    def test_n_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            warmup_table(self.predictions, self.labels, [9])


if __name__ == "__main__":
    unittest.main()
