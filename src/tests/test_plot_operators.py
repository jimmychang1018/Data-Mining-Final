import unittest

import numpy as np

from src.plot_operators import diagonal_change, diagonal_table


class PlotOperatorsTests(unittest.TestCase):
    def test_diagonal_change_uses_signed_increase(self):
        # 感測器 1 增加 0.1、感測器 2 減少 0.5：取「增加最多」是 1，不是絕對值最大的 2
        before = np.diag([0.0, 0.5])
        after = np.diag([0.1, 0.0])
        change, top = diagonal_change(before, after)
        np.testing.assert_allclose(change, [0.1, -0.5])
        self.assertEqual(top, 0)

    def test_table_compares_with_paper_one_based(self):
        data = {"windows": np.stack([np.diag([0.2, 0.2, 0.2]), np.diag([0.2, 0.9, 0.2])])}
        position = {10: 0, 13: 1}
        pairs = [dict(id=1, name="a", before=10, after=13),
                 dict(id=2, name="b", before=10, after=13)]
        results = diagonal_table(data, position, pairs, "window", {1: 1, 2: 0})
        self.assertEqual(results[0]["top_sensor"], 2)        # index 1 → 印成 sensor 2
        self.assertEqual(results[0]["paper_sensor"], 2)
        self.assertTrue(results[0]["match"])
        self.assertFalse(results[1]["match"])


if __name__ == "__main__":
    unittest.main()
