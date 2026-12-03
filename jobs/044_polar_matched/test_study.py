import unittest

import numpy as np

from study import choose


class AdaptiveGrid(unittest.TestCase):
    def test_extension_then_bisection(self):
        dbs = [170, 270, 370]
        counts = np.array([[1200, 80, 800], [800, 50, 100], [500, 30, 0]])
        self.assertEqual(choose(1, dbs, counts), [70, 570])
        self.assertEqual(choose(2, dbs, counts), [220])
        confirm = choose(4, dbs, counts)
        self.assertTrue({170, 250, 270, 290, 370}.issubset(confirm))

    def test_disagreements_and_target_tie(self):
        dbs = [170, 270, 370]
        counts = np.array([[120, 600, 900], [220, 150, 700], [100, 100, 500]])
        self.assertEqual(choose(2, dbs, counts), [220, 320])
        self.assertTrue({170, 255, 270, 285, 370}.issubset(choose(4, dbs, counts)))


if __name__ == "__main__":
    unittest.main()
