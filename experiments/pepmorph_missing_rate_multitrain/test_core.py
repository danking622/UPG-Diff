from __future__ import annotations

import unittest

from . import core as c


class TestCore(unittest.TestCase):
    def test_rate_paths_are_distinct(self):
        self.assertEqual(set(c.RATES), {10, 30, 50, 70})
        self.assertEqual(set(c.NEW_RATES), {10, 30, 70})
        self.assertEqual(len({c.data_root(rate) for rate in c.RATES}), 4)

    def test_protocol_constants(self):
        self.assertEqual(c.TRAIN_SEEDS, (42, 123, 2026))
        self.assertEqual(c.SAMPLE_SEEDS, (51, 52, 53))
        self.assertEqual(c.METHOD, "pepmorph_adapted")


if __name__ == "__main__":
    unittest.main()

