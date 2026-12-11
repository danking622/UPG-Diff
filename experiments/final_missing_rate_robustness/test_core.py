import unittest

from . import core as c


class MissingRateProtocolTests(unittest.TestCase):
    def test_methods_and_rates(self):
        self.assertEqual(c.RATES, (10, 30, 50, 70))
        self.assertEqual(c.METHODS, ("hard", "concat", "ours_up"))

    def test_reuse_matrix(self):
        reused = {(r, m) for r in c.RATES for m in c.METHODS if c.is_reused_model(r, m, False)}
        self.assertEqual(reused, {(30, "hard"), (50, "hard"), (50, "concat"),
                                  (50, "ours_up"), (70, "hard")})
        self.assertFalse(any(c.is_reused_model(r, m, True) for r in c.RATES for m in c.METHODS))

    def test_grid_validation(self):
        spec = {"rates": [10], "sample_seeds": [51], "target_count": 24, "samples_per_target": 2}
        rows = [{"missing_percent": 10, "method": m, "sample_seed": 51, "generated_count": 48}
                for m in c.METHODS]
        c.validate_grid(rows, spec)
        with self.assertRaises(ValueError):
            c.validate_grid(rows[:-1], spec)


if __name__ == "__main__":
    unittest.main()

