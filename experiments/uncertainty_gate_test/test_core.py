import unittest
from . import core as c


class CoreTests(unittest.TestCase):
    def test_frozen_protocol(self):
        self.assertEqual(c.SAMPLE_SEEDS, (51, 52, 53))
        self.assertEqual(len(c.METHODS), 6)
        self.assertEqual(c.METHODS[1], "posterior")
        self.assertEqual(c.METHODS[3], "shuffled_dynamic")

    def test_checkpoint_routing(self):
        paths = {method: str(c.checkpoint(method)) for method in c.METHODS}
        self.assertIn("gate_r1_v1", paths["mean"])
        self.assertIn("ap_uncertainty_pilot_v1", paths["posterior"])
        self.assertIn("uncertainty_gate_factorial_v1", paths["shuffled_static"])
        self.assertEqual(len(set(paths.values())), 6)


if __name__ == "__main__":
    unittest.main()
