"""Hand-derived regression cases; deliberately no NumPy/SciPy reference call."""
import ast
from pathlib import Path
import unittest

from . import scalar_stats as s


class ScalarStatsTests(unittest.TestCase):
    def test_perfect_and_reversed_order(self):
        self.assertEqual(s.correlation([1, 2, 3], [2, 5, 9]), 1.0)
        self.assertEqual(s.correlation([1, 2, 3], [9, 5, 2]), -1.0)

    def test_average_rank_ties(self):
        self.assertEqual(s.rank_average([3, 1, 1, 2]), [3., .5, .5, 2.])
        self.assertAlmostEqual(s.correlation([1, 1, 2, 3], [1, 2, 2, 3]), 5/6)

    def test_nontrivial_untied_case(self):
        # Sum of squared rank differences is 8; 1-6*8/(5*(25-1))=0.6.
        self.assertAlmostEqual(s.correlation([1, 2, 3, 4, 5], [1, 4, 3, 2, 5]), .6)

    def test_constants_and_small_samples_are_undefined(self):
        for x, y in (([], []), ([1], [3]), ([1, 1], [2, 3]), ([2, 3], [1, 1])):
            self.assertIsNone(s.correlation(x, y))

    def test_invalid_inputs_fail(self):
        for x, y in (([1], [1, 2]), ([1, float("nan")], [2, 3]), ([1, 2], [3, float("inf")])):
            with self.assertRaises(ValueError):
                s.correlation(x, y)

    def test_scalar_module_has_no_numeric_runtime_dependency(self):
        tree = ast.parse(Path(s.__file__).read_text(encoding="utf-8"))
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.append(node.module)
        self.assertLessEqual(set(imports), {"__future__", "math"})


if __name__ == "__main__":
    unittest.main()
