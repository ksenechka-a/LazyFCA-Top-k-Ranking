import unittest
import numpy as np

from src.concept_lattice import build_pattern_lattice


class LatticeTests(unittest.TestCase):
    def test_closure_adds_internal_points(self):
        numeric = np.array([[1, 1], [3, 3], [2, 2], [2, 4]])
        concepts, edges = build_pattern_lattice(numeric, np.empty((4, 0), dtype=int))
        extents = {frozenset(c.extent) for c in concepts}
        self.assertNotIn(frozenset([0, 1]), extents)
        self.assertIn(frozenset([0, 1, 2]), extents)
        for upper, lower in edges:
            a = frozenset(concepts[upper].extent)
            b = frozenset(concepts[lower].extent)
            self.assertTrue(b < a)
            self.assertFalse(any(b < middle < a for middle in extents))

    def test_equal_descriptions_are_not_separate_singletons(self):
        concepts, _ = build_pattern_lattice(np.array([[2], [2]]), np.array([[0], [0]]))
        self.assertEqual({c.extent for c in concepts}, {(), (0, 1)})

    def test_categorical_wildcard(self):
        concepts, _ = build_pattern_lattice(np.array([[1], [1]]), np.array([[0], [1]]))
        self.assertEqual({c.extent for c in concepts}, {(), (0,), (1,), (0, 1)})
        top = next(c for c in concepts if c.extent == (0, 1))
        self.assertEqual(top.intent.cats, (-1,))
        bottom = next(c for c in concepts if not c.extent)
        self.assertIsNone(bottom.intent)


if __name__ == "__main__":
    unittest.main()
