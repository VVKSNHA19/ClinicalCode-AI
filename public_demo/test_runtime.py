import unittest
from runtime import CASES, softmax, accepted, encode_case
import numpy as np

class Tests(unittest.TestCase):
    def test_scores(self):
        p=softmax(np.arange(20))
        self.assertAlmostEqual(float(p.sum()),1)
        self.assertEqual(p.argmax(),19)
    def test_invalid_logits(self):
        with self.assertRaises(ValueError):
            softmax([1,2])
    def test_threshold(self):
        self.assertTrue(accepted(.95,.95))
        self.assertFalse(accepted(.94,.95))
    def test_no_arbitrary_input(self):
        with self.assertRaises(ValueError):
            encode_case(None,"nonexistent arbitrary text")
    def test_fixed_cases(self):
        self.assertEqual(len(CASES),3)

if __name__=="__main__":
    unittest.main()
