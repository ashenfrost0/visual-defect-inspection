from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from inspection import CLASSES, SIZE, make_split, predict, surface, train


class InspectionTests(unittest.TestCase):
    def test_split_is_repeatable_and_uses_distinct_random_streams(self):
        left, labels = make_split("train", 3, 41).tensors
        right, _ = make_split("test", 3, 41).tensors
        self.assertTrue(torch.equal(left, make_split("train", 3, 41).tensors[0]))
        self.assertFalse(any(torch.equal(a, b) for a in left for b in right))
        self.assertEqual(tuple(left.shape), (12, 1, SIZE, SIZE))
        self.assertEqual(set(labels.tolist()), set(range(len(CLASSES))))

    def test_training_writes_weights_that_can_classify_an_image(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            report = train(path, samples=3, epochs=1, seed=41, threads=1)
            self.assertEqual(sum(map(sum, report["held_out_test"]["confusion_matrix"])), report["test_examples"])
            image = np.rint(255 * surface(np.random.default_rng(121), 1)).astype(np.uint8)
            Image.fromarray(image).save(path / "image.png")
            output = predict(path / "image.png", path / "weights.pt")
            self.assertIn(output["label"], CLASSES)
            self.assertAlmostEqual(sum(output["probabilities"].values()), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
