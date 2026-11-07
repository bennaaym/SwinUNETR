import unittest

import torch
from monai.transforms import Activations, AsDiscrete


class ValidationPostprocessingTests(unittest.TestCase):
    def test_sigmoid_predictions_are_independently_binarized(self):
        logits = torch.tensor(
            [
                [[[-2.0, 0.0], [2.0, 4.0]]],
                [[[4.0, 2.0], [0.0, -2.0]]],
                [[[0.1, -0.1], [3.0, -3.0]]],
            ]
        )
        post_sigmoid = Activations(sigmoid=True)
        post_pred = AsDiscrete(argmax=False, threshold=0.5)

        prediction = post_pred(post_sigmoid(logits))

        self.assertTrue(torch.all((prediction == 0) | (prediction == 1)))
        self.assertEqual(set(torch.unique(prediction).tolist()), {0.0, 1.0})
        self.assertEqual(prediction.shape, logits.shape)


if __name__ == "__main__":
    unittest.main()
