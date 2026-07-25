import pytest
import torch

from hwopt.evaluator import _macro_f1


def test_macro_f1_uses_ground_truth_classes():
    labels = torch.tensor([0, 1, 1, 1])
    predicted = torch.tensor([0, 0, 2, 1])
    # class 0 F1 = 2/3; class 1 F1 = 1/2. Predicted-only class 2 is not
    # a ground-truth evaluation class but still contributes a false negative.
    assert _macro_f1(predicted, labels) == pytest.approx((2 / 3 + 1 / 2) / 2)
