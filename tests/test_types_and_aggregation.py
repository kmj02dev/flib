import pytest
import torch

from flib import FedAvg, Median, ModelUpdate, TrimmedMean


def test_fedavg_uses_num_samples_as_weights():
    updates = [
        ModelUpdate(
            node_id="a",
            state_dict={
                "weight": torch.tensor([1.0, 3.0]),
                "counter": torch.tensor(1),
            },
            num_samples=1,
        ),
        ModelUpdate(
            node_id="b",
            state_dict={
                "weight": torch.tensor([5.0, 7.0]),
                "counter": torch.tensor(2),
            },
            num_samples=3,
        ),
    ]

    result = FedAvg().aggregate(updates)

    assert torch.allclose(result["weight"], torch.tensor([4.0, 6.0]))
    assert result["counter"].item() == 2


def test_median_computes_coordinate_wise_robust_state():
    updates = [
        ModelUpdate(
            node_id=str(index),
            state_dict={"weight": torch.tensor([value])},
            num_samples=1,
        )
        for index, value in enumerate((1.0, 3.0, 100.0))
    ]

    result = Median().aggregate(updates)

    assert torch.equal(result["weight"], torch.tensor([3.0]))


def test_trimmed_mean_removes_coordinate_extremes():
    updates = [
        ModelUpdate(
            node_id=str(index),
            state_dict={"weight": torch.tensor([value])},
            num_samples=1,
        )
        for index, value in enumerate((-100.0, 1.0, 2.0, 3.0, 100.0))
    ]

    result = TrimmedMean(trim_ratio=0.2).aggregate(updates)

    assert torch.equal(result["weight"], torch.tensor([2.0]))


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"node_id": "", "num_samples": 1}, ValueError),
        ({"node_id": "a", "num_samples": 0}, ValueError),
        ({"node_id": "a", "num_samples": 1, "base_version": -1}, ValueError),
    ],
)
def test_model_update_validation(kwargs, error):
    values = {
        "node_id": "a",
        "state_dict": {"weight": torch.tensor([1.0])},
        "num_samples": 1,
    }
    values.update(kwargs)

    with pytest.raises(error):
        ModelUpdate(**values)
