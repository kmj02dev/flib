import pytest
import torch

from flib import FedAvg, ModelUpdate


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
