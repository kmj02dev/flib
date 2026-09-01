import pytest
import torch

from flib import AggregationNotConfiguredError, FedAvg, ModelUpdate, TorchNode


def test_same_seed_selects_the_same_clients(model_factory):
    candidates = [
        TorchNode(f"client-{index}", model_factory(), seed=index) for index in range(5)
    ]
    first = TorchNode("first", model_factory(), seed=99)
    second = TorchNode("second", model_factory(), seed=99)

    first_ids = [node.node_id for node in first.select(candidates, 3)]
    second_ids = [node.node_id for node in second.select(candidates, 3)]

    assert first_ids == second_ids


def test_torch_node_runs_on_cpu(model_factory, synthetic_data):
    client_datasets, test_loader = synthetic_data
    node = TorchNode(
        "cpu-node",
        model_factory(),
        train_loader=torch.utils.data.DataLoader(
            client_datasets[0],
            batch_size=4,
        ),
        eval_loader=test_loader,
        device="cpu",
    )

    update = node.train()
    evaluation = node.evaluate()

    assert update.num_samples == len(client_datasets[0])
    assert evaluation.num_samples == 36
    assert "accuracy" in evaluation.metrics


def test_node_aggregate_applies_result_to_its_model(model_factory):
    node = TorchNode(
        "server",
        model_factory(),
        aggregate_fn=FedAvg().aggregate,
    )
    target_state = {
        name: torch.ones_like(tensor)
        for name, tensor in node.model.state_dict().items()
    }
    update = ModelUpdate("client", target_state, num_samples=1)

    result = node.aggregate([update])

    assert node.model_version == 1
    assert all(torch.equal(result[name], target_state[name]) for name in result)
    assert all(
        torch.equal(node.model.state_dict()[name], target_state[name])
        for name in target_state
    )


def test_node_without_aggregate_function_raises_clear_error(model_factory):
    node = TorchNode("client", model_factory())
    state = {
        name: tensor.detach().clone()
        for name, tensor in node.model.state_dict().items()
    }
    update = ModelUpdate("peer", state, num_samples=1)

    with pytest.raises(
        AggregationNotConfiguredError,
        match="no aggregate_fn configured",
    ):
        node.aggregate([update])
