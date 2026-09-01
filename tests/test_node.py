import torch

from flib import TorchNode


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
