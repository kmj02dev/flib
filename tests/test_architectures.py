import torch

from flib import (
    Centralized,
    Decentralized,
    Experiment,
    ExperimentConfig,
    FedAvg,
    FullyConnected,
    Hierarchical,
)


def make_experiment(
    model_factory,
    synthetic_data,
    architecture,
    num_rounds=1,
):
    client_datasets, test_loader = synthetic_data
    return Experiment(
        model_factory=model_factory,
        client_datasets=client_datasets,
        test_loader=test_loader,
        architecture=architecture,
        config=ExperimentConfig(
            num_rounds=num_rounds,
            local_epochs=1,
            batch_size=4,
            seed=7,
            device="cpu",
        ),
    )


def test_centralized_round_executes(model_factory, synthetic_data):
    experiment = make_experiment(
        model_factory,
        synthetic_data,
        Centralized(FedAvg()),
    )

    result = experiment.run()

    assert result.completed_rounds == 1
    assert result.rounds[0].selected_node_ids
    assert result.final_metrics["accuracy"] >= 0.0


def test_decentralized_updates_are_synchronous(model_factory, synthetic_data):
    client_datasets, test_loader = synthetic_data
    client_datasets = client_datasets[:2]
    experiment = Experiment(
        model_factory=model_factory,
        client_datasets=client_datasets,
        test_loader=test_loader,
        architecture=Decentralized(FedAvg(), FullyConnected()),
        config=ExperimentConfig(
            num_rounds=1,
            batch_size=4,
            seed=11,
            device="cpu",
        ),
    )

    experiment.run()
    first_state = experiment.architecture.nodes[0].model.state_dict()
    second_state = experiment.architecture.nodes[1].model.state_dict()

    assert all(
        torch.allclose(first_state[name], second_state[name]) for name in first_state
    )


def test_hierarchical_group_aggregation(model_factory, synthetic_data):
    architecture = Hierarchical(
        aggregator=FedAvg(),
        client_groups={
            "edge-a": ["client-1", "client-2"],
            "edge-b": ["client-3"],
        },
    )
    experiment = make_experiment(
        model_factory,
        synthetic_data,
        architecture,
    )

    result = experiment.run()

    assert set(architecture.edge_states) == {"edge-a", "edge-b"}
    assert result.rounds[0].metadata["groups"] == ("edge-a", "edge-b")
