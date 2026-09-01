from flib import (
    Centralized,
    Experiment,
    ExperimentConfig,
    ExperimentResult,
    FedAvg,
    TorchNode,
)


def build_experiment(model_factory, synthetic_data, checkpoint_dir):
    client_datasets, test_loader = synthetic_data
    coordinator = TorchNode(
        "server",
        model_factory(),
        aggregate_fn=FedAvg().aggregate,
        seed=5,
    )
    clients = [
        TorchNode(f"client-{index}", model_factory(), seed=5 + index)
        for index in range(len(client_datasets))
    ]
    return Experiment(
        architecture=Centralized(coordinator=coordinator, clients=clients),
        client_datasets=client_datasets,
        test_loader=test_loader,
        config=ExperimentConfig(
            num_rounds=2,
            local_epochs=1,
            batch_size=4,
            seed=5,
            device="cpu",
            clients_per_round=2,
            checkpoint_dir=checkpoint_dir,
        ),
    )


def test_experiment_returns_typed_result(model_factory, synthetic_data, tmp_path):
    experiment = build_experiment(model_factory, synthetic_data, tmp_path)

    result = experiment.run(max_rounds=1)

    assert isinstance(result, ExperimentResult)
    assert result.completed_rounds == 1
    assert result.final_metrics["accuracy"] >= 0.0


def test_checkpoint_save_load_and_resume(model_factory, synthetic_data, tmp_path):
    experiment = build_experiment(model_factory, synthetic_data, tmp_path)
    experiment.run(max_rounds=1)
    checkpoint = experiment.save_checkpoint(tmp_path / "round-1.pt")

    restored = build_experiment(model_factory, synthetic_data, tmp_path)
    restored.load_checkpoint(checkpoint)

    assert restored.current_round == 1
    assert restored.round_results[0].metrics == experiment.round_results[0].metrics

    result = restored.resume()

    assert result.completed_rounds == 2
    assert len(result.rounds) == 2
