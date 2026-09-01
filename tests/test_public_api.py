def test_public_api_imports():
    from flib import (
        Centralized,
        Decentralized,
        Experiment,
        ExperimentConfig,
        FedAvg,
        FullyConnected,
        Hierarchical,
        Median,
        ModelState,
        ModelUpdate,
        Ring,
        TorchNode,
        TrimmedMean,
        partition_dirichlet,
        partition_iid,
        partition_shards,
    )

    assert all(
        item is not None
        for item in (
            Centralized,
            Decentralized,
            Experiment,
            ExperimentConfig,
            FedAvg,
            FullyConnected,
            Hierarchical,
            Median,
            ModelState,
            ModelUpdate,
            Ring,
            TorchNode,
            TrimmedMean,
            partition_dirichlet,
            partition_iid,
            partition_shards,
        )
    )
