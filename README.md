# FLib

FLib is a composable federated learning library for PyTorch. It separates local
training, aggregation, network topology, federated architecture, and experiment
execution so that each part can be replaced independently.

FLib currently provides:

- sample-weighted FedAvg;
- centralized federated learning;
- synchronous decentralized learning with configurable topology;
- two-level hierarchical learning with explicit client groups;
- configurable PyTorch nodes;
- callbacks, typed results, and resumable checkpoints.

## Installation

Install the core package:

```bash
python -m pip install -e .
```

Install development and vision dependencies:

```bash
python -m pip install -e ".[dev,vision]"
```

FLib requires Python 3.10 or later. Torch is a core dependency. Torchvision is
only required for vision examples such as MNIST.

## Five-minute quickstart

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from flib import Centralized, Experiment, ExperimentConfig, FedAvg


class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, inputs):
        return self.linear(inputs)


features = torch.randn(120, 4)
labels = (features[:, 0] > 0).long()
client_datasets = [
    TensorDataset(features[index:index + 40], labels[index:index + 40])
    for index in range(0, 120, 40)
]
test_loader = DataLoader(TensorDataset(features, labels), batch_size=32)

experiment = Experiment(
    model_factory=MyModel,
    client_datasets=client_datasets,
    test_loader=test_loader,
    architecture=Centralized(aggregator=FedAvg()),
    config=ExperimentConfig(
        num_rounds=3,
        local_epochs=1,
    ),
)

result = experiment.run()
print(result.final_metrics)
```

## Main concepts

### ModelUpdate

`ModelUpdate` represents one local model update. It contains the producing node,
model state, sample count, base model version, and local metrics. Aggregators
consume `ModelUpdate` objects rather than unstructured dictionaries.

### TorchNode

`TorchNode` owns a local model, optimizer, data loader, training loop, and
evaluation logic. The following behaviors are injectable:

- `optimizer_factory`;
- `loss_fn`;
- `train_step`;
- `evaluation_fn`;
- metric functions;
- gradient clipping through `max_grad_norm`.

Pass node options to `Experiment` with `node_kwargs`:

```python
experiment = Experiment(
    ...,
    node_kwargs={
        "optimizer_factory": lambda parameters: torch.optim.Adam(
            parameters,
            lr=1e-3,
        ),
        "loss_fn": nn.CrossEntropyLoss(),
        "max_grad_norm": 1.0,
    },
)
```

### Aggregator

An `Aggregator` combines typed model updates. Architectures receive an aggregator
through constructor injection and never hard-code FedAvg.

### Architecture

An `Architecture` owns the communication and aggregation pattern for each round.
Every architecture supports initialization, round execution, state export, and
state restoration.

### Experiment

`Experiment` creates nodes, sets random seeds, initializes the selected
architecture, runs rounds, invokes callbacks, and saves or restores checkpoints.

## Data partitioning

FLib provides IID and label-skewed Non-IID partition functions:

```python
from flib import partition_dirichlet, partition_iid, partition_shards

iid_clients = partition_iid(dataset, num_clients=10, seed=42)

dirichlet_clients = partition_dirichlet(
    dataset,
    num_clients=10,
    alpha=0.3,
    min_size=20,
    seed=42,
)

shard_clients = partition_shards(
    dataset,
    num_clients=10,
    shards_per_client=2,
    seed=42,
)
```

Smaller Dirichlet `alpha` values create stronger label skew. Shard partitioning
sorts examples by label and assigns a fixed number of label-contiguous shards to
each client. Labels are inferred from `TensorDataset`, `Subset`, or a dataset's
`targets` or `labels` attribute. For custom datasets, pass `labels=` explicitly.

## Architectures

### Centralized

```python
from flib import Centralized, FedAvg

architecture = Centralized(aggregator=FedAvg())
```

Selected clients train from one coordinator model and return updates to the
coordinator for aggregation.

### Decentralized

```python
from flib import Decentralized, FedAvg, FullyConnected, Ring

ring_architecture = Decentralized(
    aggregator=FedAvg(),
    topology=Ring(),
)

fully_connected_architecture = Decentralized(
    aggregator=FedAvg(),
    topology=FullyConnected(),
)
```

Peers train locally, then synchronously combine their own update with updates
from topology neighbors. The evaluation model is the sample-weighted mean of all
peer models and does not participate in training.

### Hierarchical

```python
from flib import FedAvg, Hierarchical

architecture = Hierarchical(
    aggregator=FedAvg(),
    client_groups={
        "edge-a": ["client-1", "client-2"],
        "edge-b": ["client-3", "client-4"],
    },
)
```

Client groups are explicit. FLib does not infer groups from client count. Each
edge group aggregates its clients, and the cloud aggregates edge updates using
the total sample count of each group.

## Using a custom model

FLib only requires a zero-argument model factory that returns a PyTorch module:

```python
experiment = Experiment(
    model_factory=lambda: MyModel(hidden_size=128),
    ...,
)
```

The core package does not depend on MNIST, CNNs, or torchvision. The MNIST CNN is
kept under `examples/mnist`.

## Implementing a custom aggregator

```python
import torch

from flib import Aggregator, ModelUpdate


class MeanAggregator(Aggregator):
    def aggregate(self, updates: list[ModelUpdate]):
        if not updates:
            raise ValueError("At least one update is required.")

        return {
            name: torch.stack(
                [update.state_dict[name] for update in updates]
            ).mean(dim=0)
            for name in updates[0].state_dict
        }
```

Inject it into any architecture:

```python
architecture = Centralized(aggregator=MeanAggregator())
```

## Checkpointing and resume

Enable automatic checkpoints with `checkpoint_interval`:

```python
config = ExperimentConfig(
    num_rounds=10,
    checkpoint_dir="checkpoints",
    checkpoint_interval=2,
)
```

Save and restore explicitly:

```python
experiment.run(max_rounds=3)
experiment.save_checkpoint("checkpoints/round-3.pt")

restored = Experiment(
    model_factory=MyModel,
    client_datasets=client_datasets,
    test_loader=test_loader,
    architecture=Centralized(aggregator=FedAvg()),
)
restored.load_checkpoint("checkpoints/round-3.pt")
result = restored.resume()
```

Checkpoints contain node models and optimizers, architecture state, current
round, configuration, completed round results, Python and Torch random states,
CUDA random states when available, and the FLib version.

## Callbacks

`ConsoleLogger` reproduces command-line progress output without placing `print`
calls in the core training logic:

```python
from flib import ConsoleLogger

experiment = Experiment(..., callbacks=[ConsoleLogger()])
```

Custom callbacks can implement `on_experiment_start`, `on_round_start`,
`on_round_end`, `on_experiment_end`, and `on_error`.

## MNIST example

```bash
python examples/mnist/quickstart.py
```

The example downloads MNIST through torchvision, creates five IID client
partitions, trains a CNN with centralized FedAvg, and saves a final checkpoint.

## Project structure

```text
src/flib/
├── aggregation/       Aggregator interface and FedAvg
├── architecture/      Centralized, decentralized, and hierarchical execution
├── topology/          Ring and fully connected peer graphs
├── callbacks.py       Callback interface and console logging
├── config.py          Validated experiment configuration
├── experiment.py      Experiment lifecycle and checkpoints
├── node.py            Generic PyTorch node
├── partition.py       Dataset partition helpers
└── types.py           Typed updates and results

examples/mnist/
├── model.py           Example-only MNIST CNN
└── quickstart.py      Runnable MNIST experiment

tests/                 Synthetic unit and integration tests
```

## Development

```bash
python -m pytest
ruff check src tests examples
mypy src/flib
```
