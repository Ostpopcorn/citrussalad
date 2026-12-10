# citrussalad

Python packages for simulating federated learning with PyTorch:

- **yuzu**: agents, local training, data splits across agents, datasets and models.
  - Local training: `FedAvg` and `FedProx`, also available as `LocalTraining` and `ProximalLocalTraining`.
  - Datasets: MNIST, Fashion-MNIST, CIFAR-10/100, CelebA, EuroSAT, Shakespeare, Oxford Pets, VOC2012 and the libSVM datasets (a9a, w8a, phishing, mushrooms, epsilon, RCV1). Each one is split among the agents, IID or not.
  - Models: LeNet, a small CNN, ResNets, U-Net, a character LSTM and linear models and MLPs.
  - Parameter mappers, which turn a model's parameters into a vector and back.
- **pomelo**: compression of model updates.
  - Quantizers and sparsifiers.
  - Predictors, which predict an update from earlier ones.
  - `LayerApplicator`, which applies an operator to each layer of a model separately.

yuzu does not depend on pomelo.

Results of experiments are stored with [satsuma](https://github.com/Ostpopcorn/satsuma), which is a separate package.

## Installation

citrussalad needs Python 3.11 or later. Install it from GitHub, pinned to a tag:

```sh
pip install "citrussalad @ git+https://github.com/Ostpopcorn/citrussalad.git@<tag>"
```

For development, clone the repository and run:

```sh
uv sync
uv run pytest
```

Tests that need a dataset are skipped when it is not present. Run `uv run pytest --download-data` to fetch the datasets first.

## Example

Train one agent locally for five steps:

```python
import torch
from torch import nn
from torch.utils.data import TensorDataset
from yuzu import create_agent, LocalTraining

X = torch.randn(100, 10)
y = torch.randint(0, 2, (100,))

agent = create_agent(
    id=0,
    torch_model_factory=lambda: nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 2)),
    optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.1),
    dataset=TensorDataset(X, y),
)

trainer = LocalTraining(batch_size=20, num_steps=5, loss_func=nn.CrossEntropyLoss)
loss = trainer.train(agent)
```

## License

MIT, see [LICENSE](LICENSE).
