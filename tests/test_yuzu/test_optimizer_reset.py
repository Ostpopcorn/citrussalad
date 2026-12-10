import copy

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

import yuzu


def make_agent(model: nn.Module, momentum: float = 0.9) -> yuzu.Agent:
    torch.manual_seed(0)
    dataset = TensorDataset(torch.randn(64, 5), torch.randint(0, 3, (64,)))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=momentum)
    return yuzu.Agent(id=0,
                      torch_model=model,
                      dataset=dataset,
                      optimizer=optimizer,
                      lr_scheduler=torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0))


def train_round(updater, agent, seed):
    # The same seed gives the same batch order in both trajectories.
    torch.manual_seed(seed)
    updater.train(agent)


@pytest.mark.parametrize("updater", [yuzu.FedAvg(num_epochs=1, num_steps=4),
                                     yuzu.FedProx(mu=0.1, num_epochs=1, num_steps=4)],
                         ids=["fedavg", "fedprox"])
def test_state_is_empty_after_training(updater):
    agent = make_agent(nn.Linear(5, 3))
    train_round(updater, agent, seed=1)
    assert len(agent.optimizer.state) == 0


def test_next_round_matches_a_fresh_optimizer():
    torch.manual_seed(0)
    model = nn.Linear(5, 3)
    reset = make_agent(copy.deepcopy(model))
    fresh = make_agent(copy.deepcopy(model))
    updater = yuzu.FedAvg(num_epochs=1, num_steps=4)

    train_round(updater, reset, seed=1)
    train_round(updater, fresh, seed=1)
    fresh.optimizer = torch.optim.SGD(fresh.torch_model.parameters(), lr=0.1, momentum=0.9)
    train_round(updater, reset, seed=2)
    train_round(updater, fresh, seed=2)

    for a, b in zip(reset.torch_model.parameters(), fresh.torch_model.parameters()):
        assert torch.equal(a, b)


def test_state_is_kept_when_reset_is_off():
    torch.manual_seed(0)
    model = nn.Linear(5, 3)
    kept = make_agent(copy.deepcopy(model))
    reset = make_agent(copy.deepcopy(model))
    keeping = yuzu.FedAvg(num_epochs=1, num_steps=4)
    keeping.reset_optimizer_state = False
    resetting = yuzu.FedAvg(num_epochs=1, num_steps=4)

    for seed in (1, 2):
        train_round(keeping, kept, seed)
        train_round(resetting, reset, seed)

    assert len(kept.optimizer.state) > 0
    assert not torch.equal(kept.torch_model.weight, reset.torch_model.weight)


def test_reset_is_exported():
    assert yuzu.FedAvg(num_epochs=1, num_steps=4).export_config()["reset optimizer state"] is True
    off = yuzu.FedProx(mu=0.1, num_epochs=1, num_steps=4)
    off.reset_optimizer_state = False
    assert off.export_config()["reset optimizer state"] is False
    # Set on the instance, not the class.
    assert yuzu.FedAvg(num_epochs=1, num_steps=4).reset_optimizer_state is True


def test_default_device_is_per_instance():
    a = yuzu.FedAvg(num_epochs=1, num_steps=4)
    b = yuzu.FedAvg(num_epochs=1, num_steps=4)
    assert a.default_device == torch.device("cpu")
    a.default_device = torch.device("meta")
    assert a.default_device == torch.device("meta")
    assert b.default_device == torch.device("cpu")
