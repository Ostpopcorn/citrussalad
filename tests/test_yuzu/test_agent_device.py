import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

import yuzu
from yuzu.utils import optimizer_state_to

# Moving the state alone: Module.to("meta") would replace the Parameter objects.
META = torch.device("meta")
CPU = torch.device("cpu")

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def make_agent(optimizer_factory) -> yuzu.Agent:
    torch.manual_seed(0)
    model = nn.Linear(5, 3)
    dataset = TensorDataset(torch.randn(64, 5), torch.randint(0, 3, (64,)))
    optimizer = optimizer_factory(model.parameters())
    return yuzu.Agent(id=0,
                      torch_model=model,
                      dataset=dataset,
                      optimizer=optimizer,
                      lr_scheduler=torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0))


def sgd(params):
    return torch.optim.SGD(params, lr=0.1, momentum=0.9)


def train_keeping_state(agent: yuzu.Agent) -> None:
    updater = yuzu.FedAvg(num_epochs=1, num_steps=4)
    updater.reset_optimizer_state = False
    updater.train(agent)


def momentum_buffers(agent: yuzu.Agent) -> dict[str, torch.Tensor]:
    return {name: agent.optimizer.state[param]["momentum_buffer"]
            for name, param in agent.torch_model.named_parameters()}


@pytest.mark.parametrize("non_blocking", [False, True])
def test_momentum_moves(non_blocking):
    agent = make_agent(sgd)
    train_keeping_state(agent)

    optimizer_state_to(agent.optimizer, META, non_blocking=non_blocking)
    for buffer in momentum_buffers(agent).values():
        assert buffer.device == META


@pytest.mark.parametrize("fused", [False, True], ids=["plain", "fused"])
def test_adam_step_moves_only_when_fused(fused):
    agent = make_agent(lambda p: torch.optim.Adam(p, lr=0.1, fused=fused))
    train_keeping_state(agent)

    optimizer_state_to(agent.optimizer, META)
    for param in agent.torch_model.parameters():
        state = agent.optimizer.state[param]
        assert state["exp_avg"].device == META
        assert state["exp_avg_sq"].device == META
        assert state["step"].device == (META if fused else CPU)


def test_empty_state_gets_no_entries():
    agent = make_agent(sgd)
    optimizer_state_to(agent.optimizer, META)
    assert len(agent.optimizer.state) == 0


@needs_cuda
def test_agent_round_trip_keeps_model_and_state_together():
    agent = make_agent(sgd)
    train_keeping_state(agent)
    weight = agent.torch_model.weight.detach().clone()
    before = {name: buffer.clone() for name, buffer in momentum_buffers(agent).items()}
    cuda = torch.device("cuda")

    assert agent.to(cuda, non_blocking=True) is agent
    assert agent.torch_model.weight.device.type == "cuda"
    for buffer in momentum_buffers(agent).values():
        assert buffer.device.type == "cuda"

    assert agent.cpu(non_blocking=True) is agent
    torch.cuda.synchronize()
    assert torch.equal(agent.torch_model.weight, weight)
    for name, buffer in momentum_buffers(agent).items():
        assert buffer.device == CPU
        assert torch.equal(buffer, before[name])


@needs_cuda
@pytest.mark.parametrize("updater", [yuzu.FedAvg(num_epochs=1, num_steps=4),
                                     yuzu.FedProx(mu=0.1, num_epochs=1, num_steps=4)],
                         ids=["fedavg", "fedprox"])
def test_train_brings_parked_state_to_the_device(updater):
    agent = make_agent(sgd)
    updater.reset_optimizer_state = False
    cuda = torch.device("cuda")
    updater.train(agent, device=cuda)
    agent.cpu(non_blocking=True)
    torch.cuda.synchronize()

    updater.train(agent, device=cuda)
    for buffer in momentum_buffers(agent).values():
        assert buffer.device.type == "cuda"
