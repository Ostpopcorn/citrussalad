import torch
from torch import nn

from yuzu import create_agent
from yuzu.export import export_lr_config


def optimizer(lr=0.01):
    return torch.optim.SGD(nn.Linear(2, 1).parameters(), lr=lr)


def test_constant_rate_is_a_number():
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer(), factor=1.0)
    assert export_lr_config(scheduler) == 0.01


def test_warmup_is_exported():
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer())
    assert export_lr_config(scheduler) == {"type": "Constant", "lr0": 0.01,
                                           "factor": 1 / 3, "total_iters": 5}


def test_default_agent_scheduler_is_constant_from_the_first_step():
    agent = create_agent(id=0, dataset=None, device=torch.device("cpu"),
                         torch_model_factory=lambda: nn.Linear(2, 1),
                         optimizer_factory=lambda p: torch.optim.SGD(p, lr=0.01))
    rates = []
    for _ in range(7):
        rates.append(agent.lr_scheduler.get_last_lr()[0])
        agent.optimizer.step()
        agent.lr_scheduler.step()
    assert rates == [0.01] * 7
