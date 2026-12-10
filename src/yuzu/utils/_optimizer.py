"""Moving the state of a ``torch.optim.Optimizer`` between devices."""

import torch
from torch.optim import Optimizer


def optimizer_state_to(optimizer: Optimizer,
                       device: torch.device,
                       non_blocking: bool = False) -> None:
    """Move the optimizer state, e.g. momentum buffers, to ``device``.

    Optimizers have no ``.to()``, and their state stays where ``step()`` created
    it when the model moves. A ``step`` counter moves only in fused or capturable
    groups, as in ``Optimizer.load_state_dict``.

    With ``non_blocking``, a copy to the CPU may still be running on return:
    synchronize before the CPU reads the state.
    """
    for group in optimizer.param_groups:
        step_follows = group.get("fused") or group.get("capturable")
        for param in group["params"]:
            # get, not [], so parameters without state get no empty entry.
            state = optimizer.state.get(param)
            if not state:
                continue
            for key, value in state.items():
                if isinstance(value, torch.Tensor) and (key != "step" or step_follows):
                    state[key] = value.to(device, non_blocking=non_blocking)
