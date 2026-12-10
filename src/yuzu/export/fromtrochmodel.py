from typing import Callable
import torch

def export_lr_config(lr):
    match(lr):
        case torch.optim.lr_scheduler.ConstantLR():
            lr0 = lr.optimizer.param_groups[0]['initial_lr']
            # A bare number means the rate is lr0 from the first step. ConstantLR scales
            # it by factor for the first total_iters steps (by default 1/3 for 5 steps),
            # which is a warmup and is exported as such.
            if lr.factor == 1 or lr.total_iters == 0:
                return lr0
            return {"type":"Constant",
                    "lr0":lr0,
                    "factor":lr.factor,
                    "total_iters":lr.total_iters,
                    }

        case torch.optim.lr_scheduler.CosineAnnealingLR():
            return {"type":"CosineAnnealing",
                    "T_max":lr.T_max,
                    "lr0":lr.optimizer.param_groups[0]['initial_lr'],
                    "lr_min":lr.eta_min,
                    }
        case _:
            raise RuntimeError(f"Unexpected lr scheduler of type \"{type(lr)}\"")


def export_optim_config(optimizer):
    match(optimizer):
        case torch.optim.SGD():
            # Constant lr is a bit special.
            return {
                "optimizer":"SGD",
                "weight decay":optimizer.param_groups[0]["weight_decay"],
                "momentum":optimizer.param_groups[0]["momentum"]
            }
        case torch.optim.Adam():
            return {
                "optimizer":"Adam",
                "weight decay":optimizer.param_groups[0]["weight_decay"],
                "betas":optimizer.param_groups[0]["betas"]
            }
        case _:
            raise RuntimeError(f"Unexpected optimizer of type \"{type(optimizer)}\"")
        
def export_model_config(torch_model):
    # Handle DataParallel models:

    if isinstance(torch_model,torch.nn.DataParallel):
        module = torch_model.module
    else:
        module = torch_model

    name = None
    if hasattr(module,"network_name"):
        name = module.network_name
    # Check if model has a export_config method
    if hasattr(module,"export_config"):
        export_config = getattr(module,"export_config")
        if isinstance(module,Callable):
            config:dict = export_config()
            if name:
                config["name"] = name
            return config
    
    if name:
        return name

    # possibility to wirte for custom networks. 
    match(module):
        case _:
            raise RuntimeError(f"Unexpected optimizer of type \"{type(module)}\"")