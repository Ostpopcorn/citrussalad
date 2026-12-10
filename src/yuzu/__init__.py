
from ._splitter import Splitter

from .ParameterMapper import (
    ParameterMapper, 
    NoReshapeMap, 
    MapToRealVector, 
    MapEachLayerToVector,
    MapEachLayerToMatrix
)

from .advanced_reshapers import (
    reshape_map_numpy,
    reshape_inverse_map_numpy,
    reshape_map_torch,
    reshape_inverse_map_torch
)

from . import sampler

from . import nets

# Logistic loss is just BCE with logits from torch.
# This will not be used until a need is obvious.
# from . import loss_functions

from . import export

from . import utils

from ._agent import (
    Agent as Agent, Server as Server,
    create_agents,
    create_agents_dict,
    create_agent,
    create_central_server,
    synchronize_state_dicts
)

from .new_localupdate import (
    LocalUpdate,
)

from ._fedavg import (
    FedAvg,
)

LocalUpdateTorch = FedAvg

from ._fedprox import (
    FedProx
)

LocalTraining = FedAvg
ProximalLocalTraining = FedProx

from .Aggregator import (
    Aggregator,
    DictAggregator,
    WeightedAggregation,
)

