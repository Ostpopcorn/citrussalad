import torch
from dataclasses import dataclass

import copy
from typing import Hashable, List, TypeVar


from torch.nn import Module
from torch.utils.data import Dataset
from torch.optim.optimizer import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from .utils import optimizer_state_to

@dataclass
class Agent:
    id: int
    torch_model: Module
    dataset: Dataset
    optimizer: Optimizer
    lr_scheduler: LRScheduler

    def to(self, device: torch.device, non_blocking: bool = False) -> "Agent":
        """Move the model and the optimizer state to ``device``. Other attributes,
        such as a compressor, stay where they are.

        The optimizer keeps working because ``Module.to`` keeps the same Parameter
        objects between CPU and CUDA. It does not for the meta device.

        With ``non_blocking``, a copy to the CPU may still be running on return:
        synchronize before the CPU reads the model or the state.
        """
        self.torch_model.to(device, non_blocking=non_blocking)
        optimizer_state_to(self.optimizer, device, non_blocking=non_blocking)
        return self

    def cpu(self, non_blocking: bool = False) -> "Agent":
        return self.to(torch.device("cpu"), non_blocking=non_blocking)

@dataclass
class Server:
    torch_model: Module
    dataset: Dataset

AgentType = TypeVar("AgentType", bound=Agent)
ServerType = TypeVar("ServerType", bound=Server) 

def _constant_lr_scheduler_factory(optimizer):
    # factor=1: ConstantLR otherwise runs the first 5 steps at a third of the rate.
    return torch.optim.lr_scheduler.ConstantLR(optimizer=optimizer, factor=1.0)
    

def create_agent(id: int,
                 torch_model_factory,
                 optimizer_factory,
                 dataset: Dataset,
                 lr_scheduler_factory=None,
                 agent_class: type[AgentType] = Agent,
                 device = None,
                 **kwargs,
                 ) -> AgentType:
    
    if lr_scheduler_factory is None:
        lr_scheduler_factory = _constant_lr_scheduler_factory

    if device is None:
        device = torch.device('cpu')

    d = {"id":id,
            "torch_model":(m := torch_model_factory().to(device)),
            "optimizer":(o := optimizer_factory(m.parameters())),
            "lr_scheduler":lr_scheduler_factory(o),
            "dataset":dataset,
            }
    agent = agent_class(**d)
    for key,value in kwargs.items():
        setattr(agent,key, value)
    return agent

def create_agents(number_of_agents: int,
                  torch_model_factory,
                  optimizer_factory,
                  datasets,
                  lr_scheduler_factory= None,
                  agent_class: type[AgentType] = Agent,
                  device = None,
                  **kwargs) -> List[AgentType]:
    agents = []
    for i in range(number_of_agents):
        agent = create_agent(i,
                             torch_model_factory=torch_model_factory,
                             optimizer_factory=optimizer_factory,
                             dataset = datasets[i],
                             lr_scheduler_factory=lr_scheduler_factory,
                             agent_class=agent_class,
                             device=device,
                             **copy.deepcopy(kwargs)
                             )
        agents.append(agent)
    return agents

def create_agents_dict(number_of_agents: int,
                  torch_model_factory,
                  optimizer_factory,
                  datasets,
                  lr_scheduler_factory= None,
                  agent_class: type[AgentType] = Agent,
                  device = None,
                  **kwargs) -> dict[int, AgentType]:
    agent_list = create_agents(number_of_agents=number_of_agents,
                               torch_model_factory=torch_model_factory,
                               optimizer_factory=optimizer_factory,
                               datasets=datasets,
                               lr_scheduler_factory=lr_scheduler_factory,
                               agent_class=agent_class,
                               device=device,
                               **kwargs)
    return {agent.id: agent for agent in agent_list}
    
def create_central_server(agents,
                        torch_model_factory,
                        dataset: Dataset,
                        server_class: type[ServerType] = Server,
                        device = None,
                        **kwargs) -> ServerType:
    
    if device is None:
        device = torch.get_device(torch.tensor([1.]))

    d = {
        "torch_model":torch_model_factory().to(device),
        "dataset":dataset,
        }
    server = server_class(**d)

    extra_attr = {}
    for key in kwargs:
        extra_attr[key] = {}
    for agent in agents:
        if isinstance(agents,dict):
            id = agent
        else:
            id = agent.id
        for key,value in kwargs.items():
            extra_attr[id] = copy.deepcopy(value)
    for key in extra_attr:
        setattr(server,key,extra_attr[key])
    return server

def synchronize_state_dicts(*args):
    """
    Synchronize state dicts across agents and servers.

    Accepts any combination of:
    - Individual Agent or Server instances
    - list[Agent] or list[Server]
    - dict[int, Agent] or dict[int, Server]

    Uses the first Server's state_dict if available, otherwise the first Agent's.
    All agents and servers are synchronized to the same state_dict.

    Raises:
        TypeError: If any argument is not an Agent, Server, list, or dict of these types.
    """
    agents = []
    servers = []

    # Parse all arguments into agents and servers
    for arg in args:
        if isinstance(arg, dict):
            # Dict of agents or servers
            for key, value in arg.items():
                if isinstance(value, Agent):
                    agents.append(value)
                elif isinstance(value, Server):
                    servers.append(value)
                else:
                    raise TypeError(f"Dict value must be Agent or Server, got {type(value).__name__}")
        elif isinstance(arg, list):
            # List of agents or servers
            for item in arg:
                if isinstance(item, Agent):
                    agents.append(item)
                elif isinstance(item, Server):
                    servers.append(item)
                else:
                    raise TypeError(f"List item must be Agent or Server, got {type(item).__name__}")
        elif isinstance(arg, Agent):
            agents.append(arg)
        elif isinstance(arg, Server):
            servers.append(arg)
        else:
            raise TypeError(f"Argument must be Agent, Server, list, or dict, got {type(arg).__name__}")

    # Synchronize: servers first, then agents
    parameters = None

    for server in servers:
        if parameters is None:
            parameters = server.torch_model.state_dict()
        else:
            server.torch_model.load_state_dict(parameters)

    for agent in agents:
        if parameters is None:
            parameters = agent.torch_model.state_dict()
        else:
            agent.torch_model.load_state_dict(parameters)