import abc
from typing import Any, Iterable, Generator, Union, Optional

import torch.nn.functional as F


from ._agent import Agent

class LocalUpdate(metaclass=abc.ABCMeta):
    def __init__(self) -> None:
        pass

    def itrain(self, agents: Union[Iterable[Agent], Agent]) -> Generator:
        """Interface to train a set of agents. This function allows for training in a for loop."""
        if isinstance(agents, Iterable):
            for d in agents:
                yield self.train(d)
        else:
            yield self.train(agents)

    @abc.abstractmethod
    def train(self, agent: Agent):
        return

    """This is a method which is used by
    all objects to export a config dict."""
    @abc.abstractmethod
    def export_config(self, d:Optional[dict] = None) -> dict:
        if d is None:
            d = {}
        return d
    
