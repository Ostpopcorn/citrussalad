from copy import deepcopy
from typing import Any, Callable, TypeVar
from collections import OrderedDict
from ._compressor import Compressor
from ._devicemixin import DeviceMixin
import torch

OperatorType = TypeVar('OperatorType', bound=Compressor)

class LayerApplicator(DeviceMixin):
    def __init__(
        self,
        operator: OperatorType,
        reference_dict: OrderedDict,
        *,
        blacklist_keys: list = []
    ) -> None:
        super().__init__()
        self._operator_dict: OrderedDict[Any, OperatorType] = OrderedDict()
        for key in reference_dict:
            if key not in blacklist_keys:
                self._operator_dict[key] = deepcopy(operator)
    
    def __getitem__(self, key: Any) -> OperatorType:
        return self._operator_dict[key]
    
    def apply(
        self,
        function: str,
        data_input: OrderedDict,
        *args: Any,
        **kwargs: Any
    ) -> OrderedDict:
        output = OrderedDict()
        for key in data_input:
            if key in self._operator_dict:
                output[key] = getattr(self._operator_dict[key], function)(
                    data_input[key], *args, **kwargs
                )
            else:
                output[key] = data_input[key]
        return output
    
    def call_w_operator(
        self,
        function: Callable,
        *args: Any,
        **kwargs: Any
    ) -> OrderedDict:
        return self.call(function, self._operator_dict, *args, **kwargs)
    
    def get_operator_dicts(self) -> OrderedDict[Any, OperatorType]:
        return self._operator_dict
    
    @classmethod
    def modify(
        cls,
        function: Callable,
        data: OrderedDict,
        *args: Any,
        **kwargs: Any
    ) -> OrderedDict:
        for key in data:
            additional_args = [
                arg[key] for arg in args 
                if isinstance(arg, OrderedDict) and key in arg
            ]
            additional_kwargs = {
                k: v[key] for k, v in kwargs.items() 
                if isinstance(v, OrderedDict) and key in v
            }
            data[key] = function(data[key], *additional_args, **additional_kwargs)
        return data
    
    @classmethod
    def call(
        cls,
        function: Callable,
        data: OrderedDict,
        *args: Any,
        **kwargs: Any
    ) -> OrderedDict:
        return_data = OrderedDict()
        for key in data:
            additional_args = [
                arg[key] for arg in args 
                if isinstance(arg, OrderedDict) and key in arg
            ]
            additional_kwargs = {
                k: v[key] for k, v in kwargs.items() 
                if isinstance(v, OrderedDict) and key in v
            }
            return_data[key] = function(data[key], *additional_args, **additional_kwargs)
        return return_data
    
    def to(self, device, non_blocking = False, copy = False):
        obj = super().to(device, non_blocking, copy)
        for layer_key in obj._operator_dict:
            obj._operator_dict[layer_key] = \
                obj._operator_dict[layer_key].to(device=device,non_blocking=non_blocking, copy=copy)

        return obj