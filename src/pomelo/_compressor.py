from __future__ import annotations
from abc import ABCMeta, abstractmethod
from typing import Any, Dict, Union
from ._devicemixin import DeviceMixin
import torch


class Compressor(DeviceMixin, metaclass=ABCMeta):
    @abstractmethod
    def compress(self, data: torch.Tensor) -> torch.Tensor:
        pass
    
    @abstractmethod
    def export_config(self) -> Dict[str, Any]:
        """This is a method which is used by
        all objects to export a config dict."""
        return {}

class Decompressor(DeviceMixin, metaclass=ABCMeta):
    @abstractmethod
    def decompress(self, data: torch.Tensor) -> torch.Tensor:
        pass
    
    @abstractmethod
    def export_config(self) -> Dict[str, Any]:
        """This is a method which is used by
        all objects to export a config dict."""
        return {}

class CompressDecompressor(Compressor, Decompressor):
    def compress_decompress(self, data: torch.Tensor) -> torch.Tensor:
        compressed = self.compress(data)
        return self.decompress(compressed)

class NoCompression(CompressDecompressor):
    def compress(self, data: torch.Tensor) -> torch.Tensor:
        return data.clone().detach()
   
    def decompress(self, compressed: torch.Tensor) -> torch.Tensor:
        return compressed.clone().detach()
    
    def export_config(self) -> Dict[str, Any]:
        d = super().export_config()
        d["method"] = "none"
        return d