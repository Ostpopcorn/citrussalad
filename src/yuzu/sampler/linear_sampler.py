from .base_sampler import Sampler
import torch

class LinearSampler(Sampler):

    def __init__(self, number_of_agents, parameter_shape, number_of_datapoints, dtype = None) -> None:
        super().__init__(number_of_agents)
        """The model will have m*n."""
        self._parameter_shape = parameter_shape
        _dim = torch.prod(torch.tensor(self._parameter_shape,dtype=torch.int64)).item()  # Total number of parameters

        if dtype is None:
            dtype = torch.get_default_dtype()
        
        self._x_opt = torch.randn(size=(_dim,),dtype=dtype)

        self._train_datasets = []
        for i in range(number_of_agents):
            data = torch.randn(size=(number_of_datapoints,_dim),dtype=dtype)
            data[:,-1] = 1
            labels = data@self._x_opt
            self._train_datasets.append(self.LinearDataset(data,labels))
        
        # Create the test set to
        data = torch.randn(size=(number_of_datapoints,_dim),dtype=dtype)
        data[:,-1] = 1
        labels = data@self._x_opt
        self._test_dataset = self.LinearDataset(data,labels)

    def get_train_datasets(self):
        return self._train_datasets

    def get_test_dataset(self):
        return self._test_dataset


    def export_config(self) -> dict:
        d = super().export_config()
        d["dataset"] = "linear"
        return d
    
    @property
    def feature_space(self):
        return self._parameter_shape