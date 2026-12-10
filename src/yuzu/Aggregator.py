# This is the aggregators, meant to be used on the server
# side of the distributed learning.

from abc import ABC, abstractmethod
from copy import deepcopy

import numpy as np


class Aggregator(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def aggregate(self, ps, receive_matrix: np.ndarray):
        return ps


class WeightedGradientAggregation(Aggregator):
    def aggregate(self, ps, receive_matrix):
        # The format follows the convention that the first dimension
        # is selecting user.

        model_update = np.nanmean(receive_matrix, axis=0, keepdims=True)

        ps.parameters += model_update
        return ps


class WeightedAggregation(Aggregator):

    def aggregate(self, ps, receive_matrix):
        # The format follows the convention that the first dimension
        # is selecting user.

        ps.parameters = np.nanmean(receive_matrix, axis=0, keepdims=True)
        return ps

class DictAggregator():
    def __init__(self):
        pass

    def aggregate(self, receive, weights=None):
        """The mean of the received updates, or their weighted mean if weights is given.

        weights is keyed like receive (agent id for a dict, position for a list) and is
        normalised to sum to one, e.g. the agents' dataset sizes for FedAvg. Integer
        entries (the batch norm counters) always get the plain integer mean.
        """
        num_rec = len(receive)
        ids = list(receive.keys()) if isinstance(receive, dict) else list(range(num_rec))
        if weights is not None:
            total = sum(weights[id] for id in ids)
            weights = {id: weights[id] / total for id in ids}

        reference = receive[ids[0]]
        output = deepcopy(reference)
        for key in reference:
            if weights is None or not output[key].is_floating_point():
                # assuming all entries are non-nan.
                for id in ids[1:]:
                    output[key] += receive[id][key]

                if key.endswith("num_batches_tracked"):
                    # Hotfix to get the counters for batch norm to work.
                    output[key] //= num_rec
                else:
                    output[key] /= num_rec
            else:
                output[key] *= weights[ids[0]]
                for id in ids[1:]:
                    output[key] += weights[id] * receive[id][key]

        return output
    
    def add_model_update(self, parameters, model_update):
        # Ensure both dictionaries have the same keys
        if parameters.keys() != model_update.keys():
            raise ValueError("The parameter and model_update dictionaries must have the same keys")
        
        # Update parameters by adding corresponding values from model_update
        for key in parameters:
            parameters[key] += model_update[key]
        return parameters