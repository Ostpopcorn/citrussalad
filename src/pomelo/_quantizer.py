import numpy as np
from ._compressor import Compressor
from abc import abstractmethod

class Quantizer(Compressor):
    # The fewest levels a quantizer of the class can have.
    _minimum_number_of_levels = 1

    @property
    def edges(self):
        _view = self._edges.view()
        _view.flags.writeable = False
        return _view
    
    @property
    def levels(self):
        _view = self._levels.view()
        _view.flags.writeable = False
        return _view
    
    # A setter that only allows updating values when the shape matches what it currently has
    @edges.setter
    def edges(self, new_edges: np.ndarray):
        self._set_edges(new_edges)

    def _set_edges(self, new_edges: np.ndarray):
        # If the dimension are 1D expand a new dim
        if len(new_edges.shape) == 1 and new_edges.shape == self._edges.shape:
            self._edges = new_edges
        else:
            raise ValueError("Shape of new edges must match the existing edges shape.")
    
    @levels.setter
    def levels(self, new_levels: np.ndarray):
        self._set_levels(new_levels)

    def _set_levels(self, new_levels: np.ndarray):
        # If the dimension are 1D expand a new dim
        if len(new_levels.shape) == 1 and new_levels.shape == self._levels.shape:
            self._levels = new_levels
        else:
            raise ValueError("Shape of new levels must match the existing levels shape.")

    @property
    def number_of_levels(self):
        return self.levels.shape[0]
    
    @property
    def number_of_edges(self):
        return self.edges.shape[0]

    def __init__(self, number_of_levels: int):
        number_of_levels = int(number_of_levels)
        if number_of_levels < self._minimum_number_of_levels:
            raise ValueError(f"{type(self).__name__} needs at least {self._minimum_number_of_levels} "
                             f"level(s), given: {number_of_levels}")
        Compressor.__init__(self)
        # Store the parameters and initialize levels array
        self._levels = np.ndarray((number_of_levels))
        self._edges = np.ndarray((number_of_levels - 1))

    def compress(self, data: np.ndarray):

        # Find the indices of its upper bounds
        indices = np.searchsorted(self.edges, data,side="right")
        
        # Clip indices to ensure they are within valid range
        # indices = np.clip(indices, 1, self.number_of_levels - 1)
        
        # Assign each data point to the nearest level based on the edges
        quantized_data = self.levels[indices]

        return quantized_data
    
    def compute_entropy(self, quantized_data: np.ndarray):
        # Find the quantuzation levels of the data
        indices = np.searchsorted(self.levels, quantized_data,side="right")
        # If the largest values is positive, we get one index that is len(levels),
        # which will be a problem furhter down. If this element(s) has one index lower,
        # it will work anyways. So we can just subtract one from all indices that are
        # equal to len(levels)
        indices -=1
        # Check so that entry is far off from a quantization level, else raise error
        if not np.allclose(0,np.abs(quantized_data - self.levels[indices])):
            raise ValueError("Quantized data is \"far\" from a quantization level.")
        # Compute the probability of each quantization level
        probabilities = np.bincount(indices, minlength=self.number_of_levels) / len(quantized_data)
        # Compute the entropy
        probabilities = probabilities[probabilities > 0]
        entropy = -np.sum(probabilities * np.log2(probabilities))
        return entropy
    
    @abstractmethod
    def export_config(self):
        d = super().export_config()
        d["number of levels"] = self.number_of_levels
        return d

class FixedStepQuantizer(Compressor):

    @property
    def interval_size(self):
        return self._interval_size
    
    @interval_size.setter
    def interval_size(self, new_interval_size):
        # Convert to a np array
        new_interval_size = np.array(new_interval_size,dtype = np.float64)
        if np.prod(new_interval_size.shape) > 1:
            raise ValueError("Accepts only scalar interval lengths")
        # Removes any unwanted dimensions.

        if new_interval_size <= 0:
            raise ValueError("Interval length must be larger than 0")
        self._interval_size = new_interval_size
    
    @interval_size.deleter
    def interval_size(self):
        del self._interval_size

    def __init__(self, interval_size):
        Compressor.__init__(self)
        self.interval_size = interval_size

    def compress(self, data: np.ndarray):
        # Copy the array
        quantized_data = data.copy()
        # This compression first scales the data such that qunatization 
        quantized_data /= self.interval_size
        # Round to the nearest integer
        quantized_data = np.round(quantized_data)
        # Revert the scaling
        quantized_data *= self.interval_size
        
        return quantized_data
    
    def compute_entropy(self, quantized_data: np.ndarray):

        # Check so that entry is far off from a quantization level, else raise error
        # For some reason some allclose is more sensitive than fmod, so I'm dividing this
        # into three parts
        t = np.fmod(quantized_data,self.interval_size)
        if not np.all(np.isclose(-self.interval_size,t) | np.isclose(0,t) | np.isclose(self.interval_size,t)):
            raise ValueError("Quantized data is \"far\" from a quantization level.")
        edges = np.arange(np.min(quantized_data)+self.interval_size/2,
                          np.max(quantized_data),
                          self.interval_size)
        edges = np.concatenate([np.min(quantized_data)-self.interval_size[np.newaxis]/2,
                                edges,
                                np.max(quantized_data)+self.interval_size[np.newaxis]/2,])
        bins = np.arange(np.min(quantized_data),
                         np.max(quantized_data),
                         self.interval_size)
        bins = np.concatenate([bins,np.array([np.max(quantized_data),])])
        # Compute the probability of each quantization level
        probabilities,_ = np.histogram(quantized_data,bins=edges) 
        probabilities = probabilities.astype(np.float64)
        probabilities /= np.sum(probabilities).astype(np.float64)
        # Compute the entropy
        probabilities = probabilities[probabilities > 0]
        entropy = -np.sum(probabilities * np.log2(probabilities))
        return entropy

    def tune_stepsize_to_set_entropy(self, data: np.ndarray,
                                     target_entropy: float,
                                     *, mc:int=10 ,rtol:float=0.05 ,atol:float=0):
        def get_entropy():
            if isinstance(self,StochasticFixedStepQuantizer):
                ent = self.compute_entropy(self.compress(data))
                for i in range(mc-1):
                    ent += self.compute_entropy(self.compress(data))
                return ent/mc
            else:
                return self.compute_entropy(self.compress(data))
        
        max_teo = np.log2(np.prod(data.shape))
        if max_teo <= target_entropy:
            raise ValueError(f"Target entropy (={target_entropy}) is greater than upper bound on entropy (={max_teo})")
        # When ub is 2.1*max value all will be quantized to a single bucket, i.e. entropy is 0. using 2.01 for good measure
        max_value = np.max(np.abs(data))
        ub = 2.01 * max_value
        lb = 0

        self.interval_size = (ub+lb)/2
        previous_entropy = None
        current_entropy = get_entropy()
        # To give some more headroom we need the entropy to be almost unchanged for m iterations to call an error
        m = 10
        i = 0
        while True:
            do_bound_change = True
            # Terminat
            if np.abs(current_entropy - target_entropy) < (rtol*target_entropy + atol):
                return current_entropy
            
            if previous_entropy is not None and np.abs(current_entropy-previous_entropy) < max_value*(10**-5):
                if i < m:
                    i +=1 
                else:
                    if current_entropy >= target_entropy: 
                        ub *=10
                    else:
                        lb /=10
                    i = 0
                    do_bound_change=False
                    # raise Exception("The algorithm don't converge...")
            else:
                i = 0
            if do_bound_change:
                if current_entropy > target_entropy:
                    # If the current entropy is too low, decrease the interval size
                    lb = lb + (ub-lb)/2
                else:
                    # And if too highincrease the interval size
                    ub = ub - (ub-lb)/2
                
            self.interval_size = (ub+lb)/2
            previous_entropy = current_entropy
            current_entropy = get_entropy()
            
    def export_config(self):
        d = super().export_config()
        d["method"] = "fixed-step quantizer"
        return d


class UniformQuantizer(Quantizer):

    @Quantizer.edges.setter
    def edges(self,_):
        raise AttributeError("Cannot directly modify 'edges' attribute in UniformQuantizers")

    @Quantizer.levels.setter
    def levels(self,_):
        raise AttributeError("Cannot directly modify 'levels' attribute in UniformQuantizers")

    def __init__(self, number_of_levels: int, level_min: float, level_max: float):
        Quantizer.__init__(self,number_of_levels)
        self._set_uniform_from_max_min_levels(level_min,level_max)
    
    def _set_uniform_from_max_min_levels(self,level_min,level_max):
        if self.number_of_levels == 1:
            # A single level, and no edges, in the middle of the range.
            self._set_levels(np.array([(level_min + level_max) / 2]))
            return
        dynamic_range = level_max - level_min
        stepsize = dynamic_range/(self.number_of_levels-1)
        
        self._set_edges(np.linspace(level_min + stepsize/2, 
                                    level_max - stepsize/2, 
                                    num=self.number_of_edges))
        self._set_levels(np.linspace(level_min, 
                                     level_max, 
                                     num=self.number_of_levels))
        
    def _set_uniform_from_max_min_data(self,data_min,data_max):
        dynamic_range = data_max - data_min

        stepsize = dynamic_range/self.number_of_levels
        self._set_edges(np.linspace(data_min+stepsize,
                                    data_max-stepsize,
                                    self.number_of_edges)
                                    )
        
        self._set_levels(np.linspace(data_min+stepsize/2,
                                     data_max-stepsize/2,
                                     self.number_of_levels))

    
    def export_config(self):
        d = super().export_config()
        d["method"] = "uniform quantizer"
        return d
    

class UniformDataDependentQuantizer(UniformQuantizer):


    def __init__(self, number_of_levels: int,*,force_symmetric=False):
        Quantizer.__init__(self,number_of_levels)

        self.force_symmetric = force_symmetric
        # Check odd number of levels
    
    def compress(self, data: np.ndarray):
        data_max = np.max(data)
        data_min = np.min(data)
        
        if self.force_symmetric:
            data_max = np.max([np.abs(data_max), np.abs(data_min)])
            data_min = -data_max

        self._set_uniform_from_max_min_data(data_min, data_max)

        return Quantizer.compress(self,data)

    def export_config(self):
        d = super().export_config()
        d["method"] = "uniform data-dependent quantizer"
        d["forced symmetry"] = True
        return d

class StochasticQuantizer(Quantizer):
    # A value is rounded at random to one of the two levels around it.
    _minimum_number_of_levels = 2

    @Quantizer.levels.setter
    def levels(self,_):
        raise AttributeError("Cannot directly modify 'levels' attribute in StochasticQuantizer")
    
    @Quantizer.edges.getter
    def edges(self):
        raise AttributeError("Edges can't be expressed in a StochasticQuantizer")
    
    @Quantizer.edges.setter
    def edges(self,_):
        raise AttributeError("Edges can't be expressed in a StochasticQuantizer")
    
    
    
    def __init__(self,number_of_levels,*,force_symmetric=False):
        Quantizer.__init__(self,number_of_levels)
        self.force_symmetric = force_symmetric
    
    def compress(self,data: np.ndarray):
        if self.force_symmetric:
            # Get the largest element absolute value
            l = np.max([np.abs(np.max(data)),np.abs(np.min(data))])
            # Create the quantization levels
            self._set_levels(np.linspace(-l,l,
                                         num=self.number_of_levels))
        else:
            self._set_levels(np.linspace(np.min(data), 
                                         np.max(data),
                                         num=self.number_of_levels))


        # Find the indices of its upper bounds
        indices = np.searchsorted(self.levels, data,side="right")
        
        # If the largest values is positive, we get one index that is len(levels),
        # which will be a problem furhter down. If this element(s) has one index lower,
        # it will work anyways. So we can just subtract one from all indices that are
        # equal to len(levels)
        indices[indices==len(self.levels)] -=1

        # Offset because np.serachsorted returns the index of the first element that is larger than the value
        indices -= 1 

        # Get the length of each interval
        interval_length = self.levels[indices+1] - self.levels[indices]

        # Compute the realtive position in the interval
        relative_position = (data - self.levels[indices]) / interval_length

        # Randomly decide if we should round up or down
        # Create the mask
        mask = np.random.rand(*(relative_position.shape)) < relative_position

        indices[mask] += 1

        quantized_data = self.levels[indices]

        return quantized_data

    @Quantizer.levels.getter
    def edges(self):
        raise AttributeError("Stochastic quantizer does not have edges")
    
    def _set_edges(self, new_edges: np.ndarray):
        raise AttributeError("Stochastic quantizer does not have edges")
    
    @Quantizer.edges.setter
    def edges(self,_):
        raise AttributeError("Stochastic quantizer does not have edges")
    
    def export_config(self):
        d = super().export_config()
        d["method"] = "stochastic data-dependent quantizer"
        d["forced symmetry"] = True
        return d


class StochasticFixedStepQuantizer(FixedStepQuantizer):
    def __init__(self, interval_size):
        super().__init__(interval_size)
    
    def compress(self, data: np.ndarray):
        # Copy the array
        quantized_data = data.copy()
        # This compression first scales the data such that qunatization 
        quantized_data /= self.interval_size

        remainder = np.mod(quantized_data,1)
        quantized_data = np.floor(quantized_data)
        # Probabalistically round to the closest integer
        selection_matrix = np.random.rand(*quantized_data.shape)<remainder
        quantized_data[selection_matrix] += 1
        
        # Revert the scaling
        quantized_data *= self.interval_size
        
        return quantized_data
    
    def export_config(self):
        d = super().export_config()
        d["method"] = "stochastic fixed-step quantizer"
        return d