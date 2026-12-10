from abc import abstractmethod
import warnings
import torch
from torch.optim import LBFGS
from ._devicemixin import DeviceMixin

class Predictor(DeviceMixin, object):
    """The base class for all predictors."""
 
    @abstractmethod
    def update_state(self, imprefect_gradient: torch.Tensor) -> None:
        """Updates the state using the imprerfect gradient (i.e. has been subject
        to compression)."""
        pass

    @abstractmethod
    def compute_side_information(self, gradient: torch.Tensor) -> torch.Tensor:
        """This function computes what the side information shoud be based 
        on the given data."""
        pass

    @abstractmethod
    def compute_predictor(self, side_information: torch.Tensor) -> torch.Tensor:
        """Returns the prediction based on the given data."""
        pass
        
    """This is a method which is used by
    all objects to export a config dict."""
    @abstractmethod
    def export_config(self) -> dict:
        return {} 
        
class NoPredictor(Predictor):
    def __init__(self) -> None:
        super().__init__()

    def update_state(self, imprefect_gradient: torch.Tensor) -> None:
        pass

    def compute_side_information(self, gradient: torch.Tensor) -> torch.Tensor:
        return None

    def compute_predictor(self, side_information: torch.Tensor) -> torch.Tensor:
        return None
    
    def export_config(self):
        d = super().export_config()
        d["method"] = "none"
        return d
    

class LinearPredictor(Predictor):
    
    def __init__(self, memory_length) -> None:
        Predictor.__init__(self)
        self._memory = None
        self._memory_length = memory_length

    @property
    def memory_length(self) -> int: 
        return self._memory_length
    
    @property
    def current_memory_length(self) -> int:
        if self._memory is None:
            return 0
        # Check which memory slots (last dim) have been filled
        # Sum over all dims except last, then count non-NaN columns
        flat = self._memory.reshape(-1, self._memory.shape[-1])
        non_nan_cols = ~torch.all(torch.isnan(flat), dim=0)
        return int(non_nan_cols.sum().item())

    @property
    def current_memory(self):
        c_len = self.current_memory_length
        if c_len > 0:
            return self.memory[...,:c_len]    
        else:
            return None
    
    @property
    def memory(self) -> torch.Tensor:
        if self._memory is None:
            return None
        return self._memory

    def reset_memory(self) -> None:
        """Resets the internal state to None."""
        self._memory = None

    def _create_empty_state(self, gradient) -> None:
        # The last dimension is the dimension of the state.
        state_shape = (*gradient.shape, self.memory_length)
        self._memory = torch.full(state_shape, torch.nan, dtype=gradient.dtype, device=self.device)
        return 
    
    def update_state(self, gradient: torch.Tensor) -> None:
        if self.memory is None:
            # If the state is None, create a new state with the same shape as the data.
            self._create_empty_state(gradient)
        else:
            # Shift the state to the right using roll
            self._memory = torch.roll(self._memory, shifts=1, dims=-1)

        # Put the new data in the first place.
        self._memory[..., 0] = gradient.to(self.device)
    
    def compute_predictor(self, side_information: torch.Tensor) -> torch.Tensor:
        """Returns the prediction based on the given data."""
        curr_mem_len = self.current_memory_length
        if curr_mem_len == 0:
            return None
        # Ensure that the side information is a 1D array.
        if side_information.dim() != 1:
            raise ValueError("The side information should be a 1D array.")
        # Warn if there are non-zero coefficients for unfilled memory slots
        if side_information.shape[0] > curr_mem_len and torch.any(side_information[curr_mem_len:] != 0):
            warnings.warn(f"{type(self).__name__} was given non-zero coefficients for unfilled memory slots; they are ignored.",
                          stacklevel=2)
        # Only use the active portion of side_information and state
        side_info = side_information[:curr_mem_len]
        state = self.memory[..., :curr_mem_len]
        # Expand the side information to the same shape as the state.
        expand_dims = tuple(range(state.dim() - 1))
        for dim in expand_dims:
            side_info = side_info.unsqueeze(dim)
        # Let broadcasting do the work.
        prediction = torch.sum(state.to(side_info.device) * side_info, dim=-1)
        return prediction

    def _find_ls_coefficients(self, gradient: torch.Tensor, *, use_closed_form=True) -> torch.Tensor:
        # We use SE minimization to compute the coefficients.
        # If the state is None, return the zero vector as the coefficients.
        coeff = torch.zeros(self.memory_length, dtype=gradient.dtype, device=gradient.device)
        curr_mem_len = self.current_memory_length
        if curr_mem_len == 0:
            pass
        elif use_closed_form:
            # Solve min_x ||Ax - b||^2 via normal equations: A^T A x = A^T b
            # Here A is (m x n) where m is large (flattened gradient dim) and n (=memory_length) is small.
            # For tall skinny matrices, forming the normal
            # equations directly is O(mn + n^3) ≈ O(mn), faster than QR-based lstsq which is O(mn^2).
            A = self.memory[..., :curr_mem_len].reshape(-1, curr_mem_len).to(gradient.device)
            b = gradient.reshape(-1)

            AtA = A.T @ A  # (n x n) - small
            Atb = A.T @ b           # (n,)   - small
            # Regularization for numerical stability if AtA is near-singular (disabled by default)
            # AtA = AtA + 1e-6 * torch.eye(AtA.shape[0], device=AtA.device, dtype=AtA.dtype)
            coeff[:curr_mem_len] = torch.linalg.solve(AtA, Atb)
        else:
            # For non-closed form, we use torch's optimization
            # Only optimize over active memory slots
            x = coeff[:curr_mem_len].clone().requires_grad_(True)

            def closure():
                optimizer.zero_grad()
                # Pad x to full memory_length for compute_predictor
                x_full = torch.zeros(self.memory_length, dtype=x.dtype, device=x.device)
                x_full[:curr_mem_len] = x
                pred = self.compute_predictor(x_full)
                loss = torch.norm(pred - gradient)
                loss.backward()
                return loss

            optimizer = LBFGS([x], max_iter=100, line_search_fn='strong_wolfe')
            optimizer.step(closure)

            coeff[:curr_mem_len] = x.detach()
            
        return coeff
    
    @abstractmethod
    def export_config(self):
        d = super().export_config()
        d["memory length"] = self.memory_length
        return d

class GradientDifference(LinearPredictor):
    def __init__(self) -> None:
        super().__init__(1)

    def compute_side_information(self, gradient: torch.Tensor) -> torch.Tensor:
        return torch.tensor([1.0], device=gradient.device)
    
    def export_config(self):
        d = super().export_config()
        # remove memory length entry because it is not relevant for this object
        del d["memory length"]
        d["method"] = "gradient difference"
        return d

class MeanPredictor(LinearPredictor):
    def __init__(self, memory_length) -> None:
        LinearPredictor.__init__(self, memory_length)
        self._num_in_mem = 0
        # If coefficients are not given, use 1/memory_length.

    def update_state(self, gradient: torch.Tensor) -> None:
        super().update_state(gradient)
        self._num_in_mem = min(self._num_in_mem + 1, self.memory_length)

    def compute_side_information(self, gradient: torch.Tensor) -> torch.Tensor:
        device = gradient.device if hasattr(gradient, 'device') else 'cpu'
        return torch.ones(self.memory_length, device=device) / max(self._num_in_mem, 1.0)

    def export_config(self):
        d = super().export_config()
        d["method"] = "mean value"
        return d

class LSLinearPredictor(LinearPredictor):
    def __init__(self, memory_length, *, use_closed_form=True) -> None:
        LinearPredictor.__init__(self, memory_length)
        self.use_closed_form = use_closed_form
        
    def compute_side_information(self, gradient: torch.Tensor) -> torch.Tensor:
        return self._find_ls_coefficients(gradient, use_closed_form=self.use_closed_form)

    def export_config(self):
        d = super().export_config()
        d["method"] = "linear least-squares"
        d["closed form"] = self.use_closed_form
        return d
    

class LSMomentumPredictor(LSLinearPredictor):

    def __init__(self, coefficients, *, use_closed_form=True) -> None:
        # Make sure coefficients is a torch tensor with only one dimension
        if not isinstance(coefficients, torch.Tensor):
            coefficients = torch.tensor(coefficients)
        
        if coefficients.dim() != 1:
            raise ValueError("The coefficients should be a 1D torch tensor.")
        
        # Make sure each element in coefficients is a float and between 0 and 1
        if not torch.all((coefficients >= 0) & (coefficients < 1)):
            raise ValueError("The coefficients should be between 0 and 1.")
        
        LSLinearPredictor.__init__(self, len(coefficients), use_closed_form=use_closed_form)
        self.coefficients = coefficients

    def update_state(self, imprefect_gradient: torch.Tensor) -> None:
        if self.memory is None: 
            self._create_empty_state(imprefect_gradient)
        
        # Create new dimensions in the coefficient vector to allow for broadcasting when
        # multiplying with the state.
        coeff = self.coefficients
        for _ in range(imprefect_gradient.dim()):
            coeff = coeff.unsqueeze(0)
        
        # Update the state with the new gradient by broadcasting.
        self._state = coeff * self._state + imprefect_gradient.unsqueeze(-1)
    
    def export_config(self):
        d = super().export_config()
        d["method"] = "momentum least-squares"
        return d

class ExponentialDecayPredictor(LinearPredictor):
    """To implement from the other paper."""

    def __init__(self, decay_factor) -> None:
        super().__init__(1)  # Memory length is implicitly 1 for this predictor
        self.decay_factor = decay_factor

    def update_state(self, imprefect_gradient: torch.Tensor) -> None:
        if self._state is None: 
            self._state = imprefect_gradient.unsqueeze(-1).clone()
        else:
            self._state = self._state * self.decay_factor + imprefect_gradient.unsqueeze(-1) * (1 - self.decay_factor)

    def compute_side_information(self, gradient: torch.Tensor) -> torch.Tensor:
        return torch.tensor([1.0], device=gradient.device)

    def export_config(self):
        d = super().export_config()
        d["method"] = "exponential decay"
        d["decay factor"] = self.decay_factor
        return d
    
if __name__ == "__main__":
    # Basic test cases
    a = torch.arange(10, dtype=torch.float32)
    p = LSLinearPredictor(2)
    pc = LSLinearPredictor(2, use_closed_form=True)
    b = a.clone()
    b[5:] = 1

    p.update_state(b)
    pc.update_state(b)

    side_information = p.compute_side_information(a)
    prediction = p.compute_predictor(side_information)

    side_information = pc.compute_side_information(a)
    prediction2 = pc.compute_predictor(side_information)
    print(prediction)
    assert torch.allclose(prediction, prediction2)

    # Test with LSMomentumPredictor
    p_momentum = LSMomentumPredictor(torch.tensor([0.8, 0.6, 0.4, 0.2]))
    
    # Test with LinearPredictor on multi-dimensional data
    p = LSLinearPredictor(2)
    print(p.memory)
    p.update_state(torch.tensor([[1.0, 0.0, 0.0]]))
    print(p.memory)
    p.update_state(torch.tensor([[0.0, 1.0, 0.0]]))
    print(p.memory)
    p.update_state(torch.tensor([[0.0, 0.0, 1.0]]))
    print(p.memory)
    cc = p.compute_side_information(torch.tensor([[1.0, 1.0, 1.0]]))
    print(cc)
    print(p.compute_predictor(cc))