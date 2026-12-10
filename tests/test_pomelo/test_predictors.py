import pytest
import torch
from pomelo import LSLinearPredictor


class TestLSLinearPredictor:
    """Tests for LSLinearPredictor closed form vs LBFGS."""

    def test_closed_vs_lbfgs_1d(self):
        """Closed form and LBFGS should return same coefficients for 1D data."""
        p_closed = LSLinearPredictor(3, use_closed_form=True)
        p_lbfgs = LSLinearPredictor(3, use_closed_form=False)

        data1 = torch.randn(100)
        data2 = torch.randn(100)
        target = torch.randn(100)

        p_closed.update_state(data1)
        p_closed.update_state(data2)
        p_lbfgs.update_state(data1)
        p_lbfgs.update_state(data2)

        coeff_closed = p_closed.compute_side_information(target)
        coeff_lbfgs = p_lbfgs.compute_side_information(target)

        assert torch.allclose(coeff_closed, coeff_lbfgs, atol=1e-4)

    def test_partially_filled_memory(self):
        """Should work correctly when memory is not fully filled."""
        p_closed = LSLinearPredictor(3, use_closed_form=True)
        p_lbfgs = LSLinearPredictor(3, use_closed_form=False)

        data1 = torch.randn(100)
        target = torch.randn(100)

        p_closed.update_state(data1)
        p_lbfgs.update_state(data1)

        assert p_closed.current_memory_length == 1

        coeff_closed = p_closed.compute_side_information(target)
        coeff_lbfgs = p_lbfgs.compute_side_information(target)

        assert torch.allclose(coeff_closed, coeff_lbfgs, atol=1e-4)
        assert coeff_closed[1] == 0 and coeff_closed[2] == 0

    def test_full_memory(self):
        """Should work correctly when memory is fully filled."""
        p_closed = LSLinearPredictor(3, use_closed_form=True)
        p_lbfgs = LSLinearPredictor(3, use_closed_form=False)

        target = torch.randn(100)

        for _ in range(3):
            data = torch.randn(100)
            p_closed.update_state(data)
            p_lbfgs.update_state(data)

        assert p_closed.current_memory_length == 3

        coeff_closed = p_closed.compute_side_information(target)
        coeff_lbfgs = p_lbfgs.compute_side_information(target)

        assert torch.allclose(coeff_closed, coeff_lbfgs, atol=1e-4)

    def test_prediction_in_span(self):
        """When target is in span of memory, should reconstruct exactly."""
        p = LSLinearPredictor(2, use_closed_form=True)

        v1 = torch.randn(50)
        v2 = torch.randn(50)
        target = 0.7 * v1 + 0.3 * v2  # target is in span of memory

        p.update_state(v1)
        p.update_state(v2)

        coeff = p.compute_side_information(target)
        pred = p.compute_predictor(coeff)

        error = torch.norm(pred - target) / torch.norm(target)
        assert error < 1e-5

    def test_empty_memory(self):
        """Should return zero coefficients when memory is empty."""
        p = LSLinearPredictor(3, use_closed_form=True)
        target = torch.randn(100)

        assert p.current_memory_length == 0

        coeff = p.compute_side_information(target)
        assert torch.all(coeff == 0)

    def test_state_loading(self):
        """Should correctly load state into memory with proper ordering."""
        p = LSLinearPredictor(3, use_closed_form=True)

        data1 = torch.tensor([1.0, 2.0, 3.0])
        data2 = torch.tensor([4.0, 5.0, 6.0])
        data3 = torch.tensor([7.0, 8.0, 9.0])

        # First update
        p.update_state(data1)
        assert p.current_memory_length == 1
        assert torch.allclose(p.memory[..., 0], data1)
        assert torch.all(torch.isnan(p.memory[..., 1]))
        assert torch.all(torch.isnan(p.memory[..., 2]))

        # Second update - data1 shifts right, data2 goes in front
        p.update_state(data2)
        assert p.current_memory_length == 2
        assert torch.allclose(p.memory[..., 0], data2)
        assert torch.allclose(p.memory[..., 1], data1)
        assert torch.all(torch.isnan(p.memory[..., 2]))

        # Third update - full memory
        p.update_state(data3)
        assert p.current_memory_length == 3
        assert torch.allclose(p.memory[..., 0], data3)
        assert torch.allclose(p.memory[..., 1], data2)
        assert torch.allclose(p.memory[..., 2], data1)

    def test_state_overflow(self):
        """Oldest state should be dropped when memory is full."""
        p = LSLinearPredictor(2, use_closed_form=True)

        data1 = torch.tensor([1.0, 2.0])
        data2 = torch.tensor([3.0, 4.0])
        data3 = torch.tensor([5.0, 6.0])

        p.update_state(data1)
        p.update_state(data2)
        p.update_state(data3)

        # data1 should be gone, only data3 and data2 remain
        assert p.current_memory_length == 2
        assert torch.allclose(p.memory[..., 0], data3)
        assert torch.allclose(p.memory[..., 1], data2)


def test_coefficients_for_unfilled_memory_warn_at_the_caller():
    predictor = LSLinearPredictor(3)
    predictor.update_state(torch.randn(5))
    with pytest.warns(UserWarning, match="LSLinearPredictor was given non-zero coefficients") as record:
        predictor.compute_predictor(torch.tensor([1.0, 1.0, 0.0]))
    assert record[0].filename == __file__
