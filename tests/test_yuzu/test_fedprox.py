import copy
import torch
from yuzu import create_agent
from yuzu import FedProx
from torch import nn
from torch.utils.data import TensorDataset


def test_fedprox_analytical_vs_autograd():
    """Test that analytical and autograd methods compute the same gradients across multiple iterations."""

    # Set seed for reproducibility
    torch.manual_seed(42)

    # Create a simple synthetic dataset with N samples
    N = 100
    input_dim = 10
    output_dim = 2

    X = torch.randn(N, input_dim)
    y = torch.randint(0, output_dim, (N,))
    dataset = TensorDataset(X, y)

    # Create a simple model
    class SimpleModel(nn.Module):
        def __init__(self, input_dim, output_dim):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, 20)
            self.fc2 = nn.Linear(20, output_dim)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            return self.fc2(x)

    # Create agent using factory pattern
    agent = create_agent(
        id=0,
        torch_model_factory=lambda: SimpleModel(input_dim, output_dim),
        optimizer_factory=lambda params: torch.optim.SGD(params, lr=0.01),
        dataset=dataset
    )

    # Create FedProx instance with batch_size=N (single batch per iteration)
    mu = 0.01
    fedprox = FedProx(
        mu=mu,
        batch_size=N,
        num_steps=1,
        loss_func=nn.CrossEntropyLoss
    )

    num_iterations = 5
    print(f"\nRunning {num_iterations} training iterations, comparing analytical vs autograd in each:\n")

    for iteration in range(num_iterations):
        # Save current state before this iteration
        current_state = copy.deepcopy(agent.torch_model.state_dict())
        current_optimizer_state = copy.deepcopy(agent.optimizer.state_dict())

        # Test with analytical gradients
        fedprox.use_analytical_grad = True
        loss_analytical = fedprox.train(agent)
        params_analytical = {name: param.clone() for name, param in agent.torch_model.named_parameters()}

        # Restore state and test with autograd
        agent.torch_model.load_state_dict(current_state)
        agent.optimizer.load_state_dict(current_optimizer_state)

        fedprox.use_analytical_grad = False
        loss_autograd = fedprox.train(agent)
        params_autograd = {name: param.clone() for name, param in agent.torch_model.named_parameters()}

        # Compare results for this iteration
        loss_diff = abs(loss_analytical - loss_autograd)
        max_param_diff = max(
            torch.max(torch.abs(params_analytical[name] - params_autograd[name])).item()
            for name in params_analytical.keys()
        )

        print(f"Iteration {iteration + 1}:")
        print(f"  Loss (analytical): {loss_analytical:.10f}")
        print(f"  Loss (autograd):   {loss_autograd:.10f}")
        print(f"  Loss difference:   {loss_diff:.2e}")
        print(f"  Max param diff:    {max_param_diff:.2e}")

        # Assert that methods match in this iteration
        assert loss_diff < 1e-6, f"Iteration {iteration}: Losses differ by {loss_diff}"
        assert max_param_diff < 1e-6, f"Iteration {iteration}: Parameters differ by {max_param_diff}"

        # Continue training with analytical gradients for next iteration
        agent.torch_model.load_state_dict({name: params_analytical[name] for name in params_analytical.keys()})

    print(f"\nTest passed: Analytical and autograd methods produce identical results across all {num_iterations} iterations!")


if __name__ == "__main__":
    test_fedprox_analytical_vs_autograd()
