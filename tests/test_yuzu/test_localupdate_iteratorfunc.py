import pytest
import torch
from torch.utils.data import Dataset
import torch.nn as nn
from yuzu import LocalUpdateTorch  # Import your classes

# Dummy Dataset for Testing
class DummyDataset(Dataset):
    def __init__(self, num_samples: int = 100):
        self.data = torch.randn(num_samples, 3, 32, 32)  # Random 3-channel 32x32 images
        self.labels = torch.randint(0, 10, (num_samples,))  # Random labels (0-9)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

# Dummy Agent
class DummyAgent:
    def __init__(self, dataset):
        self.dataset = dataset
        self.torch_model = nn.Linear(3 * 32 * 32, 10)  # Simple model
        self.optimizer = torch.optim.SGD(self.torch_model.parameters(), lr=0.01)

@pytest.mark.parametrize("batch_size, num_steps, num_epochs", [
    (32, 10, None),  # batch_size & num_steps
    (32, None, 5),   # batch_size & num_epochs
    (None, 10, 5),   # num_steps & num_epochs
])
def test_valid_initialization(batch_size, num_steps, num_epochs):
    """Ensure LocalUpdateTorch initializes correctly with exactly two parameters."""
    updater = LocalUpdateTorch(batch_size=batch_size, num_steps=num_steps, num_epochs=num_epochs)
    assert updater.batch_size == batch_size
    assert updater.num_steps == num_steps
    assert updater.num_epochs == num_epochs

@pytest.mark.parametrize("batch_size, num_steps, num_epochs", [
    (None, None, None),  # No settings provided
    (32, 10, 5),         # All three settings provided
    (32, None, None),    # Only one setting provided
])
def test_invalid_initialization(batch_size, num_steps, num_epochs):
    """Ensure LocalUpdateTorch raises an error when incorrect number of settings are provided."""
    with pytest.raises(ValueError):
        LocalUpdateTorch(batch_size=batch_size, num_steps=num_steps, num_epochs=num_epochs)

@pytest.mark.parametrize("batch_size, num_steps, num_epochs", [
    (32, 10, None),
    (32, None, 5),
    (None, 10, 5),
    (17, 13, None),
    (17, None, 3),
    (None, 13, 3),
])
def test_iterator_function(batch_size, num_steps, num_epochs):
    """Ensure correct number of steps, epochs, and batch sizes are used."""
    dataset = DummyDataset(100)
    updater = LocalUpdateTorch(batch_size=batch_size, num_steps=num_steps, num_epochs=num_epochs)
    
    
    steps = 0
    batch_sizes = set()
    
    for batch in updater.batcherizer(dataset):
        steps += 1
        images, labels = batch
        batch_sizes.add(images.shape[0])
    
    if num_epochs:
        assert updater.epochs_in_most_recent_training == num_epochs
    if num_steps:
        assert updater.steps_in_most_recent_training == steps
    if batch_size:
        # There may be a left over batch
        assert len(batch_sizes) <=2
        assert max(batch_sizes) == batch_size

    if num_steps and num_epochs:
        assert updater.steps_in_most_recent_training == num_steps*num_epochs

    if num_steps and num_epochs:
        # Ensure that all batches are approximatley the same size
        assert max(batch_sizes) - min(batch_sizes) < num_steps
        assert max(batch_sizes) == updater.batch_size_in_most_recent_training
    
def test_gd():
    size = 17
    dataset = DummyDataset(size)
    updater = LocalUpdateTorch(num_steps=1, num_epochs=5)
    
    steps = 0
    batch_sizes = set()
    
    for batch in updater.batcherizer(dataset):
        steps += 1
        images, labels = batch
        batch_sizes.add(images.shape[0])

    assert updater.steps_in_most_recent_training == 5
    assert updater.epochs_in_most_recent_training == 5
    assert updater.batch_size_in_most_recent_training == size
    assert len(batch_sizes) == 1

# def test_autograd_training():
#     """Ensure LocalUpdateTorchAutoGrad performs training correctly with dummy agent."""
#     dataset = DummyDataset(100)
#     agent = DummyAgent(dataset)
    
#     updater = LocalUpDateTorchAutoGrad(batch_size=32, num_epochs=3)
    
#     initial_params = {k: v.clone() for k, v in agent.torch_model.state_dict().items()}
#     loss = updater.train(agent)

#     assert loss > 0  # Ensure loss is non-zero
#     updated_params = {k: v.clone() for k, v in agent.torch_model.state_dict().items()}

#     # Ensure model parameters are updated
#     for k in initial_params:
#         assert not torch.equal(initial_params[k], updated_params[k])

