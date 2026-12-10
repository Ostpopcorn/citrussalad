import torch
from torch import nn
from torch.utils.data import TensorDataset

import yuzu


def evaluated_batch_sizes(updater) -> list[int]:
    torch.manual_seed(0)
    dataset = TensorDataset(torch.randn(10, 5), torch.randint(0, 3, (10,)))
    model = nn.Linear(5, 3)
    sizes = []
    model.register_forward_hook(lambda module, inputs, output: sizes.append(inputs[0].shape[0]))
    updater.evaluate(dataset, "loss", torch_model=model)
    return sizes


def test_eval_batch_size_sets_the_test_batches():
    updater = yuzu.FedAvg(num_epochs=1, num_steps=4)
    updater.eval_batch_size = 4
    assert evaluated_batch_sizes(updater) == [4, 4, 2]


def test_default_is_the_global_test_batch_size():
    # The global default (1024) is larger than the dataset: one batch.
    assert evaluated_batch_sizes(yuzu.FedAvg(num_epochs=1, num_steps=4)) == [10]


def test_explicit_batch_size_wins_and_nothing_is_exported():
    updater = yuzu.FedAvg(num_epochs=1, num_steps=4)
    updater.eval_batch_size = 4
    dataset = TensorDataset(torch.randn(10, 5), torch.randint(0, 3, (10,)))
    model = nn.Linear(5, 3)
    sizes = []
    model.register_forward_hook(lambda module, inputs, output: sizes.append(inputs[0].shape[0]))
    updater.evaluate(dataset, "loss", torch_model=model, batch_size=5)
    assert sizes == [5, 5]
    assert updater.export_config() == yuzu.FedAvg(num_epochs=1, num_steps=4).export_config()
