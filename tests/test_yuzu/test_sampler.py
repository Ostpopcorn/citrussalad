import random

import numpy as np
import pytest
import torch

from yuzu.sampler.base_sampler import _label_sorted_data_division, _shard_based_data_division


@pytest.fixture(autouse=True)
def random_seed():
    """Set random seed for reproducibility"""
    np.random.seed(42)


def test_balanced_classes_original():
    """Test original method with 2 balanced classes"""
    num_agents = 4
    num_classes_per_agent = 1

    # 10 samples of class 0, 10 samples of class 1
    labels = np.array([0]*10 + [1]*10)
    num_samples = len(labels)
    np.random.shuffle(labels)

    dict_users = _shard_based_data_division(
        num_samples, num_agents, num_classes_per_agent, labels,
        allow_unequal_size=True, use_true_class_boundaries=False
    )

    # Verify all samples distributed
    total_samples = sum(len(v) for v in dict_users.values())
    assert total_samples == num_samples, f"Expected {num_samples}, got {total_samples}"

    # Verify no duplicate indices
    all_indices = np.concatenate([dict_users[i] for i in range(num_agents)])
    assert len(all_indices) == len(np.unique(all_indices)), "Found duplicate indices"

    for i in range(num_agents):
        agent_labels = labels[dict_users[i]]
        assert len(agent_labels) ==5, f"Agent {i} has no samples"


def test_imbalanced_classes_true_boundaries():
    """Test true class boundaries with imbalanced classes"""
    num_agents = 2
    num_classes_per_agent = 1

    # 15 samples of class 0, 5 samples of class 1 (imbalanced)
    labels = np.array([0]*15 + [1]*5)
    num_samples = len(labels)
    np.random.shuffle(labels)

    dict_users = _shard_based_data_division(
        num_samples, num_agents, num_classes_per_agent, labels,
        allow_unequal_size=True, use_true_class_boundaries=True
    )

    # Verify one agent has 15 samples and one has 5 samples
    sample_counts = sorted([len(dict_users[i]) for i in range(num_agents)])
    assert sample_counts == [5, 15], f"Expected [5, 15], got {sample_counts}"

    # Verify each agent has exactly 1 class
    for i in range(num_agents):
        agent_labels = labels[dict_users[i]]
        num_classes = len(np.unique(agent_labels))
        assert num_classes == num_classes_per_agent, f"Agent {i} has {num_classes} classes, expected {num_classes_per_agent}"


def test_label_sorted_division_iid_mixes_the_labels():
    torch.manual_seed(0)
    random.seed(0)
    labels = np.array([0] * 500 + [1] * 500)
    division = _label_sorted_data_division(labels, 10, 0.0)
    assert [len(d) for d in division] == [100] * 10
    assert len(np.unique(np.concatenate(division))) == 1000
    assert all(0 < labels[d].mean() < 1 for d in division)


def test_label_sorted_division_max_non_iid_gives_label_blocks():
    torch.manual_seed(0)
    random.seed(0)
    # 1003 samples: 100 per agent, the last 3 of the sorted order unused.
    labels = np.array([0] * 450 + [1] * 553)
    division = _label_sorted_data_division(labels, 10, 1.0)
    assert [len(d) for d in division] == [100] * 10
    assert len(np.unique(np.concatenate(division))) == 1000
    # Sorted by label: only the agent on the boundary between the labels holds both.
    assert sum(0 < labels[d].mean() < 1 for d in division) == 1
