import random
import warnings

import pytest
import torch

from yuzu.sampler import a9a, CelebA, CelebALeaf, CelebASmiling, CIFAR10, CIFAR100, EuroSAT, \
    FashionMnist, Mnist, Mushrooms, OxfordPets, Phishing, Shakespeare, SvmDataSampler, VOC2012, w8a


# The start of the warning a sampler built with load=False gives when it reads its data
# for a shape value. Other warnings (torch warns about sparse tensors) are not checked.
BUILT_WITHOUT_DATA = r".* was built without its data"


class Toy(SvmDataSampler):
    """A libsvm dataset with labels -1/+1 and three features."""

    def __init__(self, path, load=True):
        SvmDataSampler.__init__(self, number_of_agents=2, filename="toy", path=str(path),
                                load=load)

    def label_adjustment(self, labels):
        labels = SvmDataSampler.label_adjustment(self, labels)
        return (labels + 1) // 2

    def data_adjustment(self, data):
        return SvmDataSampler.data_adjustment(self, data)


@pytest.fixture
def toy_path(tmp_path):
    lines = [f"{'+1' if i % 2 else '-1'} {i % 3 + 1}:1" for i in range(20)]
    (tmp_path / "toy").write_text("\n".join(lines) + "\n")
    # A test file, so reading the data draws nothing from the RNGs.
    (tmp_path / "toy.t").write_text("\n".join(lines[:6]) + "\n")
    return tmp_path


LAZY_SAMPLERS = {
    "mnist": lambda path: Mnist(4, data_path=path, download=False, load=False),
    "fmnist": lambda path: FashionMnist(4, data_path=path, download=False, load=False),
    "cifar10": lambda path: CIFAR10(4, data_path=path, download=False, load=False),
    "cifar100": lambda path: CIFAR100(4, data_path=path, download=False, load=False),
    "celeba": lambda path: CelebA(4, data_path=path, download=False, load=False),
    "celeba_leaf": lambda path: CelebALeaf(4, data_path=path, download=False, load=False),
    "celeba_smiling": lambda path: CelebASmiling(4, data_path=path, download=False, load=False),
    "eurosat": lambda path: EuroSAT(4, data_path=path, download=False, load=False),
    "oxford_pets": lambda path: OxfordPets(4, data_path=path, download=False, load=False),
    "voc2012": lambda path: VOC2012(4, data_path=path, download=False, load=False),
    "shakespeare": lambda path: Shakespeare(4, data_path=path, download=False, load=False),
    # The libSVM datasets of the package read data/svm; path is not theirs.
    "w8a": lambda path: w8a(4, load=False),
    "a9a": lambda path: a9a(4, load=False),
    "phishing": lambda path: Phishing(4, load=False),
    "mushrooms": lambda path: Mushrooms(4, load=False),
    "libsvm": lambda path: Toy(path, load=False),
}

# Their shape values are fixed or come from their settings, so their config needs no data.
WITHOUT_DATA = [name for name in LAZY_SAMPLERS if name != "libsvm"]


@pytest.mark.parametrize("name", LAZY_SAMPLERS)
def test_lazy_sampler_reads_no_files(tmp_path, name):
    path = tmp_path / "data"
    LAZY_SAMPLERS[name](str(path))
    assert not path.exists()


@pytest.mark.parametrize("name", WITHOUT_DATA)
def test_lazy_sampler_exports_its_config_without_data(tmp_path, name):
    path = tmp_path / "data"
    sampler = LAZY_SAMPLERS[name](str(path))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=BUILT_WITHOUT_DATA)
        config = sampler.export_config()
    assert config["num_users"] == 4
    assert not sampler._loaded
    assert not path.exists()


class FixedToy(Toy):
    _number_of_features = 3


class WrongToy(Toy):
    _number_of_features = 4


def test_fixed_value_gives_the_config_of_the_data(toy_path):
    lazy = FixedToy(toy_path, load=False)
    assert lazy.export_config() == Toy(toy_path).export_config()
    assert not lazy._loaded


def test_load_raises_if_the_data_differs_from_a_fixed_value(toy_path):
    lazy = WrongToy(toy_path, load=False)
    with pytest.raises(ValueError, match="WrongToy has a fixed feature space of \\(4,\\)"):
        lazy.load()
    with pytest.raises(ValueError, match="feature space"):
        WrongToy(toy_path)


def test_lazy_sampler_reads_its_data_for_a_shape_value_with_a_warning(toy_path):
    with pytest.warns(UserWarning, match="Toy was built without its data.*feature space"):
        config = Toy(toy_path, load=False).export_config()
    assert config == Toy(toy_path).export_config()


def test_eager_sampler_does_not_warn(toy_path):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=BUILT_WITHOUT_DATA)
        Toy(toy_path).export_config()


def seeded_labels(sampler):
    # The split draws from torch, the order of the agents from random.
    torch.manual_seed(0)
    random.seed(0)
    return [d.labels for d in sampler.get_train_datasets()]


def test_lazy_sampler_reads_its_data_on_first_use_without_a_warning(toy_path):
    eager = seeded_labels(Toy(toy_path))
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=BUILT_WITHOUT_DATA)
        lazy = seeded_labels(Toy(toy_path, load=False))
    assert all(torch.equal(e, l) for e, l in zip(eager, lazy))


def test_load_reads_the_data_once(toy_path):
    sampler = Toy(toy_path, load=False)
    sampler.load()
    test = sampler.get_test_dataset()
    sampler.load()
    assert sampler.get_test_dataset() is test


def test_mnist_lazy_config_equals_eager(mnist_data):
    lazy = Mnist(4, download=False, load=False)
    assert lazy.export_config() == Mnist(4, download=False).export_config()
    assert not lazy._loaded


def test_shakespeare_load_draws_as_building_with_load(shakespeare_data):
    # IID: the pooled sequences are shuffled with the global RNG while reading.
    random.seed(0)
    eager = Shakespeare(4, non_iid=False, download=False)
    random.seed(0)
    lazy = Shakespeare(4, non_iid=False, download=False, load=False)
    lazy.load()
    for e, l in zip(eager.get_train_datasets(), lazy.get_train_datasets()):
        assert len(e) == len(l)
        assert torch.equal(e[0][0], l[0][0])
    assert lazy.export_config() == eager.export_config()
    unread = Shakespeare(4, non_iid=False, download=False, load=False)
    assert unread.export_config() == eager.export_config()
    assert not unread._loaded
