import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--download-data", action="store_true", default=False,
        help="Download datasets before running integration tests",
    )


@pytest.fixture
def oxford_pets_data(request):
    """Ensures Oxford Pets data is present, skipping if it is not.

    - Data already present → run
    - --download-data flag set → download via OxfordPets then run
    - Otherwise → skip
    """
    from yuzu.sampler import OxfordPets
    want_download = request.config.getoption("--download-data")
    try:
        OxfordPets(number_of_agents=1, download=want_download)
    except RuntimeError:
        pytest.skip("Oxford Pets data not present; pass --download-data to fetch it")


@pytest.fixture
def shakespeare_data(request):
    """Ensures Shakespeare data is present, skipping if it is not.

    - Data already present → run
    - --download-data flag set → download via Shakespeare then run
    - Otherwise → skip
    """
    from yuzu.sampler import Shakespeare
    want_download = request.config.getoption("--download-data")
    try:
        Shakespeare(number_of_agents=1, download=want_download)
    except RuntimeError:
        pytest.skip("Shakespeare data not present; pass --download-data to fetch it")
    except OSError as e:
        pytest.skip(f"Shakespeare download failed ({e}); check network or try again")


@pytest.fixture
def celeba_data(request):
    """Ensures CelebA data is present, skipping if it is not.

    - Data already present → run
    - --download-data flag set → download via CelebA then run
    - Otherwise → skip

    Note: torchvision's CelebA downloader relies on Google Drive and often
    hits rate limits — manual download may be required.
    """
    from yuzu.sampler import CelebA
    want_download = request.config.getoption("--download-data")
    try:
        CelebA(number_of_agents=1, download=want_download)
    except RuntimeError:
        pytest.skip("CelebA data not present; pass --download-data to fetch it")


@pytest.fixture
def mnist_data(request):
    from yuzu.sampler import Mnist
    want_download = request.config.getoption("--download-data")
    try:
        Mnist(number_of_agents=1, download=want_download)
    except RuntimeError:
        pytest.skip("MNIST data not present; pass --download-data to fetch it")


@pytest.fixture
def fmnist_data(request):
    from yuzu.sampler import FashionMnist
    want_download = request.config.getoption("--download-data")
    try:
        FashionMnist(number_of_agents=1, download=want_download)
    except RuntimeError:
        pytest.skip("FashionMNIST data not present; pass --download-data to fetch it")


@pytest.fixture
def cifar10_data(request):
    from yuzu.sampler import CIFAR10
    want_download = request.config.getoption("--download-data")
    try:
        CIFAR10(number_of_agents=1, download=want_download)
    except RuntimeError:
        pytest.skip("CIFAR-10 data not present; pass --download-data to fetch it")


@pytest.fixture
def cifar100_data(request):
    from yuzu.sampler import CIFAR100
    want_download = request.config.getoption("--download-data")
    try:
        CIFAR100(number_of_agents=1, download=want_download)
    except RuntimeError:
        pytest.skip("CIFAR-100 data not present; pass --download-data to fetch it")
