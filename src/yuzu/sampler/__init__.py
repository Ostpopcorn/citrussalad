from .base_sampler import (
    Sampler,
    ClassificationSampler,
    SegmentationSampler,
    LanguageModelSampler,
)

from .shakespeare import Shakespeare

from .segmentation_datasets import (
    TorchVisionSegmentationSampler,
    OxfordPets,
    VOC2012,
)


from .libsvm_datasets import (
    SvmDataSampler,
    w8a,
    Phishing,
    Mushrooms,
    a9a,
    Epsilon,
    RCV1,
)

from .linear_sampler import LinearSampler

from .standard_datasets import(
    CIFAR10,
    CIFAR100,
    Mnist,
    FashionMnist,
    CelebA,
    CelebALeaf,
    CelebASmiling,
    EuroSAT,
)
