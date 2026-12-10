
import math
import warnings
import scipy.sparse
from libsvm.svmutil import svm_read_problem
from .base_sampler import Sampler, _label_sorted_data_division
import logging
import torch, numpy as np
from torch.utils.data import Dataset, TensorDataset, Subset
from abc import abstractmethod
from pathlib import Path
import bz2
import torch


_logger = logging.getLogger(__name__)


class SparseTensorDataset(TensorDataset):
    """TensorDataset that converts sparse tensors to dense when accessed."""

    def __getitem__(self, index):
        result = super().__getitem__(index)
        # Convert any sparse tensors to dense
        return tuple(
            item.to_dense() if (hasattr(item, 'is_sparse') and item.is_sparse) else item
            for item in result
        )


class SparseCSRBatchDataset(Dataset):
    """Dataset backed by a sparse CSR matrix that yields sparse batches
    without converting to dense. Use ``get_sparse_batch(indices)`` to
    extract a batch as a new CSR tensor."""

    def __init__(self, sparse_csr_data, labels):
        self.data = sparse_csr_data   # Full CSR matrix (n_samples x n_features)
        self.labels = labels.to(dtype=sparse_csr_data.dtype)
        assert torch.allclose(self.labels, self.labels.round()), \
            f"Labels must be binary (0 or 1), got unique values: {self.labels.unique()}"
        # Views into self.data's storage — no data duplication
        self._crow = sparse_csr_data.crow_indices()
        self._col = sparse_csr_data.col_indices()
        self._vals = sparse_csr_data.values()
        self._ncols = sparse_csr_data.shape[1]

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, index):
        warnings.warn(
            "SparseCSRBatchDataset.__getitem__ converts sparse data to dense. "
            "Use get_sparse_batch(indices) instead.",
            DeprecationWarning, stacklevel=2,
        )
        return self.data[index].to_dense(), self.labels[index]

    def get_sparse_batch(self, indices):
        """Extract rows as a new CSR tensor without converting to dense."""
        new_crow = [0]
        cols = []
        vals = []
        for idx in indices:
            start = self._crow[idx].item()
            end = self._crow[idx + 1].item()
            cols.append(self._col[start:end])
            vals.append(self._vals[start:end])
            new_crow.append(new_crow[-1] + (end - start))

        new_crow = torch.tensor(new_crow, dtype=self._crow.dtype)
        new_col = torch.cat(cols) if cols else torch.empty(0, dtype=self._col.dtype)
        new_vals = torch.cat(vals) if vals else torch.empty(0, dtype=self._vals.dtype)

        batch_data = torch.sparse_csr_tensor(
            new_crow, new_col, new_vals,
            size=(len(indices), self._ncols)
        )
        batch_labels = self.labels[indices]
        return batch_data, batch_labels


class SvmDataSampler(Sampler):
    # The number of features, if the class fixes it; None reads it from the data.
    _number_of_features: int | None = None

    @classmethod
    def get_data_dtype(cls):
        if hasattr(cls,"_data_target_dtype"):
            return cls._data_target_dtype
        else:
            return torch.float64
        
    @classmethod    
    def set_data_dtype(cls,newtype):
        cls._data_target_dtype = newtype

    @classmethod 
    def get_label_dtype(cls):
        if hasattr(cls,"_label_target_dtype"):
            return cls._label_target_dtype
        else:
            return torch.long
        
    @classmethod
    def set_label_dtype(cls,newtype):
        cls._label_target_dtype = newtype

    
    @abstractmethod
    def label_adjustment(self, labels):
        if isinstance(labels,np.ndarray):
            return torch.tensor(labels,dtype=self.get_label_dtype())
        else:
            return labels.to(dtype=self.get_label_dtype())

    @abstractmethod
    def data_adjustment(self, data):
        if isinstance(data,np.ndarray) :
            return torch.tensor(data,dtype=self.get_data_dtype())
        else:
            return data.to(dtype=self.get_data_dtype())

    @property
    def non_iid_factor(self):
        return self._non_iid_factor
    
    @non_iid_factor.setter
    def non_iid_factor(self, new_value):

        if not (0<= new_value <=1):
            raise Exception(f"Non-iid-ness must be between 0 and 1, given {new_value}")
        self._non_iid_factor = new_value

    @classmethod
    def urlretrieve_with_progress(cls, url, temp_folder = Path("")):
        from urllib.request import urlretrieve
        from urllib.parse import urlparse
        from tqdm import tqdm
        # tqdm progress bar hook
        class DownloadProgressBar(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)

        # Extract filename from URL using pathlib only
        filename = Path(urlparse(url).path).name
        target_path = temp_folder / filename

        with DownloadProgressBar(unit='B', unit_scale=True, mininterval=1.0) as t:
            return urlretrieve(url, filename=target_path, reporthook=t.update_to)

    @classmethod
    def post_download_process(cls, downloaded_path: Path, target_file: Path):
        # assume that if the file is named this way it should be decompressed
        if downloaded_path.suffix == ".bz2":
            with bz2.open(downloaded_path, "rb") as bzf:
                with open(target_file, "wb") as f:
                    f.write(bzf.read())
        else:
            # Rename the file.
            downloaded_path.rename(target_file)
        

    def __init__(self,
                 number_of_agents: int,
                 filename: str,
                 non_iid_factor: float = 0.0,
                 *,
                 url_train: str = "",
                 url_test: str = "",
                 path: str = "data/svm",
                 load: bool = True) -> None:
        # The dataset is read from the desired location, by load() unless load=False.
        # A testing dataset is a file with the same name with suffix ".t", if there is one.
        super().__init__(number_of_agents)
        self._path = Path(path)

        self.path_training: Path = self._path/filename
        self.path_testing: Path = self.path_training.with_suffix(".t")
        self._name = filename
        self.non_iid_factor = non_iid_factor
        self._url_train = url_train
        self._url_test = url_test
        if load:
            self.load()

    def _load(self):
        path = self._path
        path.mkdir(parents=True, exist_ok=True)
        if not (self.path_training).exists():
            if self._url_train != "":
                _logger.warning(f"Downloading training data using {self._url_train},\n and storing the content in {self.path_training}")
                downloaded_path, _ = self.urlretrieve_with_progress(self._url_train,
                                                                    temp_folder=path)
                self.post_download_process(downloaded_path=downloaded_path,
                                           target_file=self.path_training)
            else:
                raise Exception("Dataset not present, and no url given for download.")

        if not self.path_testing.exists():
            if  self._url_test != "":
                # This should download using the url.
                _logger.warning(f"Downloading test data using {self._url_test},\n and storing the content in {self.path_testing}")
                downloaded_path, _ = self.urlretrieve_with_progress(self._url_test,
                                                                    temp_folder=path)
                self.post_download_process(downloaded_path=downloaded_path,
                                           target_file=self.path_testing)

        # Load the training data
        labels,data = svm_read_problem(self.path_training, return_scipy=True)
        test = svm_read_problem(self.path_testing, return_scipy=True) \
            if self.path_testing.exists() else None

        # A file is as wide as its largest feature index, so a feature that only one of the
        # files has makes the other one narrower; both get the width of the wider one.
        width = max(data.shape[1], test[1].shape[1]) if test is not None else data.shape[1]
        if self._number_of_features is not None:
            self._check("feature space", self.feature_space, (width,))
        data = self._widen(data, width)

        # Check if there is a testing dataset
        if test is not None:
            test_labels, test_data = test
            test_data = self._convert_to_sparse_csr(self._widen(test_data, width))
            self._test = SparseCSRBatchDataset(self.data_adjustment(test_data),
                                         self.label_adjustment(test_labels)
                                         )
        else:
            tesing_fraction = 0.2
            # Take 20% of the data as testing data
            test_indicies = np.random.permutation(np.arange(len(labels)))[:int(np.ceil(len(labels)*tesing_fraction))]
            training_indicies = np.setdiff1d(np.arange(len(labels)), test_indicies)
            test_data = self._convert_to_sparse_csr(data[test_indicies])
            self._test = SparseCSRBatchDataset(self.data_adjustment(test_data),
                                         self.label_adjustment(labels[test_indicies]))

            # Shrink the data and labels
            labels = labels[training_indicies]
            data = data[training_indicies]
        
        self._train_labels = labels
        self._train_data = data

    @staticmethod
    def _widen(matrix, width: int):
        """The CSR matrix with columns of zeros appended up to width."""
        return scipy.sparse.csr_matrix((matrix.data, matrix.indices, matrix.indptr),
                                       shape=(matrix.shape[0], width))


    def _divide_training_data(self, labels, data):
        # Splits the data among agents by label; see _label_sorted_data_division.
        datasets =[]
        for c in _label_sorted_data_division(labels, self.number_of_agents,
                                             self.non_iid_factor):
            a = self._convert_to_sparse_csr(data[c,...])

            datasets.append(SparseCSRBatchDataset(self.data_adjustment(a),
                                            self.label_adjustment(torch.tensor(labels[c]))
                                            ))
        return datasets

    def get_train_datasets(self):
        self.load()
        return self._divide_training_data(self._train_labels, self._train_data)

    @property
    def number_of_training_samples(self):
        self.load()
        return len(self._train_labels)

    @property
    def numer_of_testing_samples(self):
        self.load()
        return len(self._test)
    
    @property
    def train_data_fraction(self):
        train_samples = self.number_of_training_samples
        test_samples = self.numer_of_testing_samples
        return test_samples/(train_samples+test_samples)

    def _convert_to_sparse_csr(self, data):
        # return torch.tensor(data.toarray())
        return torch.sparse_csr_tensor(torch.from_numpy(data.indptr),
                                        torch.from_numpy(data.indices),
                                        torch.from_numpy(data.data),
                                        size=data.shape) # Force it to be of the same dimension 

    def get_test_dataset(self):
        self.load()
        return self._test

    @property
    def feature_space(self):
        if self._number_of_features is not None:
            return (self._number_of_features,)
        # Look this up in the test dataset
        self._load_for("feature space")
        return (self.get_test_dataset().data.shape[-1],)

    @property
    def number_of_classes(self):
        # Look this up in the test dataset
        return 2
    
    def export_config(self):
        d = super().export_config()
        d["dataset"] = self._name
        if math.isclose(self.non_iid_factor,0):
            d["iid"] = True
        else:
            d["iid"] = False
            d["non-idd-factor"] = self.non_iid_factor
        d["reshuffled fraction"] = 1 - self.non_iid_factor
        return d
        