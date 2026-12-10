import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from yuzu._agent import Agent, Server
from yuzu.global_paramters import P as GlobParam
# from yuzu.loss_functions import LogisticRegression
from yuzu.new_localupdate import LocalUpdate


import math
from typing import Any, Callable, Optional, Tuple, Type, overload


class FedAvg(LocalUpdate):
    """Class that determines the number of batches (or local iterations) per iteration."""

    _glob_params = GlobParam()

    # Clear the optimizer state (e.g. momentum buffers) after each local training, so
    # every round starts from fresh state and the state does not occupy device memory
    # between rounds.
    reset_optimizer_state = True

    # The device train() and evaluate() use when they are given none; the default_device
    # setter changes it for one instance.
    _default_device = torch.device("cpu")

    # The test batch size evaluate() uses when it is given none; None falls back to the
    # global default_test_batch_size. Only memory depends on it, so it is not exported.
    eval_batch_size: Optional[int] = None


    @property
    def batch_size(self) -> Optional[int]:
        return self._batch_size

    @batch_size.setter
    def batch_size(self, value: int) -> None:
        if value <= 0:
            raise ValueError(f"batch_size must be positive, got {value}")

        self._check_allowed_to_set(bs=value)
        self._batch_size = value

    @property
    def num_steps(self) -> Optional[int]:
        return self._num_steps

    @num_steps.setter
    def num_steps(self, value: int) -> None:
        if value <= 0:
            raise ValueError(f"num_steps must be positive, got {value}")

        self._check_allowed_to_set(ns=value)
        self._num_steps = value

    @property
    def num_epochs(self) -> Optional[int]:
        return self._num_epochs

    @num_epochs.setter
    def num_epochs(self, value: int) -> None:
        if value <= 0:
            raise ValueError(f"num_epochs must be positive, got {value}")

        self._check_allowed_to_set(ne=value)
        self._num_epochs = value

    def _validate_two_set(self) -> None:
        """Ensure only two of the three are set, and handle batch_size = -1."""

        active = sum(x is not None for x in [self.batch_size, self.num_steps, self.num_epochs])
        if active != 2:
            raise ValueError("Exactly two of 'batch_size', 'num_steps', and 'num_epochs' must be set.")

    def _check_allowed_to_set(self, bs=None, ns=None, ne=None):
        """Check that setting the given (non-None) parameter won’t result in all three being set."""
        props = [
            (bs, self.num_steps, self.num_epochs),
            (self.batch_size, ns, self.num_epochs),
            (self.batch_size, self.num_steps, ne),
        ]
        if any(x is not None and y is not None and z is not None for x, y, z in props):
            raise ValueError("Only two of 'batch_size', 'num_steps', and 'num_epochs' can be set at a time.")

    def _configure_training_params(self,
                                   batch_size: Optional[int] = None,
                                   num_steps: Optional[int] = None,
                                   num_epochs: Optional[int] = None) -> None:
        """Configure training parameters with basic count validation."""

        self._batch_size = None
        self._num_steps = None
        self._num_epochs = None

        provided = {
            "batch_size": batch_size,
            "num_steps": num_steps,
            "num_epochs": num_epochs
        }
        non_null = {k: v for k, v in provided.items() if v is not None}

        if len(non_null) != 2:
            raise ValueError(
                f"Exactly two of 'batch_size', 'num_steps', and 'num_epochs' must be set. "
                f"Provided: {list(non_null.keys())}"
            )

        # Assign through property setters to enforce logic
        for key, val in provided.items():
            if key == "batch_size" and val is not None:
                self.batch_size = val
            elif key == "num_steps" and val is not None:
                self.num_steps = val
            elif key == "num_epochs" and val is not None:
                self.num_epochs = val

    @property
    def steps_in_most_recent_training(self) -> int:
        return self._most_recent_steps_taken

    @property
    def epochs_in_most_recent_training(self) -> int:
        return self._most_recent_epochs

    @property
    def batch_size_in_most_recent_training(self) -> int:
        return self._most_recent_batch_size

    @overload
    def __init__(self,
                 *,
                 batch_size: int,
                 num_epochs: int,
                 loss_func: Type[nn.Module] = nn.CrossEntropyLoss,
                 pre_loss_func: Optional[Type[nn.Module]] = None,
                 post_loss_func: Optional[Type[nn.Module]] = None
                 ) -> None: ...

    @overload
    def __init__(self,
                 *,
                 batch_size: int,
                 num_steps: int,
                 loss_func: Type[nn.Module] = nn.CrossEntropyLoss,
                 pre_loss_func: Optional[Type[nn.Module]] = None,
                 post_loss_func: Optional[Type[nn.Module]] = None
                 ) -> None: ...

    @overload
    def __init__(self,
                 *,
                 num_epochs: int,
                 num_steps: int,
                 loss_func: Type[nn.Module] = nn.CrossEntropyLoss,
                 pre_loss_func: Optional[Type[nn.Module]] = None,
                 post_loss_func: Optional[Type[nn.Module]] = None
                 ) -> None: ...

    def __init__(self,
                 *,
                 batch_size: Optional[int] = None,
                 num_steps: Optional[int] = None,
                 num_epochs: Optional[int] = None,
                 loss_func: Type[nn.Module] = nn.CrossEntropyLoss,
                 pre_loss_func: Optional[Type[nn.Module]] = None,
                 post_loss_func: Optional[Type[nn.Module]] = None
                 ) -> None:
        super().__init__()


        self._configure_training_params(batch_size=batch_size,
                                        num_steps=num_steps,
                                        num_epochs=num_epochs)

        self._most_recent_steps_taken = 0
        self._most_recent_epochs = 0
        self._most_recent_batch_size = 0

        self.loss_func = loss_func
        self.pre_loss_func = pre_loss_func
        self.post_loss_func = post_loss_func




    def batcherizer(self, dataset,*args,**kwargs):
        """Generator function for controlling the training loop and its number of iterations,
        either by number of local epochs or number of local steps.
        It yields batches of images and labels from the data loader.
        """
        self._validate_two_set()

        self._most_recent_epochs = 0
        self._most_recent_steps_taken = 0

        if self.batch_size is None:
            batch_size = math.ceil(len(dataset)/self.num_steps)
        else:
            batch_size = self.batch_size
        self._most_recent_batch_size = batch_size

        if "shuffle" not in kwargs:
            kwargs["shuffle"] = True
        shuffle = kwargs.pop("shuffle")

        # Build an iterator factory: sparse CSR bypasses DataLoader
        from yuzu.sampler.base_libsvm import SparseCSRBatchDataset
        if isinstance(dataset, SparseCSRBatchDataset):
            n = len(dataset)
            def make_iter():
                order = torch.randperm(n) if shuffle else torch.arange(n)
                for start in range(0, n, batch_size):
                    yield dataset.get_sparse_batch(order[start:start + batch_size])
        else:
            data_loader = DataLoader(dataset, *args, batch_size=batch_size, shuffle=shuffle, **kwargs)
            def make_iter():
                return iter(data_loader)

        if self.num_epochs:
            for ep_i in range(self.num_epochs):
                self._most_recent_epochs += 1
                for data in make_iter():
                    self._most_recent_steps_taken +=1
                    yield data
        elif self.num_steps:
            self._most_recent_steps_taken = 0
            generator = make_iter()
            self._most_recent_epochs = 1
            while self._most_recent_steps_taken < self.num_steps:
                self._most_recent_steps_taken +=1
                try:
                    yield next(generator)
                except StopIteration:
                    generator = make_iter()
                    self._most_recent_epochs += 1
                    yield next(generator)

        else:
            raise Exception("wtf?")



    @property
    def loss_func(self) -> nn.Module:
        return self._loss_func

    @loss_func.setter
    def loss_func(self, value: Type[nn.Module]) -> None:
        if isinstance(value, type) and issubclass(value, nn.Module):
            self._loss_func = value()
        elif isinstance(value, nn.Module):
            self._loss_func = value
        else:
            raise TypeError("loss_func must be a subclass or instance of nn.Module")

    @property
    def pre_loss_func(self) -> Optional[nn.Module]:
        return self._pre_loss_func

    @pre_loss_func.setter
    def pre_loss_func(self, value: Optional[Type[nn.Module]]) -> None:
        if value is None:
            self._pre_loss_func = None
        elif isinstance(value, type) and issubclass(value, nn.Module):
            self._pre_loss_func = value()
        elif isinstance(value, nn.Module):
            self._pre_loss_func = value
        else:
            raise TypeError("reg_func must be None, or a subclass or instance of nn.Module")

    @property
    def post_loss_func(self) -> Optional[nn.Module]:
        return self._post_loss_func

    @post_loss_func.setter
    def post_loss_func(self, value: Optional[Type[nn.Module]]) -> None:
        if value is None:
            self._post_loss_func = None
        elif isinstance(value, type) and issubclass(value, nn.Module):
            self._post_loss_func = value()
        elif isinstance(value, nn.Module):
            self._post_loss_func = value
        elif isinstance(value, Callable):
            self._post_loss_func = value
        else:
            raise TypeError("post_loss_func must be None, or a subclass or instance of nn.Module")

    @property
    def default_device(self):
        return getattr(self,"_default_device")

    @default_device.setter
    def default_device(self, new_device):
        if isinstance(new_device, torch.device):
            setattr(self,"_default_device",new_device)
            return
        raise Exception(f"Bad device {new_device}, of type {type(new_device)}.")


    def _solve_mini_mini_batches(self, num_samples, device) -> list[slice]:
            # We now do gradient computation in batches to fit on a smaller GPU
        # The size of each batch
        if device.type == "cuda" and self._glob_params.max_samples_on_gpu:
            aggregate_batch_size = self._glob_params.max_samples_on_gpu
        else:
            aggregate_batch_size = None

        # A fallback to do all at once.
        if aggregate_batch_size is None:
            aggregate_batch_size = num_samples

        # At most num_samples in a batch.
        aggregate_batch_size = min(num_samples, aggregate_batch_size)

        starts = torch.arange(start=0,end=num_samples,step=aggregate_batch_size)
        slices = []

        for start in starts:
            end = torch.min(torch.tensor([start + aggregate_batch_size,num_samples]))
            slices.append(slice(start,end))

        return slices


    def _compute_grad(self, agent, data, targets, device:torch.device):
        # Computes the gradient into .grad of the paramters of the model.
        tot_num_samples = len(targets)
        slices = self._solve_mini_mini_batches(tot_num_samples,device)

        total_loss = 0.0
        for c_slice in slices:
            # There is only one batch: no slicing (is bad for sparse data)
            if len(slices) == 1:
                c_targets = targets.to(device,non_blocking=True)
                c_data = data.to(device,non_blocking=True)
            else:
                if data.is_sparse or data.is_sparse_csr:
                    raise RuntimeError("The loop can only hanlde using sparse data in a single aggregate batch. Increase max_samples_on_gpu.")
                c_targets = targets[c_slice,...].to(device,non_blocking=True)
                c_data = data[c_slice,...].to(device,non_blocking=True)
            if device.type == "cuda":
                torch.cuda.synchronize()

            model_output = agent.torch_model(c_data)

            if self.pre_loss_func is not None:
                model_output += self.pre_loss_func(agent.torch_model.state_dict())

            loss = self.loss_func(model_output, c_targets)

            if self.post_loss_func is not None:
                loss += self.post_loss_func(agent,c_data,c_targets)

            # Rescale loss to have the correct mean from this mini-mini batching.
            scale_factor = (c_targets.shape[0]/tot_num_samples)
            loss*=scale_factor

            # Accumulate the loss value for reporting
            total_loss += loss.item()

            # Accumulate the gradients.
            loss.backward()

        return total_loss

    def train(self, agent: Agent,
              device:torch.device = None,
              **kwargs):

        if device is None:
            device = self.default_device

        # Non-blocking only onto an accelerator: CPU training would read unfinished copies.
        agent.to(device, non_blocking=device.type != "cpu")
        agent.torch_model.train()

        sample_count = []
        batch_losses = []
        for (data, targets) in self.batcherizer(agent.dataset,**kwargs):

            agent.optimizer.zero_grad()

            loss = self._compute_grad(agent, data, targets, device)

            # After all gradient we do the step
            agent.optimizer.step()

            # if loss is tensor do and .item()
            if isinstance(loss, torch.Tensor):
                loss = loss.item()

            batch_losses.append(loss)
            sample_count.append(len(targets))
        batch_losses = torch.tensor(batch_losses)
        sample_count = torch.tensor(sample_count,dtype=batch_losses.dtype)
        total_samples = torch.sum(sample_count)
        epoch_loss = torch.dot(batch_losses,sample_count/total_samples)
        epoch_loss = epoch_loss.item()


        if len(batch_losses) != self.steps_in_most_recent_training:
            raise Exception(
                f"Number of batches does not match, {len(batch_losses)} != {self.steps_in_most_recent_training}...")

        self._finish_training(agent)

        # agent.torch_model.to(self.default_device)
        return epoch_loss

    def _finish_training(self, agent: Agent) -> None:
        """Clear the gradients, and the optimizer state if reset_optimizer_state is set."""
        agent.optimizer.zero_grad()
        if self.reset_optimizer_state:
            agent.optimizer.state.clear()

    _VALID_METRICS = frozenset({"loss", "character_accuracy", "pixel_accuracy", "recall", "f1"})

    def evaluate(self,
                 dataset: Dataset | Agent,
                 metrics: str | list[str] = "loss",
                 torch_model: nn.Module = None,
                 batch_size: int = None,
                 device: torch.device = None) -> dict[str, Any]:
        """Run one forward pass and return all requested metrics.

        ``metrics`` can be a single string or a list of strings.  Supported values:
        ``"loss"``, ``"accuracy"`` (top-1), ``"topN"`` (top-N, e.g. ``"top3"``),
        ``"character_accuracy"``, ``"pixel_accuracy"``, ``"recall"``, ``"f1"``.
        ``"loss"`` is always computed and always present in the returned dict.
        ``"recall"`` and ``"f1"`` are macro-averaged across classes.

        Returns a dict keyed by metric name.  Example::

            results = updater.evaluate(server, ["accuracy", "top3"], device=device)
            top1 = results["accuracy"]
            top3 = results["top3"]
            loss = results["loss"]
        """
        def parse_accuracy_k(name: str) -> int | None:
            if name == "accuracy":
                return 1
            if name.startswith("top") and name[3:].isdigit():
                return int(name[3:])
            return None

        if isinstance(metrics, str):
            metrics = [metrics]

        # Validate: fixed metrics or valid accuracyN patterns
        invalid = {m for m in metrics
                   if m not in self._VALID_METRICS and parse_accuracy_k(m) is None}
        if invalid:
            raise ValueError(f"Unknown metrics: {invalid}. "
                             f"Expected one of {self._VALID_METRICS} or 'topN' (e.g. 'top3').")

        metrics_set = set(metrics)
        # Map each accuracy metric name → k
        accuracy_ks: dict[str, int] = {
            m: parse_accuracy_k(m) for m in metrics_set if parse_accuracy_k(m) is not None
        }

        # Resolve dataset / model from Agent or Server
        if isinstance(dataset, (Agent, Server)):
            torch_model = dataset.torch_model
            dataset = dataset.dataset
        elif torch_model is None:
            raise ValueError("Must provide a dataset and torch model.")

        if device is None:
            device = self.default_device

        if batch_size is None:
            batch_size = self.eval_batch_size
        if batch_size is None:
            batch_size = self._glob_params.default_test_batch_size
        if batch_size is None:
            batch_size = len(dataset)
        if device.type == "cuda" and self._glob_params.max_samples_on_gpu:
            if batch_size > self._glob_params.max_samples_on_gpu:
                batch_size = self._glob_params.max_samples_on_gpu

        # Initialize accumulators — loss is always tracked
        loss: dict = {"batch_loss": [], "counts": []}
        metric_data: dict[str, dict] = {m: {"correct": []} for m in accuracy_ks}
        if "character_accuracy" in metrics_set:
            metric_data["character_accuracy"] = {"correct_chars": [], "counts": []}
        if "pixel_accuracy" in metrics_set:
            metric_data["pixel_accuracy"] = {"correct_pixels": [], "counts": []}
        need_class_stats = "recall" in metrics_set or "f1" in metrics_set
        class_stats: dict[str, torch.Tensor | None] = {"tp": None, "fp": None, "fn": None}

        torch_model.to(device)
        torch_model.eval()

        _is_bce = isinstance(self.loss_func, (nn.BCELoss, nn.BCEWithLogitsLoss))
        _threshold = 0.0 if isinstance(self.loss_func, nn.BCEWithLogitsLoss) else 0.5

        with torch.no_grad():
            # Sparse CSR path: bypass DataLoader (it cannot collate sparse tensors)
            from yuzu.sampler.base_libsvm import SparseCSRBatchDataset
            if isinstance(dataset, SparseCSRBatchDataset):
                def _sparse_eval_batches():
                    n = len(dataset)
                    for start in range(0, n, batch_size):
                        indices = torch.arange(start, min(start + batch_size, n))
                        yield dataset.get_sparse_batch(indices)
                batch_iter = _sparse_eval_batches()
            else:
                batch_iter = DataLoader(dataset, batch_size=batch_size)

            for data, target in batch_iter:
                data, target = data.to(device), target.to(device)
                model_output = torch_model(data)
                batch_loss = self.loss_func(model_output, target)

                loss["batch_loss"].append(batch_loss.item())
                loss["counts"].append(target.shape[0])

                for m, k in accuracy_ks.items():
                    if _is_bce and len(model_output.shape) > 1:
                        # Mean per-attribute accuracy per sample, summed over batch.
                        # Dividing by counts.sum() in aggregation gives mean attribute accuracy.
                        correct = (model_output > _threshold).eq(target.bool()).float().mean(dim=1).sum().cpu()
                    elif len(model_output.shape) == 1:
                        if k > 1:
                            raise ValueError(
                                f"Metric '{m}' (top-{k}) is not supported for binary classifiers "
                                f"(1-D output). Use 'accuracy' instead."
                            )
                        # Binary: threshold at 0
                        y_pred = (model_output > 0).long()
                        correct = y_pred.eq(target.round().long().view_as(y_pred)).sum().cpu()
                    elif k == 1:
                        y_pred = model_output.data.max(1, keepdim=True)[1]
                        correct = y_pred.eq(target.data.view_as(y_pred)).long().cpu().sum()
                    else:
                        top_k = model_output.topk(k, dim=1).indices  # (B, k)
                        correct = (top_k == target.unsqueeze(1)).any(dim=1).long().cpu().sum()
                    metric_data[m]["correct"].append(correct)

                if "character_accuracy" in metrics_set:
                    pred = model_output.argmax(dim=1)             # (B, seq_len)
                    metric_data["character_accuracy"]["correct_chars"].append(
                        pred.eq(target).long().cpu().sum())
                    metric_data["character_accuracy"]["counts"].append(target.numel())

                if "pixel_accuracy" in metrics_set:
                    pred = model_output.argmax(dim=1)             # (B, H, W)
                    ignore = getattr(self.loss_func, "ignore_index", -100)
                    valid = target != ignore
                    metric_data["pixel_accuracy"]["correct_pixels"].append(
                        pred[valid].eq(target[valid]).long().cpu().sum())
                    metric_data["pixel_accuracy"]["counts"].append(valid.sum().item())

                if need_class_stats:
                    if len(model_output.shape) == 1:
                        pred = (model_output > 0).long()
                        num_classes = 2
                    else:
                        pred = model_output.argmax(dim=1)
                        num_classes = model_output.shape[1]
                    pred_oh   = nn.functional.one_hot(pred,          num_classes).float()  # (B, C)
                    target_oh = nn.functional.one_hot(target.long(),  num_classes).float()  # (B, C)
                    batch_tp = (pred_oh * target_oh).sum(0).cpu()
                    batch_fp = (pred_oh * (1 - target_oh)).sum(0).cpu()
                    batch_fn = ((1 - pred_oh) * target_oh).sum(0).cpu()
                    if class_stats["tp"] is None:
                        class_stats["tp"], class_stats["fp"], class_stats["fn"] = batch_tp, batch_fp, batch_fn
                    else:
                        class_stats["tp"] += batch_tp
                        class_stats["fp"] += batch_fp
                        class_stats["fn"] += batch_fn

        # Aggregate
        counts = torch.tensor(loss["counts"])
        losses = torch.tensor(loss["batch_loss"])
        results: dict[str, Any] = {
            "loss": (torch.dot(losses, counts.to(losses.dtype)) / counts.sum()).item()
        }

        for m in accuracy_ks:
            results[m] = (sum(metric_data[m]["correct"]) / counts.sum()).item()

        if "character_accuracy" in metrics_set:
            total_chars = sum(metric_data["character_accuracy"]["counts"])
            results["character_accuracy"] = (
                sum(metric_data["character_accuracy"]["correct_chars"]) / total_chars
            ).item()

        if "pixel_accuracy" in metrics_set:
            total_pixels = sum(metric_data["pixel_accuracy"]["counts"])
            results["pixel_accuracy"] = (
                sum(metric_data["pixel_accuracy"]["correct_pixels"]) / total_pixels
            ).item()

        if need_class_stats:
            tp, fp, fn = class_stats["tp"], class_stats["fp"], class_stats["fn"]
            if "recall" in metrics_set:
                results["recall"] = (tp / (tp + fn).clamp(min=1e-8)).mean().item()
            if "f1" in metrics_set:
                results["f1"] = (2 * tp / (2 * tp + fp + fn).clamp(min=1e-8)).mean().item()

        return results

    def evaluate_accuracy(self,
                          dataset: Dataset | Agent,
                          torch_model: nn.Module = None,
                          batch_size: int = None,
                          device: torch.device = None) -> Tuple[float, float]:
        r = self.evaluate(dataset, "accuracy",
                          torch_model=torch_model, batch_size=batch_size, device=device)
        return r["accuracy"], r["loss"]

    def evaluate_loss(self,
                      dataset: Dataset | Agent,
                      torch_model: nn.Module = None,
                      batch_size: int = None,
                      device: torch.device = None) -> float:
        return self.evaluate(dataset, "loss",
                             torch_model=torch_model, batch_size=batch_size, device=device)["loss"]

    def export_config(self, d:Optional[dict] = None) -> dict:
        d = super().export_config(d)

        d["algorithm"] = "FedAvg"

        # Export about batch size and similar
        if self.batch_size is not None:
            d["batch size"] = self.batch_size
        if self.num_epochs is not None:
            d["local epochs"] = self.num_epochs
        if self.num_steps is not None:
            d["local gd steps"] = self.num_steps
        d["reset optimizer state"] = self.reset_optimizer_state

        # Export loss function        
        if isinstance(self.loss_func,nn.CrossEntropyLoss):
            d["loss func"] = "cross-entropy"
        elif isinstance(self.loss_func,nn.BCELoss):
            d["loss func"] = "binary-cross-entropy"
        elif isinstance(self.loss_func,nn.BCEWithLogitsLoss):
            d["loss func"] = "binary-cross-entropy-w-logits"
        elif isinstance(self.loss_func,nn.MSELoss):
            d["loss func"] = "MSE"
        #elif isinstance(self.loss_func,LogisticRegression):
        #    d["loss func"] = "logistic regression"
        else:
            raise Exception(f"Export config encountered unknown loss function: {type(self.loss_func)}")
        return d