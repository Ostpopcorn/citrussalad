import random
import re
from pathlib import Path
from urllib.request import urlretrieve

import torch
from torch.utils.data import Dataset

from .base_sampler import LanguageModelSampler


# Labels from the play text that are not characters
_SKIP_NAMES = {
    "ACT", "SCENE", "PROLOGUE", "EPILOGUE", "INDUCTION", "FINIS",
    "DRAMATIS PERSONAE", "PERSONS REPRESENTED",
    "THE PROLOGUE", "THE EPILOGUE", "THE ARGUMENT",
}

# A speaker header is an unindented all-caps name ending in a period, alone on
# its line: "HAMLET.", "LADY MACBETH.", "VARRO’S SERVANT.", "PRINCE & POINS."
_SPEAKER_RE = re.compile(r"^([A-Z][A-Z’'\-,&. ]*[A-Z])\.\s*$")
# Headings that end the current speech
_HEADING_RE = re.compile(r"^(ACT|SCENE|PROLOGUE|EPILOGUE|INDUCTION)\b")
# Unbracketed stage directions, e.g. "Enter Hamlet." or "Danish march. Enter King, Queen"
_DIRECTION_RE = re.compile(
    r"^(Enter|Re-enter|Exit|Exeunt|Flourish|Alarums?|Sennet)\b|\.\s+_?(Enter|Re-enter)\s+[A-Z]")
# Inline stage directions, e.g. "Pardon, my lord [_kneeling_], for me". Applied to
# the joined speech, since some open at the end of one line and close on the next.
_INLINE_DIRECTION_RE = re.compile(r"\s*\[[^\[\]]{0,200}\]")


class _CharSequenceDataset(Dataset):
    """Dataset of (input, target) character-index sequence pairs."""

    def __init__(self, sequences: list[tuple[torch.Tensor, torch.Tensor]]):
        self._sequences = sequences

    def __len__(self):
        return len(self._sequences)

    def __getitem__(self, idx):
        return self._sequences[idx]


class Shakespeare(LanguageModelSampler):
    """Character-level language model dataset from the Complete Works of Shakespeare.

    In the non-IID setting each federated agent corresponds to one Shakespeare
    character, i.e. one role in one play (as in LEAF; KING in Hamlet and KING in
    Lear are different agents). Characters are selected by descending text volume so each agent
    has a meaningful amount of data. In the IID setting the training sequences
    of the same characters are pooled, shuffled and split evenly across agents;
    the test set is identical in both settings.

    Items are (input, target) pairs of long tensors of length ``seq_len``, where
    ``target[t] = input[t + 1]`` (next-character prediction). The output of a
    paired model should therefore be ``(B, vocab_size, seq_len)`` so that
    ``nn.CrossEntropyLoss`` can be applied directly.

    Args:
        number_of_agents: Number of federated agents (Shakespeare characters to use).
        non_iid: True = one character per agent, False = pooled and split evenly.
        seq_len: Length of each character sequence.
        min_samples: Minimum number of sequences a character must have to be eligible.
        train_fraction: Fraction of each character's sequences used for training;
            the remainder forms the global test set.
        data_path: Directory where the raw text is stored / downloaded.
        download: Auto-download from Project Gutenberg if the file is absent.
        load: Read the data now. With False only the settings are kept, and the
            data is read by load() or when first used.
    """

    _URL = "https://www.gutenberg.org/files/100/100-0.txt"
    _FILENAME = "shakespeare.txt"
    # The characters of every parsed role, used or not; checked when the text is read.
    _VOCAB_SIZE = 96

    def __init__(
        self,
        number_of_agents: int,
        non_iid: bool = True,
        seq_len: int = 80,
        min_samples: int = 5,
        train_fraction: float = 0.8,
        *,
        data_path: str = "./data/shakespeare/",
        download: bool = True,
        load: bool = True,
    ) -> None:
        super().__init__(number_of_agents)
        self.iid = not non_iid
        self._seq_len = seq_len
        self._min_samples = min_samples
        self._train_fraction = train_fraction
        self._data_path = Path(data_path)
        self._download_missing = download
        if load:
            self.load()

    def _load(self) -> None:
        self._data_path.mkdir(parents=True, exist_ok=True)
        file_path = self._data_path / self._FILENAME

        if not file_path.exists():
            if not self._download_missing:
                raise RuntimeError(
                    f"Shakespeare data not found at {file_path}. Set download=True."
                )
            self._download(file_path)

        text = file_path.read_text(encoding="utf-8", errors="replace")
        char_texts = _parse(text)
        self._vocab, self._char_to_idx = _build_vocab(char_texts)
        self._check("vocab size", self._VOCAB_SIZE, len(self._vocab))
        self._train_datasets, self._test_dataset = self._build_datasets(char_texts)

    # ── download ──────────────────────────────────────────────────────────────

    def _download(self, dest: Path) -> None:
        from tqdm import tqdm

        class _Progress(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)

        with _Progress(unit="B", unit_scale=True, desc="Downloading Shakespeare") as t:
            urlretrieve(self._URL, filename=dest, reporthook=t.update_to)

    # ── dataset construction ───────────────────────────────────────────────────

    def _encode(self, text: str) -> list[int]:
        return [self._char_to_idx.get(c, 0) for c in text]

    def _make_sequences(self, text: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
        indices = self._encode(text)
        seqs = []
        for i in range(0, len(indices) - self._seq_len, self._seq_len):
            inp = torch.tensor(indices[i     : i + self._seq_len],     dtype=torch.long)
            tgt = torch.tensor(indices[i + 1 : i + self._seq_len + 1], dtype=torch.long)
            seqs.append((inp, tgt))
        return seqs

    def _build_datasets(
        self, char_texts: dict[str, str]
    ) -> tuple[list[_CharSequenceDataset], _CharSequenceDataset]:
        # Sort characters by text volume, pick top number_of_agents
        ranked = sorted(char_texts.items(), key=lambda kv: -len(kv[1]))
        eligible = [
            (name, text)
            for name, text in ranked
            if len(self._make_sequences(text)) >= self._min_samples
        ]

        if len(eligible) < self.number_of_agents:
            raise ValueError(
                f"Only {len(eligible)} characters have >= {self._min_samples} sequences, "
                f"but number_of_agents={self.number_of_agents}."
            )

        selected = eligible[: self.number_of_agents]
        train_datasets: list[_CharSequenceDataset] = []
        test_seqs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for _name, text in selected:
            seqs = self._make_sequences(text)
            n_train = max(1, int(len(seqs) * self._train_fraction))
            train_datasets.append(_CharSequenceDataset(seqs[:n_train]))
            test_seqs.extend(seqs[n_train:])

        if self.iid:
            pooled = [seq for ds in train_datasets for seq in ds._sequences]
            random.shuffle(pooled)
            per_agent = len(pooled) // self.number_of_agents
            train_datasets = [
                _CharSequenceDataset(pooled[i * per_agent : (i + 1) * per_agent])
                for i in range(self.number_of_agents)
            ]

        random.shuffle(train_datasets)
        return train_datasets, _CharSequenceDataset(test_seqs)

    # ── Sampler interface ──────────────────────────────────────────────────────

    def get_train_datasets(self) -> list[_CharSequenceDataset]:
        self.load()
        return self._train_datasets

    def get_test_dataset(self) -> _CharSequenceDataset:
        self.load()
        return self._test_dataset

    @property
    def vocab_size(self) -> int:
        return self._VOCAB_SIZE

    @property
    def sequence_length(self) -> int:
        return self._seq_len

    def export_config(self) -> dict:
        d = super().export_config()
        d["dataset"] = "shakespeare"
        d["iid"] = self.iid
        d["seq_len"] = self._seq_len
        d["train_fraction"] = self._train_fraction
        return d


# ── text processing helpers ────────────────────────────────────────────────────

def _titles(lines: list[str]) -> set[str]:
    """Titles of the works, read from the indented list under the first "Contents"."""
    titles: set[str] = set()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "Contents")
    except StopIteration:
        return titles
    for line in lines[start + 1:]:
        if line.strip():
            titles.add(line.strip())
        elif titles:
            break
    return titles


def _parse(text: str) -> dict[str, str]:
    """Extract per-role dialogue from the Gutenberg Complete Works text (ebook 100).

    Each work starts at an unindented line holding one of the titles in the
    contents list. A speech starts at an unindented all-caps name on its own line,
    e.g. ``HAMLET.``, and runs until the next speaker, heading or work. Stage
    directions are dropped. Keys are ``"<work title>/<name>"``, so roles that share
    a name in different plays (KING, CLOWN, ...) are separate users, as in LEAF.
    """
    lines = text.splitlines()
    start = next((i + 1 for i, line in enumerate(lines) if line.startswith("*** START OF")), 0)
    end = next((i for i, line in enumerate(lines) if line.startswith("*** END OF")), len(lines))
    lines = lines[start:end]
    titles = _titles(lines)

    char_texts: dict[str, list[str]] = {}
    work: str | None = None
    current: str | None = None
    in_direction = False

    for line in lines:
        stripped = line.strip()

        # Multi-line bracketed stage direction
        if in_direction:
            in_direction = "]" not in stripped
            continue
        if stripped.startswith("[") and "]" not in stripped:
            in_direction = True
            continue

        if stripped in titles and not line[0].isspace():
            work, current = stripped, None
            continue

        m = _SPEAKER_RE.match(line)
        if m:
            name = m.group(1)
            if work is None or name in _SKIP_NAMES or _HEADING_RE.match(name):
                current = None
                continue
            current = f"{work}/{name}"
            char_texts.setdefault(current, [])
            continue

        if _HEADING_RE.match(line):
            current = None
            continue

        if current is None or not stripped or _DIRECTION_RE.search(stripped):
            continue
        char_texts[current].append(stripped)

    joined = {name: _INLINE_DIRECTION_RE.sub("", " ".join(parts)).strip()
              for name, parts in char_texts.items()}
    return {name: text for name, text in joined.items() if text}


def _build_vocab(
    char_texts: dict[str, str],
) -> tuple[list[str], dict[str, int]]:
    all_text = "".join(char_texts.values())
    vocab = sorted(set(all_text))
    char_to_idx = {c: i for i, c in enumerate(vocab)}
    return vocab, char_to_idx