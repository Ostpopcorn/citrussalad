import pytest
import torch

from yuzu.sampler.shakespeare import _parse, _build_vocab


# ── Preprocessing unit tests (no data file needed) ────────────────────────────

# Same layout as Project Gutenberg ebook 100 (data/shakespeare/shakespeare.txt)
_SAMPLE_TEXT = """\
Licence text before the start marker.
*** START OF THE PROJECT GUTENBERG EBOOK 100 ***

The Complete Works of William Shakespeare

                    Contents

    THE SONNETS
    THE TRAGEDY OF HAMLET, PRINCE OF DENMARK
    THE TRAGEDY OF KING LEAR



THE SONNETS

                    1

From fairest creatures we desire increase,



THE TRAGEDY OF HAMLET, PRINCE OF DENMARK

Dramatis Personæ

HAMLET, Prince of Denmark
The KING

ACT I

SCENE I. Elsinore. A platform before the Castle.

Enter Hamlet.

HAMLET.
To be, or not to be, that is the question:
Whether ’tis nobler in the mind to suffer

KING.
[_Aside._] O ’tis too true!
How smart a lash that speech doth give my conscience!

[_Exeunt King and Polonius, talking
together._]

HAMLET.
Something more. [_To the
King._] Farewell.

Danish march. A flourish. Enter King, Queen and others.

OPHELIA.
O, what a noble mind is here o’erthrown!

ACT II

SCENE I. A room.



THE TRAGEDY OF KING LEAR

ACT I

KING.
Meantime we shall express our darker purpose.

*** END OF THE PROJECT GUTENBERG EBOOK 100 ***
Licence text after the end marker.
"""

_HAMLET = "THE TRAGEDY OF HAMLET, PRINCE OF DENMARK"
_LEAR = "THE TRAGEDY OF KING LEAR"


def test_parse_extracts_known_characters():
    result = _parse(_SAMPLE_TEXT)
    assert set(result) == {f"{_HAMLET}/HAMLET", f"{_HAMLET}/KING",
                           f"{_HAMLET}/OPHELIA", f"{_LEAR}/KING"}


def test_parse_skips_act_and_scene():
    result = _parse(_SAMPLE_TEXT)
    text = " ".join(result.values())
    assert "ACT" not in text
    assert "SCENE" not in text


def test_parse_concatenates_multiline_speech():
    result = _parse(_SAMPLE_TEXT)
    # Both HAMLET speeches should be merged into one string
    assert result[f"{_HAMLET}/HAMLET"] == (
        "To be, or not to be, that is the question: "
        "Whether ’tis nobler in the mind to suffer Something more. Farewell.")


def test_parse_drops_stage_directions():
    result = _parse(_SAMPLE_TEXT)
    assert result[f"{_HAMLET}/KING"] == (
        "O ’tis too true! How smart a lash that speech doth give my conscience!")
    text = " ".join(result.values())
    for direction in ("Enter", "Exeunt", "Aside", "together", "Danish march"):
        assert direction not in text


def test_parse_separates_same_name_in_different_plays():
    result = _parse(_SAMPLE_TEXT)
    assert result[f"{_LEAR}/KING"] == "Meantime we shall express our darker purpose."


def test_parse_ignores_poems_and_licence():
    text = " ".join(_parse(_SAMPLE_TEXT).values())
    assert "fairest" not in text
    assert "Licence" not in text


def test_parse_returns_strings():
    result = _parse(_SAMPLE_TEXT)
    for name, text in result.items():
        assert isinstance(text, str), f"{name} value should be a str"
        assert len(text) > 0


def test_build_vocab_covers_all_chars():
    char_texts = {"A": "hello", "B": "world"}
    vocab, char_to_idx = _build_vocab(char_texts)
    all_chars = set("helloworld")
    assert all_chars <= set(vocab)


def test_build_vocab_mapping_consistent():
    char_texts = {"X": "abc"}
    vocab, char_to_idx = _build_vocab(char_texts)
    assert len(vocab) == len(char_to_idx)
    for i, c in enumerate(vocab):
        assert char_to_idx[c] == i


def test_build_vocab_sorted():
    char_texts = {"X": "zyxabc"}
    vocab, _ = _build_vocab(char_texts)
    assert vocab == sorted(vocab)


# ── Integration tests (require the Shakespeare data file) ─────────────────────

def test_shakespeare_agent_count(shakespeare_data):
    from yuzu.sampler import Shakespeare
    sampler = Shakespeare(number_of_agents=5, download=False)
    assert len(sampler.get_train_datasets()) == 5


def test_shakespeare_item_shapes(shakespeare_data):
    from yuzu.sampler import Shakespeare
    seq_len = 40
    sampler = Shakespeare(number_of_agents=3, seq_len=seq_len, download=False)
    inp, tgt = sampler.get_train_datasets()[0][0]
    assert inp.shape == (seq_len,)
    assert tgt.shape == (seq_len,)
    assert inp.dtype == torch.long
    assert tgt.dtype == torch.long


def test_shakespeare_target_is_shifted_input(shakespeare_data):
    from yuzu.sampler import Shakespeare
    sampler = Shakespeare(number_of_agents=3, seq_len=40, download=False)
    inp, tgt = sampler.get_train_datasets()[0][0]
    # tgt[t] should equal the character that follows inp[t] in the original text,
    # which means inp[1:] == tgt[:-1]
    assert torch.equal(inp[1:], tgt[:-1])


def test_shakespeare_vocab_size_positive(shakespeare_data):
    from yuzu.sampler import Shakespeare
    sampler = Shakespeare(number_of_agents=3, download=False)
    assert sampler.vocab_size > 0


def test_shakespeare_sequence_length_property(shakespeare_data):
    from yuzu.sampler import Shakespeare
    sampler = Shakespeare(number_of_agents=3, seq_len=60, download=False)
    assert sampler.sequence_length == 60


def test_shakespeare_test_dataset_nonempty(shakespeare_data):
    from yuzu.sampler import Shakespeare
    sampler = Shakespeare(number_of_agents=3, download=False)
    assert len(sampler.get_test_dataset()) > 0


def test_shakespeare_tokens_within_vocab(shakespeare_data):
    from yuzu.sampler import Shakespeare
    sampler = Shakespeare(number_of_agents=3, seq_len=40, download=False)
    inp, tgt = sampler.get_train_datasets()[0][0]
    assert inp.min() >= 0 and inp.max() < sampler.vocab_size
    assert tgt.min() >= 0 and tgt.max() < sampler.vocab_size


def test_shakespeare_too_many_agents_raises(shakespeare_data):
    from yuzu.sampler import Shakespeare
    with pytest.raises(ValueError, match="number_of_agents"):
        Shakespeare(number_of_agents=10_000, download=False)
