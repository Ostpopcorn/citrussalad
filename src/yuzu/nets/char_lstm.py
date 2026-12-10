from torch import nn


class CharLSTM(nn.Module):
    """Character-level LSTM language model.

    Takes a batch of integer sequences and predicts the next character at
    every position. Output shape is ``(B, vocab_size, seq_len)`` so that
    ``nn.CrossEntropyLoss`` can be applied directly against a target of
    shape ``(B, seq_len)``.

    Args:
        vocab_size: Number of distinct characters in the vocabulary.
        embed_dim: Dimension of the character embedding.
        hidden_dim: Number of LSTM hidden units per layer.
        num_layers: Number of stacked LSTM layers.
    """

    network_name = "char_lstm"

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 8,
        hidden_dim: int = 256,
        num_layers: int = 2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers=num_layers, batch_first=True
        )
        self.head = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        # x: (B, seq_len)  — long tensor of character indices
        x = self.embedding(x)       # (B, seq_len, embed_dim)
        x, _ = self.lstm(x)         # (B, seq_len, hidden_dim)
        x = self.head(x)            # (B, seq_len, vocab_size)
        return x.permute(0, 2, 1)   # (B, vocab_size, seq_len) for CrossEntropyLoss
