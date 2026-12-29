
import torch
import torch.nn as nn


class MedicalRNN(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_size=128,
        num_classes=7,
        dropout=0.3
    ):
        super(MedicalRNN, self).__init__()

        # Convert word IDs into embedding vectors
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=0
        )

        # Basic vanilla RNN
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            nonlinearity="tanh"
        )

        # Prevent overfitting
        self.dropout = nn.Dropout(dropout)

        # Seven classification outputs
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):

        # x shape: (batch_size, sequence_length)
        embedded = self.embedding(x)

        # embedded shape:
        # (batch_size, sequence_length, embedding_dim)

        output, hidden = self.rnn(embedded)

        # Find the final real token in each padded sequence
        lengths = (x != 0).sum(dim=1).clamp(min=1)

        batch_indices = torch.arange(x.size(0), device=x.device)

        last_output = output[
            batch_indices,
            lengths - 1
        ]

        last_output = self.dropout(last_output)

        logits = self.fc(last_output)

        return logits
