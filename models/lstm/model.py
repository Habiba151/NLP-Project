
import torch
import torch.nn as nn


class MedicalLSTM(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_size=128,
        num_classes=7,
        dropout=0.3
    ):
        super(MedicalLSTM, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):

        embedded = self.embedding(x)

        output, (hidden, cell) = self.lstm(embedded)

        lengths = (x != 0).sum(dim=1).clamp(min=1)

        batch_indices = torch.arange(
            x.size(0),
            device=x.device
        )

        last_output = output[
            batch_indices,
            lengths - 1
        ]

        last_output = self.dropout(last_output)

        logits = self.fc(last_output)

        return logits
