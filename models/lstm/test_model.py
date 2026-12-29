
import sys
from pathlib import Path
import torch

# Add project root to Python import path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.lstm.model import MedicalLSTM
from models.rnn.data_utils import prepare_data


def test_lstm():

    vocab, train_loader, val_loader, test_loader = prepare_data()

    model = MedicalLSTM(
        vocab_size=len(vocab),
        embedding_dim=128,
        hidden_size=128,
        num_classes=7
    )

    inputs, labels = next(iter(train_loader))

    outputs = model(inputs)

    print("INPUT SHAPE:", inputs.shape)
    print("OUTPUT SHAPE:", outputs.shape)

    assert outputs.shape == (inputs.size(0), 7)
    assert torch.isfinite(outputs).all()

    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(outputs, labels)

    assert torch.isfinite(loss)

    print("Initial loss:", loss.item())
    print("\nLSTM ARCHITECTURE TEST PASSED!")


if __name__ == "__main__":
    test_lstm()
