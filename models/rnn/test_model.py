
import torch

from model import MedicalRNN
from data_utils import prepare_data


def test_rnn():

    vocab, train_loader, val_loader, test_loader = prepare_data()

    model = MedicalRNN(
        vocab_size=len(vocab),
        embedding_dim=128,
        hidden_size=128,
        num_classes=7
    )

    # Get one batch
    inputs, labels = next(iter(train_loader))

    # Forward pass
    outputs = model(inputs)

    print("INPUT SHAPE:", inputs.shape)
    print("LABEL SHAPE:", labels.shape)
    print("OUTPUT SHAPE:", outputs.shape)

    # Check output dimensions
    assert outputs.shape == (inputs.size(0), 7)

    # Check that outputs contain valid numbers
    assert torch.isfinite(outputs).all()

    # Test loss calculation
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(outputs, labels)

    assert torch.isfinite(loss)

    print("\nRNN ARCHITECTURE TEST PASSED!")
    print("Initial loss:", loss.item())


if __name__ == "__main__":
    test_rnn()
