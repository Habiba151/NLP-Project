
import random
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from model import MedicalRNN
from data_utils import prepare_data, LABELS


# Reproducibility
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS = 5
LEARNING_RATE = 0.001

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ROOT / "outputs" / "rnn"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = CHECKPOINT_DIR / "best_model.pt"


def train_one_epoch(model, loader, criterion, optimizer):

    model.train()

    total_loss = 0

    for inputs, labels in loader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for inputs, labels in loader:

            inputs = inputs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            predictions = torch.argmax(outputs, dim=1)

            total_loss += loss.item()

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=list(range(len(LABELS))),
        average="macro",
        zero_division=0
    )

    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def main():

    print("Device:", DEVICE)

    vocab, train_loader, val_loader, test_loader = prepare_data()

    model = MedicalRNN(
        vocab_size=len(vocab),
        embedding_dim=128,
        hidden_size=128,
        num_classes=len(LABELS),
        dropout=0.3
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_f1 = -1.0

    print("\nStarting RNN training...\n")

    for epoch in range(EPOCHS):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_metrics = evaluate(
            model,
            val_loader,
            criterion
        )

        print(f"Epoch {epoch + 1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_metrics['loss']:.4f}")
        print(f"Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Macro Precision: {val_metrics['precision']:.4f}")
        print(f"Macro Recall: {val_metrics['recall']:.4f}")
        print(f"Macro F1: {val_metrics['f1']:.4f}")
        print("-" * 45)

        # Save the model with the best validation macro F1
        if val_metrics["f1"] > best_f1:

            best_f1 = val_metrics["f1"]

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "vocab": vocab,
                    "labels": LABELS,
                    "embedding_dim": 128,
                    "hidden_size": 128,
                    "max_length": 48,
                    "validation_macro_f1": best_f1
                },
                CHECKPOINT_PATH
            )

            print("Best model checkpoint saved!")

        print()

    print("Training completed!")
    print("Best validation macro F1:", round(best_f1, 4))
    print("Checkpoint:", CHECKPOINT_PATH)


if __name__ == "__main__":
    main()
