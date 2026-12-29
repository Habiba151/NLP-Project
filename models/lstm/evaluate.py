
import sys
import torch
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.lstm.model import MedicalLSTM
from models.rnn.data_utils import prepare_data, LABELS

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = ROOT / "outputs" / "lstm"
CHECKPOINT_PATH = OUTPUT_DIR / "best_model.pt"


def main():

    vocab, _, _, test_loader = prepare_data()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model = MedicalLSTM(
        vocab_size=len(vocab),
        embedding_dim=checkpoint["embedding_dim"],
        hidden_size=checkpoint["hidden_size"],
        num_classes=len(LABELS)
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(DEVICE)

            outputs = model(inputs)
            predictions = outputs.argmax(dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    accuracy = accuracy_score(all_labels, all_predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=list(range(len(LABELS))),
        average="macro",
        zero_division=0
    )

    print("\nFINAL LSTM TEST RESULTS")
    print("=" * 45)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall: {recall:.4f}")
    print(f"Macro F1: {f1:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(LABELS))),
        target_names=LABELS,
        zero_division=0
    ))

    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(LABELS)))
    )

    pd.DataFrame(
        cm,
        index=LABELS,
        columns=LABELS
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    pd.DataFrame([{
        "model": "LSTM",
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1
    }]).to_csv(
        OUTPUT_DIR / "results.csv",
        index=False
    )

    print("\nLSTM results saved successfully!")


if __name__ == "__main__":
    main()
