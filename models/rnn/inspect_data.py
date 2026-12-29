
from pathlib import Path
import pandas as pd

# Project root
ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "sentences.csv"

LABELS = [
    "history",
    "medications",
    "allergies",
    "examination",
    "procedure",
    "assessment",
    "plan"
]


def main():

    print("=" * 55)
    print("DATASET INSPECTION")
    print("=" * 55)

    df = pd.read_csv(DATA_PATH)

    print("\n1. Dataset shape:")
    print(df.shape)

    print("\n2. Columns:")
    print(df.columns.tolist())

    print("\n3. Missing values:")
    print(df.isnull().sum())

    print("\n4. Dataset splits:")
    print(df["split"].value_counts())

    print("\n5. Label distribution:")

    for label_id, label_name in enumerate(LABELS):
        count = (df["label"] == label_id).sum()
        print(f"{label_id}: {label_name}: {count}")

    print("\n6. Actual examples:")

    for _, row in df.dropna(subset=["text"]).head(5).iterrows():
        print("\nSentence:", row["text"])
        print("Label:", LABELS[int(row["label"])])

    print("\n7. Document leakage check:")

    splits = {
        name: set(df.loc[df["split"] == name, "doc_id"])
        for name in ["train", "val", "test"]
    }

    for first, second in [
        ("train", "val"),
        ("train", "test"),
        ("val", "test")
    ]:
        overlap = splits[first] & splits[second]
        print(f"{first} vs {second}: {len(overlap)} overlapping documents")

    print("\nInspection completed!")


if __name__ == "__main__":
    main()
