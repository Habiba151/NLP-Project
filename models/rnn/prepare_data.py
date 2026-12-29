
import re
import pandas as pd
from pathlib import Path
from collections import Counter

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

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


# Same tokenizer used by Mirelle
def tokenize(text):
    text = re.sub(
        r"\d+(\.\d+)?",
        " <num> ",
        str(text).lower()
    )

    return re.findall(r"<num>|[a-z]+", text)


def main():

    df = pd.read_csv(DATA_PATH)

    # Remove missing and empty sentences for model preparation.
    # This does not modify Mirelle's original CSV.
    df = df.dropna(subset=["text"]).copy()

    df["tokens"] = df["text"].apply(tokenize)

    # Remove rows that produce no tokens
    df = df[df["tokens"].apply(len) > 0].copy()

    print("=" * 50)
    print("TOKENIZATION INSPECTION")
    print("=" * 50)

    # Display actual tokenized sentences
    for _, row in df.head(10).iterrows():

        print("\nOriginal:")
        print(row["text"])

        print("\nTokens:")
        print(row["tokens"])

        print("Label:", LABELS[int(row["label"])])

    # Build vocabulary using TRAINING DATA ONLY
    train_df = df[df["split"] == "train"]

    word_counts = Counter()

    for tokens in train_df["tokens"]:
        word_counts.update(tokens)

    vocabulary = {
        PAD_TOKEN: 0,
        UNK_TOKEN: 1
    }

    for word in word_counts:
        vocabulary[word] = len(vocabulary)

    print("\n" + "=" * 50)
    print("VOCABULARY INFORMATION")
    print("=" * 50)

    print("Vocabulary size:", len(vocabulary))
    print("Unique training words:", len(word_counts))

    print("\nMost common words:")

    for word, count in word_counts.most_common(20):
        print(word, ":", count)

    print("\nSpecial tokens:")
    print("PAD:", vocabulary[PAD_TOKEN])
    print("UNK:", vocabulary[UNK_TOKEN])

    print("\nPreparation completed!")


if __name__ == "__main__":
    main()
