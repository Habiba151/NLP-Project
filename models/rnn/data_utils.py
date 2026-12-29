
import re
import pandas as pd
import torch
from pathlib import Path
from collections import Counter
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "processed" / "sentences.csv"

MAX_LEN = 48
BATCH_SIZE = 64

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


def tokenize(text):
    text = re.sub(r"\d+(\.\d+)?", " <num> ", str(text).lower())
    return re.findall(r"<num>|[a-z]+", text)


def load_data():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["text"]).copy()
    df["tokens"] = df["text"].apply(tokenize)
    df = df[df["tokens"].apply(len) > 0].copy()
    return df


def build_vocabulary(train_df):
    counts = Counter()

    for tokens in train_df["tokens"]:
        counts.update(tokens)

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}

    for word in counts:
        vocab[word] = len(vocab)

    return vocab


def encode(tokens, vocab):
    ids = [
        vocab.get(token, vocab[UNK_TOKEN])
        for token in tokens
    ]

    ids = ids[:MAX_LEN]

    ids += [vocab[PAD_TOKEN]] * (MAX_LEN - len(ids))

    return ids


class MedicalDataset(Dataset):

    def __init__(self, df, vocab):
        self.sequences = [
            encode(tokens, vocab)
            for tokens in df["tokens"]
        ]

        self.labels = df["label"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (
            torch.tensor(self.sequences[index], dtype=torch.long),
            torch.tensor(self.labels[index], dtype=torch.long)
        )


def prepare_data():

    df = load_data()

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    vocab = build_vocabulary(train_df)

    train_dataset = MedicalDataset(train_df, vocab)
    val_dataset = MedicalDataset(val_df, vocab)
    test_dataset = MedicalDataset(test_df, vocab)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE
    )

    return vocab, train_loader, val_loader, test_loader


if __name__ == "__main__":

    vocab, train_loader, val_loader, test_loader = prepare_data()

    x, y = next(iter(train_loader))

    print("Vocabulary size:", len(vocab))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))
    print("Input shape:", x.shape)
    print("Label shape:", y.shape)
    print("Sample labels:", y[:10].tolist())
