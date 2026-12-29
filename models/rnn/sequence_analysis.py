
import re
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "sentences.csv"


def tokenize(text):
    text = re.sub(
        r"\d+(\.\d+)?",
        " <num> ",
        str(text).lower()
    )
    return re.findall(r"<num>|[a-z]+", text)


def main():

    df = pd.read_csv(DATA_PATH)

    df = df.dropna(subset=["text"]).copy()

    df["tokens"] = df["text"].apply(tokenize)

    df = df[df["tokens"].apply(len) > 0]

    train_df = df[df["split"] == "train"].copy()

    train_df["length"] = train_df["tokens"].apply(len)

    print("=" * 50)
    print("SEQUENCE LENGTH ANALYSIS")
    print("=" * 50)

    print("\nTraining sentence length statistics:")

    print(train_df["length"].describe())

    print("\nPercentiles:")

    for percentile in [50, 75, 90, 95, 99, 100]:

        value = np.percentile(
            train_df["length"],
            percentile
        )

        print(f"{percentile}%: {value:.0f} tokens")

    print("\nPercentage of sentences retained:")

    for max_length in [32, 48, 64, 96, 128]:

        retained = (
            train_df["length"] <= max_length
        ).mean() * 100

        print(
            f"Max length {max_length}: "
            f"{retained:.2f}%"
        )


if __name__ == "__main__":
    main()
