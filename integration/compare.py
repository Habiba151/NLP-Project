import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from models.rnn.data_utils import ROOT, LABELS, load_data
from .pipeline import available, load_model, predict


def evaluate(name, truth, predictions):
    ids = range(len(LABELS))
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predictions, labels=ids, average="macro", zero_division=0)
    return dict(model=name, accuracy=accuracy_score(truth, predictions),
                precision_macro=precision, recall_macro=recall, f1_macro=f1)


def main():
    torch.set_num_threads(3)
    data = load_data()
    test = data[data.split == "test"].reset_index(drop=True)
    out = ROOT / "outputs" / "comparison"
    if "gru" not in available():
        print("GRU pending: missing model or checkpoint. Comparing four models.")
    results = []
    for name in available():
        model = load_model(name, data)
        row = evaluate(name, test.label, predict(model, test))
        results.append(row)
        print(name, len(test), row, flush=True)
    scores = pd.DataFrame(results).sort_values("f1_macro", ascending=False)
    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "results.csv", index=False)


if __name__ == "__main__":
    main()
