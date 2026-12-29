import pandas as pd
import torch
from sklearn.metrics import f1_score
from models.rnn.data_utils import ROOT, LABELS, prepare_data
from .model import MedicalTransformer

OUT = ROOT / "outputs" / "transformer"


def batches(dataset):
    # Group similar lengths so attention spends less time on padding.
    x = torch.tensor(dataset.sequences)
    y = torch.tensor(dataset.labels)
    lengths = x.ne(0).sum(1)
    return [(x[idx, :lengths[idx].max()], y[idx])
            for idx in lengths.argsort().split(128)]


@torch.no_grad()
def validate(model, validation):
    model.eval()
    truth, predictions = [], []
    for x, y in validation:
        truth.extend(y.tolist())
        predictions.extend(model(x).argmax(1).tolist())
    return f1_score(truth, predictions, average="macro", labels=range(7), zero_division=0)


def train(vocab, training, validation, config, lr, epochs=5):
    torch.manual_seed(42)
    model = MedicalTransformer(len(vocab), **config)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.CrossEntropyLoss()
    best = -1
    for epoch in range(1, epochs + 1):
        model.train()
        for index in torch.randperm(len(training)):
            x, y = training[index]
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        score = validate(model, validation)
        print(config, lr, epoch, score, flush=True)
        if score > best:
            best = score
            checkpoint = dict(model_state_dict={k: v.clone() for k, v in model.state_dict().items()},
                              config=config, vocab=vocab, labels=LABELS, epoch=epoch,
                              learning_rate=lr, validation_macro_f1=float(score))
    return checkpoint


def main():
    torch.set_num_threads(3)
    OUT.mkdir(parents=True, exist_ok=True)
    vocab, train_loader, val_loader, _ = prepare_data()
    training = batches(train_loader.dataset)
    validation = batches(val_loader.dataset)
    results = []
    best = -1
    for heads, lr in [(2, 0.003), (4, 0.005)]:
        config = dict(width=32, heads=heads, dropout=0.1)
        checkpoint = train(vocab, training, validation, config, lr)
        score = checkpoint["validation_macro_f1"]
        results.append(dict(**config, learning_rate=lr, epoch=checkpoint["epoch"],
                            validation_macro_f1=score))
        if score > best:
            torch.save(checkpoint, OUT / "best_model.pt")
            best = score
    pd.DataFrame(results).to_csv(OUT / "tuning.csv", index=False)


if __name__ == "__main__":
    main()
