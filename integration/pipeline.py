from importlib import import_module
import pandas as pd
import torch

from models.rnn.data_utils import LABELS, ROOT, MAX_LEN, encode, tokenize, load_data
from models.rnn.model import MedicalRNN
from models.lstm.model import MedicalLSTM
from models.transformer.model import MedicalTransformer
from .extraction import split_sentences, extract
from .hmm import SectionHMM

MODELS = ("hmm", "rnn", "lstm", "gru", "transformer")


def available():
    return [name for name in MODELS if name != "gru" or (
        (ROOT / "models/gru/model.py").is_file() and
        (ROOT / "outputs/gru/best_model.pt").is_file()
    )]


def load_model(name, data):
    if name == "hmm":
        return SectionHMM(alpha=0.1).fit(data[data.split == "train"])

    classes = {"rnn": MedicalRNN, "lstm": MedicalLSTM, "transformer": MedicalTransformer}
    if name == "gru":
        classes[name] = import_module("models.gru.model").MedicalGRU
    path = ROOT / "outputs" / name / "best_model.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if list(state["labels"]) != LABELS or state.get("max_length", MAX_LEN) != MAX_LEN:
        raise ValueError(f"Incompatible label order or sequence length in {path}")
    vocab = state["vocab"]
    if name == "transformer":
        config = state["config"]
    else:
        config = dict(embedding_dim=state["embedding_dim"], hidden_size=state["hidden_size"])
    model = classes[name](vocab_size=len(vocab), **config)
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), vocab


@torch.inference_mode()
def predict(model, frame):
    if isinstance(model, SectionHMM):
        return model.predict(frame).tolist()
    network, vocab = model
    predictions = []
    for start in range(0, len(frame), 128):
        sentences = frame.text.iloc[start:start + 128]
        inputs = torch.tensor([encode(tokenize(s), vocab) for s in sentences])
        predictions.extend(network(inputs).argmax(1).tolist())
    return predictions


def structure(text, model):
    sentences = [s for s in split_sentences(text) if tokenize(s)]
    frame = pd.DataFrame(dict(doc_id=[0] * len(sentences),
                              position=range(len(sentences)), text=sentences))
    record = extract(text)
    record["sections"] = {name: [] for name in LABELS}
    for sentence, label in zip(sentences, predict(model, frame), strict=True):
        record["sections"][LABELS[label]].append(sentence)
    return record


if __name__ == "__main__":
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(description="Read a medical note from standard input")
    parser.add_argument("model", choices=available())
    args = parser.parse_args()
    model = load_model(args.model, load_data())
    print(json.dumps(structure(sys.stdin.read(), model), indent=2))
