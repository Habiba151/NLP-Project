import numpy as np
from models.rnn.data_utils import LABELS, tokenize


class SectionHMM:
    def __init__(self, alpha=0.1, use_transitions=True):
        self.alpha, self.use_transitions = alpha, use_transitions

    def fit(self, df):
        k = len(LABELS)
        self.vocab = {}
        for text in df.text:
            for w in tokenize(text):
                self.vocab.setdefault(w, len(self.vocab))
        emit = np.full((k, len(self.vocab)), self.alpha)
        start, trans = np.ones(k), np.ones((k, k))
        for _, doc in df.sort_values("position").groupby("doc_id"):
            labels = doc.label.tolist()
            start[labels[0]] += 1
            for i, j in zip(labels, labels[1:]):
                trans[i, j] += 1
            for text, y in zip(doc.text, labels):
                for w in tokenize(text):
                    emit[y, self.vocab[w]] += 1
        self.log_start = np.log(start / start.sum())
        self.log_trans = np.log(trans / trans.sum(1, keepdims=True))
        self.log_emit = np.log(emit / emit.sum(1, keepdims=True))
        if not self.use_transitions:
            self.log_start, self.log_trans = np.zeros(k), np.zeros((k, k))
        return self

    def viterbi(self, sentences):
        if not sentences:
            return []
        obs = np.array([
            self.log_emit[:, [self.vocab[w] for w in tokenize(s) if w in self.vocab]].sum(1)
            for s in sentences])
        score, back = self.log_start + obs[0], []
        for o in obs[1:]:
            cand = score[:, None] + self.log_trans
            back.append(cand.argmax(0))
            score = cand.max(0) + o
        path = [int(score.argmax())]
        for pointers in reversed(back):
            path.append(int(pointers[path[-1]]))
        return path[::-1]

    def predict(self, df):
        preds = np.zeros(len(df), dtype=int)
        for _, doc in df.reset_index(drop=True).sort_values("position").groupby("doc_id"):
            preds[doc.index] = self.viterbi(doc.text.tolist())
        return preds
