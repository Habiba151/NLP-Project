import unittest
import torch
from integration.pipeline import available, load_model, structure, predict
from integration.compare import evaluate
from models.rnn.data_utils import LABELS, load_data


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.data = load_data()

    def test_document_split(self):
        self.assertEqual(self.data.groupby("doc_id").split.nunique().max(), 1)

    def test_note_and_evaluation(self):
        note = "A 45-year-old male denies diabetes. Blood pressure 130/85. Follow up tomorrow."
        sample = self.data[self.data.split == "test"].head(32)
        self.assertTrue({"rnn", "lstm", "hmm", "transformer"} <= set(available()))
        for name in available():
            with self.subTest(model=name):
                model = load_model(name, self.data)
                result = structure(note, model)
                self.assertEqual(result["age"], 45)
                self.assertEqual(result["condition_signals"]["diabetes"], "absent")
                self.assertEqual(result["vitals"]["blood_pressure"], "130/85")
                self.assertEqual(list(result["sections"]), LABELS)
                self.assertCountEqual(sum(result["sections"].values(), []),
                                      [s + "." for s in note[:-1].split(". ")])
                self.assertFalse(any(structure("", model)["sections"].values()))
                predictions = predict(model, sample)
                scores = evaluate(name, sample.label, predictions)
                self.assertEqual(scores["model"], name)
                correct = sum(a == b for a, b in zip(sample.label, predictions, strict=True))
                self.assertAlmostEqual(scores["accuracy"], correct / len(sample))
                self.assertTrue(0 <= scores["f1_macro"] <= 1)

    @unittest.skipUnless("gru" in available(), "GRU model or checkpoint unavailable")
    def test_gru_checkpoint(self):
        model = load_model("gru", self.data)
        self.assertIn(predict(model, self.data.head(1))[0], range(7))
