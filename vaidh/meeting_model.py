"""Local contextual MiniLM inference shared by training, evaluation and the UI."""

import json
from hashlib import sha256
from pathlib import Path

from vaidh.meetings import ARTIFACT_DIR, CONTEXT, LABELS, Meeting, contextual_inputs


def metrics(targets: list[int], predictions: list[int]) -> dict:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    if len(targets) != len(predictions) or not targets:
        raise ValueError('Meeting scoring requires one prediction per reference span.')
    precision, recall, f1, counts = precision_recall_fscore_support(
        targets, predictions, labels=list(range(len(LABELS))), zero_division=0)
    return {'macro_f1': float(f1.mean()), 'spans': len(targets),
            'per_class': [{'label': name, 'precision': float(precision[i]), 'recall': float(recall[i]),
                           'f1': float(f1[i]), 'support': int(counts[i])} for i, name in enumerate(LABELS)],
            'confusion_matrix': confusion_matrix(targets, predictions, labels=list(range(len(LABELS)))).tolist()}


def tokenize(tokenizer, meetings: list[Meeting], context=None):
    pairs = [pair for meeting in meetings for pair in contextual_inputs(meeting, context)]
    if not pairs:
        raise ValueError('No meeting spans to classify.')
    return tokenizer([p[0] for p in pairs], [p[1] for p in pairs], padding=True,
                     truncation='only_second', max_length=CONTEXT['max_tokens'], return_tensors='pt')


def predict(model, encoded, device: str = 'cpu', batch_size: int = 32) -> tuple[list[int], list[float]]:
    import torch

    model.eval()
    predictions, confidences = [], []
    with torch.inference_mode():
        for start in range(0, len(encoded['input_ids']), batch_size):
            batch = {key: value[start:start + batch_size].to(device) for key, value in encoded.items()}
            probabilities = model(**batch).logits.softmax(dim=-1)
            scores, labels = probabilities.max(dim=-1)
            predictions.extend(labels.cpu().tolist())
            confidences.extend(scores.cpu().tolist())
    return predictions, confidences


def checkpoint_digest(path: Path) -> str:
    return sha256((path / 'model.safetensors').read_bytes()).hexdigest()


def model_home(root):
    profile = root / '.vaidh/improvements/meeting-profile.json'
    if profile.is_file():
        row = json.loads(profile.read_text())
        if row.get('promoted'):
            path = (root / row['directory']).resolve()
            if not path.is_relative_to((root / '.vaidh/improvements').resolve()):
                raise ValueError('Invalid model profile path.')
            return path
    return root / ARTIFACT_DIR


class MeetingPredictor:
    def __init__(self, root: Path, use_active: bool = True):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = model_home(root) if use_active else root / ARTIFACT_DIR
        self.metadata = json.loads((path / 'training.json').read_text(encoding='utf-8'))
        if (not self.metadata.get('complete') or self.metadata['labels'] != list(LABELS)
                or self.metadata['context'].get('version') != CONTEXT['version']):
            raise ValueError('The meeting model uses an incompatible label mapping or context rule.')
        self.digest = checkpoint_digest(path / 'model')
        if self.digest != self.metadata['selected_model_sha256']:
            raise ValueError('The meeting model differs from its training record.')
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.tokenizer = AutoTokenizer.from_pretrained(path / 'model', local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path / 'model', local_files_only=True)
        expected = {i: name for i, name in enumerate(LABELS)}
        if self.model.config.id2label != expected:
            raise ValueError('The checkpoint label IDs differ from the supplied schema.')

    def classify(self, meeting: Meeting) -> list[dict]:
        encoded = tokenize(self.tokenizer, [meeting], self.metadata['context'])
        labels, confidences = predict(self.model, encoded)
        return [{'span_id': span.span_id, 'label': LABELS[label], 'confidence': confidence}
                for span, label, confidence in zip(meeting.spans, labels, confidences)]
