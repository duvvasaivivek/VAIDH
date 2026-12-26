"""Compare the initial and frozen fine-tuned model on identical public meeting spans."""

import argparse
import json
from pathlib import Path

from vaidh.meeting_minutes import generate_minutes
from vaidh.meeting_model import MeetingPredictor, checkpoint_digest, metrics, predict, tokenize
from vaidh.meetings import ARTIFACT_DIR, LABELS, client_meeting, load_split, split_fingerprint, write_json


def evaluate(root: Path, device: str = 'cpu') -> dict:
    from transformers import AutoModelForSequenceClassification

    output = root / ARTIFACT_DIR
    predictor = MeetingPredictor(root, use_active=False)
    training = predictor.metadata
    if any(split_fingerprint(root, split) != digest for split, digest in training['split_sha256'].items()):
        raise ValueError('The training or development annotations changed; retrain before evaluation.')
    if checkpoint_digest(output / 'initial') != training['initial_model_sha256']:
        raise ValueError('The initial checkpoint differs from the recorded baseline.')
    meetings, labels = load_split(root, 'public_eval')
    targets = [label for group in labels for label in group]
    encoded = tokenize(predictor.tokenizer, meetings)
    initial = AutoModelForSequenceClassification.from_pretrained(output / 'initial', local_files_only=True).to(device)
    if initial.config.id2label != predictor.model.config.id2label:
        raise ValueError('Initial and trained models have different label mappings.')
    first, first_confidence = predict(initial, encoded, device)
    del initial
    predictor.model.to(device)
    trained, confidence = predict(predictor.model, encoded, device)
    report = {'model_sha256': predictor.digest, 'initial_model_sha256': training['initial_model_sha256'],
              'public_split_sha256': split_fingerprint(root, 'public_eval'), 'meetings': len(meetings),
              'labels': list(LABELS), 'context': training['context'], 'selected_epoch': training['selected_epoch'],
              'scoring': 'Macro-F1 over all 12 fixed labels, zero_division=0; identical supplied spans and context',
              'initial': metrics(targets, first), 'fine_tuned': metrics(targets, trained)}
    rows = []
    cursor = 0
    for meeting, gold in zip(meetings, labels):
        predictions = []
        for span, target in zip(meeting.spans, gold):
            row = {'span_id': span.span_id, 'turn_id': span.turn_id, 'speaker': span.speaker,
                   'offset_start': span.start, 'offset_end': span.end, 'reference': LABELS[target],
                   'initial': LABELS[first[cursor]], 'initial_confidence': first_confidence[cursor],
                   'label': LABELS[trained[cursor]], 'confidence': confidence[cursor]}
            predictions.append(row)
            cursor += 1
        result = {'meeting_id': meeting.meeting_id, 'matter_id': meeting.matter_id,
                  'source_sha256': meeting.source_sha256, 'model_sha256': predictor.digest, 'spans': predictions}
        rows.append(result)
        # Private Client A outputs are stored under their matter, never loaded by shared evaluation UI.
        scope = meeting.matter_id or 'assessment'
        write_json(output / 'predictions' / scope / f'{meeting.meeting_id}.json', result)
        write_json(output / 'minutes' / scope / f'{meeting.meeting_id}.json', generate_minutes(meeting, predictions))
    report['per_meeting'] = [{'meeting_id': m.meeting_id, 'spans': len(m.spans),
                              'initial_macro_f1': metrics(gold, [LABELS.index(s['initial']) for s in row['spans']])['macro_f1'],
                              'fine_tuned_macro_f1': metrics(gold, [LABELS.index(s['label']) for s in row['spans']])['macro_f1']}
                             for m, gold, row in zip(meetings, labels, rows) if m.matter_id is None]
    write_json(output / 'evaluation.json', report)
    # A predictions-only payload is used by the UI; references stay in evaluation artifacts.
    a = client_meeting(root, 'matter-a')
    a_rows = next(row for row in rows if row['meeting_id'] == a.meeting_id)
    write_json(output / 'predictions' / 'matter-a' / 'client-a.json', {
        'meeting_id': a.meeting_id, 'matter_id': a.matter_id, 'source_sha256': a.source_sha256,
        'model_sha256': predictor.digest, 'spans': [
            {key: row[key] for key in ('span_id', 'label', 'confidence')} for row in a_rows['spans']]})
    print(json.dumps({'initial_macro_f1': report['initial']['macro_f1'],
                      'fine_tuned_macro_f1': report['fine_tuned']['macro_f1'],
                      'meetings': len(meetings), 'spans': len(targets)}, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    try:
        evaluate(Path(__file__).resolve().parents[1], args.device)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f'Meeting evaluation failed: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
