import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from vaidh.meeting_minutes import checked_predictions, generate_minutes
from vaidh.meeting_model import metrics
from vaidh.meetings import (ARTIFACT_DIR, LABELS, Meeting, MeetingSpan, _meeting,
                            client_meeting, contextual_inputs, load_split)


ROOT = Path(__file__).resolve().parents[1]


def synthetic_meeting(rows):
    text, spans, predictions = '', [], []
    for i, (turn, speaker, quote, role) in enumerate(rows):
        prefix = f'\n[{turn}] {speaker}: '
        start = len(text) + len(prefix)
        text += prefix + quote
        span = MeetingSpan(f'S{i + 1:03d}', turn, speaker, start, len(text), quote)
        spans.append(span)
        predictions.append({'span_id': span.span_id, 'label': role, 'confidence': 0.9})
    meeting = Meeting('test-meeting', 'data/meetings/test.txt', 'test-hash', '2026-04-07',
                      'matter-a', text, tuple(spans))
    return meeting, predictions


class MeetingMinutesTest(unittest.TestCase):
    def test_explicit_context_resolves_minutes_without_changing_predictions(self):
        meeting, predictions = synthetic_meeting([
            ('M01', 'Nisha', 'We need someone to request the signed certificate.', 'RECOMMENDATION'),
            ('M01', 'Nisha', 'I am recording this as an action, but we have not assigned a person or agreed a deadline.',
             'DOCUMENT_STATUS'),
            ('M02', 'Meera', 'Decision: retain both versions of the contract.', 'ACTION_ITEM'),
        ])
        original = [dict(row) for row in predictions]
        sections = generate_minutes(meeting, predictions)['sections']
        self.assertEqual(predictions, original)
        self.assertEqual(len(sections['Actions']), 1)
        action = sections['Actions'][0]
        self.assertIsNone(action['owner'])
        self.assertIsNone(action['deadline'])
        self.assertEqual(action['predicted_label'], 'RECOMMENDATION')
        self.assertEqual([source['span_id'] for source in action['sources']], ['S001', 'S002'])
        self.assertEqual(sections['Decisions'][0]['predicted_label'], 'ACTION_ITEM')

    def test_missing_owner_and_deadline_are_not_borrowed(self):
        meeting, predictions = synthetic_meeting([
            ('M01', 'Nisha', 'We need someone to request the signed certificate.', 'ACTION_ITEM'),
            ('M01', 'Nisha', 'We have not assigned a person or agreed a deadline.', 'OTHER'),
            ('M02', 'Meera', 'I will collect the bank statement', 'ACTION_ITEM'),
            ('M02', 'Meera', 'by 10 April 2026.', 'DEADLINE'),
            ('M03', 'Nisha', 'Arjun, please prepare the research note.', 'ACTION_ITEM'),
            ('M04', 'Arjun', 'Agreed.', 'OTHER'),
            ('M05', 'Meera', 'Could we send a demand letter tomorrow?', 'RECOMMENDATION'),
        ])
        result = generate_minutes(meeting, predictions)['sections']
        first, second, third = result['Actions']
        self.assertIsNone(first['owner'])
        self.assertIsNone(first['deadline'])
        self.assertEqual(second['owner'], 'Meera')
        self.assertEqual(second['deadline'], '10 April 2026')
        self.assertEqual(third['owner'], 'Arjun')
        self.assertIsNone(third['deadline'])
        self.assertEqual(result['Proposals'][0]['state'], 'Proposal; no commitment inferred')
        self.assertFalse(any('demand letter' in entry['text'] for entry in result['Actions']))
        for entries in result.values():
            for entry in entries:
                for source in entry['sources']:
                    self.assertEqual(meeting.text[source['start']:source['end']], source['text'])

    def test_later_cancelled_and_revised_work_keeps_both_sources(self):
        meeting, predictions = synthetic_meeting([
            ('M01', 'Nisha', 'I will collect the bank statement', 'ACTION_ITEM'),
            ('M01', 'Nisha', 'by 10 April 2026.', 'DEADLINE'),
            ('M02', 'Nisha', 'Move the bank statement deadline to 12 April 2026 instead.', 'DEADLINE'),
            ('M03', 'Meera', 'I will request the signed certificate.', 'ACTION_ITEM'),
            ('M04', 'Nisha', 'Cancel the signed certificate request.', 'DECISION'),
        ])
        entries = generate_minutes(meeting, predictions)['sections']['Actions']
        self.assertEqual(entries[0]['deadline'], '12 April 2026')
        self.assertEqual(entries[0]['original_deadline'], '10 April 2026')
        self.assertIn('Revised', entries[0]['state'])
        self.assertEqual(entries[0]['updates'], ['S003'])
        self.assertIn('Cancelled', entries[1]['state'])
        self.assertEqual(entries[1]['updates'], ['S005'])
        self.assertEqual(entries[1]['sources'][-1]['text'], 'Cancel the signed certificate request.')

    def test_context_inputs_have_no_identity_or_target_features(self):
        meeting, _ = synthetic_meeting([
            ('M01', 'Nisha', 'Could we send the letter?', 'RECOMMENDATION'),
            ('M02', 'Meera', 'I accept the task.', 'ACTION_ITEM'),
        ])
        inputs = contextual_inputs(meeting)
        changed = replace(meeting, meeting_id='secret-split-id', matter_id='matter-b',
                          spans=tuple(replace(s, span_id='gold-label', turn_id='origin-field') for s in meeting.spans))
        self.assertEqual(contextual_inputs(changed), inputs)
        self.assertIn('Could we send the letter?', inputs[1][1])
        self.assertNotIn('ACTION_ITEM', str(inputs))

    def test_invalid_or_incomplete_predictions_cannot_populate_minutes(self):
        meeting, predictions = synthetic_meeting([('M01', 'Nisha', 'Hello.', 'OTHER')])
        for rows in ([], predictions * 2, [dict(predictions[0], label='unknown')],
                     [dict(predictions[0], confidence=float('nan'))]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                checked_predictions(meeting, rows)

    def test_macro_f1_includes_all_twelve_labels(self):
        result = metrics([1, 1], [1, 1])
        self.assertAlmostEqual(result['macro_f1'], 1 / 12)
        self.assertEqual(len(result['per_class']), 12)
        self.assertEqual(result['per_class'][0]['f1'], 0)
        self.assertEqual(result['per_class'][1]['support'], 2)


@unittest.skipUnless((ROOT / 'data/meetings/train.jsonl').is_file(), 'requires local meeting data')
class MeetingDataTest(unittest.TestCase):
    def test_split_coverage_and_source_offsets(self):
        identities = []
        for split, meetings_count, spans_count in (('train', 80, 3893), ('dev', 10, 316), ('public_eval', 10, 337)):
            meetings, targets = load_split(ROOT, split)
            self.assertEqual(len(meetings), meetings_count)
            self.assertEqual(sum(map(len, targets)), spans_count)
            self.assertEqual({i for labels in targets for i in labels}, set(range(len(LABELS))))
            identities.append({meeting.meeting_id for meeting in meetings})
            for meeting in meetings:
                for span in meeting.spans:
                    self.assertEqual(meeting.text[span.start:span.end], span.text)
        self.assertFalse(identities[0] & identities[1] or identities[0] & identities[2] or identities[1] & identities[2])
        self.assertNotIn('matter-a-meeting', identities[0] | identities[1])

    def test_other_matters_are_rejected_before_private_sources_are_read(self):
        for matter in ('matter-b', None):
            with patch('vaidh.meetings.manifest', side_effect=AssertionError('must not read')):
                with self.assertRaises(PermissionError):
                    client_meeting(ROOT, matter)

    def test_modified_transcripts_and_wrong_offsets_are_rejected(self):
        row = json.loads((ROOT / 'data/meetings/dev.jsonl').read_text(encoding='utf-8').splitlines()[0])
        entry = next(json.loads(line) for line in (ROOT / 'data/meetings/meeting_manifest.jsonl')
                     .read_text(encoding='utf-8').splitlines() if json.loads(line)['document_id'] == row['meeting_id'])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / row['source_file']
            destination.parent.mkdir(parents=True)
            original = (ROOT / row['source_file']).read_bytes()
            destination.write_bytes(original + b' changed')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                _meeting(root, row, entry)
            destination.write_bytes(original)
            row['spans'][0]['offset_end'] -= 1
            with self.assertRaisesRegex(ValueError, 'span'):
                _meeting(root, row, entry)


@unittest.skipUnless((ROOT / ARTIFACT_DIR / 'evaluation.json').is_file(), 'requires trained meeting artifacts')
class MeetingUITest(unittest.TestCase):
    def setUp(self):
        from isolation import isolate
        isolate(self)

    def test_minutes_citations_and_client_switch_clear_private_outputs(self):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run()
        app.sidebar.radio[1].set_value('Meeting minutes').run()
        self.assertFalse(app.exception)
        if 'meeting_run' not in app.session_state:
            app.button(key='meeting-predict').click().run()
        self.assertIn('meeting_run', app.session_state)
        saved = app.session_state.meeting_run['predictions']
        app.button(key='meeting-predict').click().run()
        self.assertFalse(app.exception)
        live = app.session_state.meeting_run['predictions']
        self.assertEqual([row['label'] for row in live], [row['label'] for row in saved])
        self.assertTrue(all(set(row) == {'span_id', 'label', 'confidence'} for row in live))
        actions = app.session_state.meeting_run['minutes']['sections']['Actions']
        certificate = next(row for row in actions if 'readable copy of the signed no-dues certificate' in row['text'])
        self.assertIsNone(certificate['owner'])
        self.assertIsNone(certificate['deadline'])
        self.assertFalse(any('send a demand letter' in row['text'] for row in actions))
        next(button for button in app.button if button.key.startswith('meeting-cite-')).click().run()
        self.assertFalse(app.exception)
        self.assertIn('meeting_source', app.session_state)
        self.assertTrue(any('end exclusive' in caption.value for caption in app.caption))
        app.sidebar.radio[0].set_value('Client B').run()
        self.assertFalse(app.exception)
        self.assertNotIn('meeting_run', app.session_state)
        self.assertNotIn('meeting_source', app.session_state)
        self.assertFalse(any('Aster Components' in text.value for text in app.text))
        self.assertFalse(any('Aster Components' in text.value for text in app.markdown))
        self.assertFalse(app.dataframe)
        app.sidebar.radio[0].set_value('Shared PDFs').run()
        self.assertFalse(app.exception)
        self.assertNotIn('meeting_run', app.session_state)

    def test_unavailable_model_has_a_clear_message_without_stale_minutes(self):
        app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=40).run()
        with patch('vaidh.meeting_ui._model_digest', side_effect=ValueError('simulated unavailable checkpoint')):
            app.sidebar.radio[1].set_value('Meeting minutes').run()
        self.assertFalse(app.exception)
        self.assertTrue(any('unavailable' in error.value for error in app.error))
        self.assertFalse(any(button.key.startswith('meeting-cite-') for button in app.button))
        self.assertNotIn('meeting_run', app.session_state)


if __name__ == '__main__':
    unittest.main()
