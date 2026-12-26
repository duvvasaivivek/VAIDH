"""Checked meeting sources and label-free contextual model inputs."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path


LABELS = ('OTHER', 'FACT', 'LEGAL_REFERENCE', 'LEGAL_INTERPRETATION', 'DOCUMENT_STATUS',
          'ACTION_ITEM', 'DECISION', 'RECOMMENDATION', 'OPEN_QUESTION', 'RISK',
          'SCHEDULED_EVENT', 'DEADLINE')
MEETING_DIR = Path('data/meetings')
ARTIFACT_DIR = Path('.vaidh/meetings')
CONTEXT = {'radius': 2, 'characters_per_side': 320, 'max_tokens': 256, 'version': 1}


@dataclass(frozen=True)
class MeetingSpan:
    span_id: str
    turn_id: str
    speaker: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Meeting:
    meeting_id: str
    source_file: str
    source_sha256: str
    meeting_date: str
    matter_id: str | None
    text: str
    spans: tuple[MeetingSpan, ...]


def json_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def manifest(root: Path) -> dict[str, dict]:
    rows = json_rows(root / MEETING_DIR / 'meeting_manifest.jsonl')
    result = {row['document_id']: row for row in rows}
    if len(result) != len(rows):
        raise ValueError('Duplicate meeting identity in the manifest.')
    families = {split: {row['scenario_family'] for row in rows if row['split'] == split}
                for split in ('train', 'dev', 'public_eval')}
    if any(families[a] & families[b] for a, b in (('train', 'dev'), ('train', 'public_eval'), ('dev', 'public_eval'))):
        raise ValueError('Meeting scenario families cross dataset partitions.')
    schema = json.loads((root / MEETING_DIR / 'label_schema.json').read_text(encoding='utf-8'))
    if schema['labels'] != [{'id': i, 'name': label} for i, label in enumerate(LABELS)]:
        raise ValueError('The meeting label mapping changed.')
    return result


def _meeting(root: Path, row: dict, entry: dict) -> Meeting:
    if (row['source_file'] != entry['path'] or row['source_sha256'] != entry['sha256']
            or row['split'] != entry['split'] or row['meeting_date'] != entry['meeting_date']):
        raise ValueError('Meeting annotations do not match their manifest.')
    path = (root / row['source_file']).resolve()
    if not path.is_relative_to((root / MEETING_DIR).resolve()):
        raise ValueError('Meeting sources must stay inside data/meetings.')
    content = path.read_bytes()
    if sha256(content).hexdigest() != row['source_sha256']:
        raise ValueError('The meeting transcript checksum changed.')
    text = content.decode('utf-8')
    spans = []
    seen = set()
    previous_end = 0
    for span in row['spans']:
        start, end = span['offset_start'], span['offset_end']
        if (not 0 <= previous_end <= start < end <= len(text) or span['span_id'] in seen
                or text[start:end] != span['text'] or span['label'] not in LABELS):
            raise ValueError('Invalid meeting span, source offset, or label.')
        seen.add(span['span_id'])
        spans.append(MeetingSpan(span['span_id'], span['turn_id'], span['speaker'], start, end, text[start:end]))
        previous_end = end
    if not spans:
        raise ValueError('The meeting contains no annotated spans.')
    return Meeting(row['meeting_id'], row['source_file'], row['source_sha256'], row['meeting_date'],
                   entry.get('matter_id'), text, tuple(spans))


def load_split(root: Path, split: str) -> tuple[list[Meeting], list[list[int]]]:
    if split not in ('train', 'dev', 'public_eval'):
        raise ValueError('Unknown meeting partition.')
    entries = manifest(root)
    meetings, targets = [], []
    for row in json_rows(root / MEETING_DIR / f'{split}.jsonl'):
        if row['split'] != split:
            raise ValueError('A meeting is in the wrong partition.')
        meetings.append(_meeting(root, row, entries[row['meeting_id']]))
        targets.append([LABELS.index(span['label']) for span in row['spans']])
    identities = {meeting.meeting_id for meeting in meetings}
    if len(identities) != len(meetings) or identities != {key for key, row in entries.items() if row['split'] == split}:
        raise ValueError('Meeting partition coverage differs from its manifest.')
    return meetings, targets


def client_meeting(root: Path, matter: str | None) -> Meeting:
    # Check access before opening a private transcript or its annotation row.
    if matter != 'matter-a':
        raise PermissionError('No meeting is available in this matter.')
    entries = manifest(root)
    entry = next(row for row in entries.values() if row.get('matter_id') == matter)
    row = next(row for row in json_rows(root / MEETING_DIR / f"{entry['split']}.jsonl")
               if row['meeting_id'] == entry['document_id'])
    return _meeting(root, row, entry)


def contextual_inputs(meeting: Meeting, context=None) -> list[tuple[str, str]]:
    """Only source text and speakers enter the model; IDs/labels/splits never do."""
    result = []
    context = context or CONTEXT
    radius, limit = context['radius'], context['characters_per_side']
    for i, span in enumerate(meeting.spans):
        before = ' '.join(f'{s.speaker}: {s.text}' for s in meeting.spans[max(0, i - radius):i])[-limit:]
        after = ' '.join(f'{s.speaker}: {s.text}' for s in meeting.spans[i + 1:i + radius + 1])[:limit]
        if context.get('strategy') == 'turns':
            turns = list(dict.fromkeys(s.turn_id for s in meeting.spans))
            position = turns.index(span.turn_id)
            prior = set(turns[max(0, position - radius):position])
            following = set(turns[position + 1:position + radius + 1])
            before = ' '.join(f'{s.speaker}: {s.text}' for s in meeting.spans if s.turn_id in prior)[-limit:]
            after = ' '.join(f'{s.speaker}: {s.text}' for s in meeting.spans if s.turn_id in following)[:limit]
        result.append((f'{span.speaker}: {span.text}', f'Before: {before}\nAfter: {after}'))
    return result


def split_fingerprint(root: Path, split: str) -> str:
    return sha256((root / MEETING_DIR / f'{split}.jsonl').read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)
