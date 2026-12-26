"""Extractive minutes from predicted roles, with conservative action attributes."""

import re
from collections import defaultdict
from dataclasses import asdict

from vaidh.meetings import LABELS, Meeting, MeetingSpan


SECTIONS = {
    'FACT': 'Statements', 'LEGAL_REFERENCE': 'Legal research leads',
    'LEGAL_INTERPRETATION': 'Attributed legal views', 'DOCUMENT_STATUS': 'Documents and evidence gaps',
    'ACTION_ITEM': 'Actions', 'DECISION': 'Decisions', 'RECOMMENDATION': 'Proposals',
    'OPEN_QUESTION': 'Open questions', 'RISK': 'Risks',
    'SCHEDULED_EVENT': 'Scheduled events', 'DEADLINE': 'Dates mentioned',
}
_DATE = re.compile(r'\b(?:by|before|on|until|to)\s+((?:\d{1,2}\s+(?:January|February|March|April|May|June|July|'
                   r'August|September|October|November|December)\s+\d{4})|(?:Monday|Tuesday|Wednesday|Thursday|'
                   r'Friday|Saturday|Sunday)|(?:tomorrow|today))(?:\b)', re.IGNORECASE)
_NO_OWNER = re.compile(r'\b(?:not assigned|unassigned|no (?:named )?owner|no one (?:is |has been )?assigned|'
                       r'not (?:yet )?allocated|no person|someone to)\b', re.IGNORECASE)
_NO_DATE = re.compile(r'\b(?:not (?:set|agreed|assigned)(?:\s+\w+){0,3}\s+(?:deadline|date)|'
                      r'no (?:agreed |fixed )?(?:deadline|date)|deadline[^.]{0,20}not (?:set|agreed)|'
                      r'unagreed deadline)\b', re.IGNORECASE)
_CANCEL = re.compile(r'\b(?:cancel(?:led|ed)?|withdraw(?:n)?|drop(?:ped)?|will not|do not|'
                     r'not authori[sz]ed|not agreed|no longer|defer(?:red)?|on hold)\b', re.IGNORECASE)
_REVISION = re.compile(r'\b(?:instead|revis(?:e|ed)|reschedul(?:e|ed)|mov(?:e|ed)|replace(?:d)?|'
                       r'new deadline|extend(?:ed)?)\b', re.IGNORECASE)
_STOP = set('the a an to of for and or we i you will would should please this that it be is are '
            'have has had our my their with from by on as in at not do task action decision agreed '
            'deadline date now instead then must keep prepare send note request review'.split())


def _words(text: str) -> set[str]:
    return {word.rstrip('s') for word in re.findall(r'[a-z]+', text.lower()) if len(word) > 2 and word not in _STOP}


def checked_predictions(meeting: Meeting, predictions: list[dict]) -> dict[str, dict]:
    ids = [row['span_id'] for row in predictions]
    if (len(ids) != len(set(ids)) or set(ids) != {span.span_id for span in meeting.spans}
            or any(row['label'] not in LABELS or not 0 <= row['confidence'] <= 1 for row in predictions)):
        raise ValueError('Predictions must cover each meeting span exactly once with a valid role and confidence.')
    return {row['span_id']: row for row in predictions}


def _source(span: MeetingSpan) -> dict:
    return asdict(span)


def generate_minutes(meeting: Meeting, predictions: list[dict]) -> dict:
    predicted = checked_predictions(meeting, predictions)
    turns = defaultdict(list)
    for span in meeting.spans:
        turns[span.turn_id].append(span)
    names = sorted({span.speaker for span in meeting.spans}, key=len, reverse=True)
    sections = {section: [] for section in SECTIONS.values()}
    action_turns = set()
    for span in meeting.spans:
        label = predicted[span.span_id]['label']
        predicted_label = predicted[span.span_id].get('original_label', label)
        human_reviewed = 'original_label' in predicted[span.span_id]
        turn = turns[span.turn_id]
        recorded_action = next((item for item in turn if re.search(
            r'\b(?:recording|record|recorded)\s+(?:this|that|it)\s+as\s+an?\s+action\b', item.text, re.IGNORECASE)), None)
        resolution = 'Role supplied by reviewer; original model role retained.' if human_reviewed else None
        # Explicit source statements can resolve downstream structure without changing model predictions or scores.
        if not human_reviewed and re.match(r'\s*Decision\s*:', span.text, re.IGNORECASE):
            label = 'DECISION'
            resolution = 'The source explicitly records a decision.'
        elif (not human_reviewed and recorded_action and label == 'RECOMMENDATION'
              and re.search(r'\b(?:ask|request|collect|obtain|prepare|send|update)\b', span.text, re.IGNORECASE)):
            label = 'ACTION_ITEM'
            resolution = 'The same turn explicitly records this work as an action.'
        if label == 'OTHER':
            continue
        sources = [span]
        entry = {'label': label, 'predicted_label': predicted_label, 'resolution_reason': resolution,
                 'speaker': span.speaker, 'text': span.text,
                 'confidence': predicted[span.span_id]['confidence']}
        if label == 'ACTION_ITEM':
            if span.turn_id in action_turns:
                continue
            action_turns.add(span.turn_id)
            sources = [item for item in turn if predicted[item.span_id]['label'] == 'ACTION_ITEM'
                       and not re.match(r'\s*Decision\s*:', item.text, re.IGNORECASE)]
            if span not in sources:
                sources.insert(0, span)
            entry['text'] = ' '.join(item.text for item in sources)
            turn_text = ' '.join(item.text for item in turn)
            owner = None
            owner_evidence = []
            if not _NO_OWNER.search(turn_text):
                for item in sources:
                    if re.search(r"\bI(?:\s+will|'ll| accept| undertake| agree)\b", item.text, re.IGNORECASE):
                        owner, owner_evidence = item.speaker, [item]
                        break
                    match = next((name for name in names if re.search(
                        rf'\b{re.escape(name)},?\s+(?:please\s+)?(?:prepare|collect|request|update|check|compare|obtain|send|will)\b',
                        item.text, re.IGNORECASE)), None)
                    if match:
                        owner, owner_evidence = match, [item]
                        break
            deadlines = []
            if not _NO_DATE.search(turn_text):
                for item in turn:
                    if (predicted[item.span_id]['label'] == 'DEADLINE'
                            or (predicted[item.span_id]['label'] == 'ACTION_ITEM' and _DATE.search(item.text))):
                        deadlines.append(item)
            # Association is restricted to the same turn; no borrowed date from another action.
            dates = [match[1] for item in deadlines for match in _DATE.finditer(item.text)]
            entry.update(owner=owner, deadline='; '.join(dict.fromkeys(dates)) or None,
                         state='Recorded action', owner_sources=[s.span_id for s in owner_evidence],
                         deadline_sources=[s.span_id for s in deadlines], updates=[])
            sources = list({s.span_id: s for s in [*sources, *owner_evidence, *deadlines]}.values())
            if recorded_action and resolution:
                sources.append(recorded_action)
            action_sources = [item for item in turn if item.span_id in {s.span_id for s in sources}
                              and predicted[item.span_id]['label'] == 'ACTION_ITEM']
            negative = [item for item in action_sources if _CANCEL.search(item.text)]
            if negative and len(negative) == len(action_sources):
                entry['state'] = 'Restricted or negative undertaking; review source'
            elif negative:
                entry['state'] = 'Recorded action with source restrictions'
            elif re.search(r'\b(?:if|unless|once|after)\b', entry['text'], re.IGNORECASE):
                entry['state'] = 'Conditional undertaking; review source'
            keywords = _words(entry['text'])
            for later in meeting.spans:
                if later.start <= turn[-1].end:
                    continue
                later_label = predicted[later.span_id]['label']
                common = keywords & _words(later.text)
                related = len(common) >= 2 or (len(common) == 1 and
                          bool(re.search(r'\b(?:cancel|withdraw|drop)\w*\b', later.text, re.IGNORECASE)))
                if not related:
                    continue
                if later_label == 'DECISION' and _CANCEL.search(later.text):
                    entry['state'] = 'Cancelled or deferred by later decision'
                elif later_label in ('DECISION', 'DEADLINE') and _REVISION.search(later.text):
                    entry['state'] = 'Revised by later statement; review source'
                    revised = _DATE.search(later.text)
                    if revised:
                        entry.setdefault('original_deadline', entry['deadline'])
                        entry['deadline'] = revised[1]
                        entry['deadline_sources'] = [later.span_id]
                else:
                    continue
                entry['updates'].append(later.span_id)
                sources.append(later)
        elif label == 'RECOMMENDATION':
            entry['state'] = 'Proposal; no commitment inferred'
        entry['sources'] = [_source(source) for source in sources]
        sections[SECTIONS[label]].append(entry)
    return {'meeting_id': meeting.meeting_id, 'matter_id': meeting.matter_id,
            'source_sha256': meeting.source_sha256, 'meeting_date': meeting.meeting_date,
            'method': 'Exact source excerpts grouped by predicted roles; conservative rule-based action attributes',
            'limitations': 'Roles may be wrong. Cross-turn ownership/deadline links are not inferred. '
                           'Later changes are linked by explicit revision/cancellation cues and shared subject words; '
                           'ambiguous links require source review. No independent verification of legal or factual assertions.',
            'sections': sections}
