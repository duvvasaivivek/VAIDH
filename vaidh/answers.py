"""Construct short answers from exact cited legal passages."""

import re
from dataclasses import dataclass

from vaidh.search import Hit, Passage, SparseIndex, terms


_REQUEST = re.compile(r'\b(?:requests?\s+research|seeks?\s+(?:guidance|advice))\s+on\s+whether\s+([^.!?]+)',
                      re.IGNORECASE)
_PETITION_ISSUE = re.compile(r'[^.!?]*(?:disputes?|denies|alleges|seeks?|requests?)[^.!?]*[.!?]', re.IGNORECASE)
_BOUNDARY = re.compile(r'(?<=[.!?;])\s+(?=[A-Z0-9“\"(])|\n\s*\n')
_ABBREVIATION = re.compile(r'\b(?:s|sec|art|para|no|nos|rs|v|vs|p|pp|co|ltd|mr|mrs)\.$', re.IGNORECASE)
_LIMITING = re.compile(r'\b(?:however|but|unless|subject to|cannot|shall not|does not|not entitled|only if|'
                       r'voluntary|voluntarily|coercion|undue influence)\b', re.IGNORECASE)
_QUERY_FILLER = frozenset(('law legal address addresses issue petition determine provides describe supplied '
                          'given judgment material record explain discuss limits limit cases evidence party person relevant '
                          'support supporting limiting section case claimant').split())


def petition_question(text: str) -> str | None:
    request = _REQUEST.search(text)
    if request:
        issue = ' '.join(request[1].split())
        return f'What law addresses whether {issue}?'
    for candidate in _PETITION_ISSUE.finditer(text):
        issue = ' '.join(candidate.group().strip(' .?!').split())
        if 8 <= len(issue.split()) <= 45:
            return f'What law addresses this disputed issue: {issue}?'
    return None


@dataclass(frozen=True)
class AnswerPart:
    evidence: Passage
    limiting: bool


def _statements(passage: Passage) -> list[Passage]:
    text = passage.record.text
    start = max(0, passage.start - 250)
    end = min(len(text), passage.end + 250)
    spans = []
    left = start
    boundaries = [*(_BOUNDARY.finditer(text, start, end)), None]
    for boundary in boundaries:
        right = boundary.start() if boundary else end
        if boundary and (_ABBREVIATION.search(text[max(0, right - 12):right])
                         or re.search(r'(?:^|\n)[ \t]*\d{1,3}\.$', text[max(0, right - 12):right])):
            continue
        candidate = text[left:right].strip()
        inner_start = left + len(text[left:right]) - len(text[left:right].lstrip())
        inner_end = inner_start + len(candidate)
        overlap = min(inner_end, passage.end) - max(inner_start, passage.start)
        if (left != start or start == 0) and candidate.endswith(('.', ';', '!', '?', '.”', '."')):
            if 8 <= len(candidate.split()) <= 110 and overlap >= 0.6 * len(candidate):
                spans.append(Passage(passage.record, inner_start, inner_end))
        left = boundary.end() if boundary else end
    return spans


def cited_answer(question: str, hits: list[Hit], sparse: SparseIndex,
                 graph_passages: tuple[Passage, ...] = ()) -> list[AnswerPart]:
    keywords = set(terms(question)) - _QUERY_FILLER
    minimum_overlap = min(2, len(keywords))
    keywords = {token for token in keywords if token in sparse.postings}
    if not keywords or len(keywords) < minimum_overlap:
        return []
    scored = {}
    for rank, hit in enumerate(hits[:12], 1):
        for span in _statements(hit.passage):
            common = set(terms(span.text)) & keywords
            if len(common) < minimum_overlap:
                continue
            score = sum(sparse.idf(token) for token in sorted(common)) * (1 + 0.20 / rank)
            if any(graph.record == span.record and min(span.end, graph.end) - max(span.start, graph.start)
                   >= 0.6 * (span.end - span.start) for graph in graph_passages):
                score *= 1.15
            if span.key not in scored:
                scored[span.key] = (score, AnswerPart(span, bool(_LIMITING.search(span.text))))
    ordered = sorted(scored.values(), key=lambda value: -value[0])
    if not ordered:
        return []

    selected: list[AnswerPart] = []
    document_counts: dict[str, int] = {}
    seen_text = set()
    limiting = next((part for score, part in ordered if part.limiting and score >= 0.5 * ordered[0][0]), None)
    for _, part in ordered:
        if part == limiting:
            continue
        document_id = part.evidence.record.document_id
        normalized = ' '.join(terms(part.evidence.text))
        if document_counts.get(document_id, 0) >= 2 or normalized in seen_text:
            continue
        selected.append(part)
        document_counts[document_id] = document_counts.get(document_id, 0) + 1
        seen_text.add(normalized)
        if len(selected) == (3 if limiting else 4):
            break
    if limiting and ' '.join(terms(limiting.evidence.text)) not in seen_text:
        selected.append(limiting)
    return selected
