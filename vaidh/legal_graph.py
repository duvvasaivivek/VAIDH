"""A source-backed graph for three scoped search comparisons."""

import re
from dataclasses import dataclass

from vaidh.search import RRF_CONSTANT, Corpus, Filters, Hit, Passage


GRAPH_CASES = ('Q01', 'Q08', 'Q09')
SECTION_SOURCES = {
    '74': ('Indian Contract Act § 74', 'statute-contract-extract', 'Compensation'),
    '7': ('Arbitration and Conciliation Act § 7', 'statute-arbitration-extract', 'Arbitration agreement'),
    '8': ('Arbitration and Conciliation Act § 8', 'statute-arbitration-extract', 'Power to refer parties'),
}

# Each edge is reviewed against the named record. A repeated case title in a different
# corpus record is kept separate, and a citation does not imply agreement by the court.
_MENTIONS = (
    ('sc-796c056cd27c4167', '74', r'Section 74 of the Indian Contract Act deals with the measure of damages'),
    ('sc-7e4e483983b04ca5', '74', r'Section 74 of the Contract Act provides:'),
    ('sc-26aa2adfaf277f30', '74', r'Section 74 of the Contract Act provides:'),
    ('sc-2438a5933b0f5db1', '74', r'Section 74 of the Indian Contract Act eliminates'),
    ('sc-a2ed0c333c005b26', '74', r'Section 74 occurs in Chapter 6 of the Indian Contract Act'),
    ('sc-cda23a965265eca6', '7', r'Section 7 Arbitration and Conciliation Act, 1996'),
    ('sc-ab2a746e4d3deaf9', '7', r'arbitration\s+agreement in terms of Section 7 of the Act'),
    ('sc-abaf0e20b5b849c1', '8', r'1996 Act such as:\s*\(i\)\s*Section 8 provides'),
)


@dataclass(frozen=True)
class Link:
    section: str
    relation: str
    evidence: Passage


@dataclass(frozen=True)
class GraphPath:
    section: str
    origin: Link | None
    destination: Link
    passage: Passage


class LegalGraph:
    def __init__(self, corpus: Corpus):
        self.links: dict[str, list[Link]] = {section: [] for section in SECTION_SOURCES}
        for document_id, section, anchor in _MENTIONS:
            self._add(corpus, document_id, section, 'mentions', anchor)
        for section, (_, document_id, heading) in SECTION_SOURCES.items():
            self._add(corpus, document_id, section, 'contains', rf'(?m)^[ \t]*{section}\.\s+{heading}')
        self.record_ids = tuple(sorted({link.evidence.record.document_id
                                        for links in self.links.values() for link in links}))

    def _add(self, corpus: Corpus, document_id: str, section: str, relation: str, anchor: str) -> None:
        record = corpus.records[document_id]
        match = re.search(anchor, record.text, re.IGNORECASE)
        if match is None:
            raise ValueError(f'Graph evidence anchor missing in {document_id} for section {section}.')
        previous_space = record.text.find(' ', max(0, match.start() - 90), match.start())
        start = previous_space + 1 if previous_space >= 0 else match.start()
        stop = record.text.find(' ', match.end() + 200)
        evidence = Passage(record, start, stop if stop >= 0 else len(record.text))
        self.links[section].append(Link(section, relation, evidence))

    def expand(self, question: str, filters: Filters, baseline: list[Hit]) -> tuple[list[Hit], list[GraphPath]]:
        if not baseline:
            return baseline, []
        seeds: dict[str, Link | None] = {
            section: None for section in re.findall(r'\bsection\s+(74|7|8)\b', question, re.IGNORECASE)
        }
        if re.search(r'\barbitration agreement\b', question, re.IGNORECASE):
            seeds.setdefault('7', None)
        leader_ids = {hit.passage.record.document_id for hit in baseline[:5]}
        for section, links in self.links.items():
            origin = next((link for link in links if link.evidence.record.document_id in leader_ids), None)
            if origin is not None:
                seeds.setdefault(section, origin)

        positions = {hit.passage.key: position for position, hit in enumerate(baseline)}
        by_document: dict[str, list[Passage]] = {}
        for hit in baseline:
            by_document.setdefault(hit.passage.record.document_id, []).append(hit.passage)
        paths: list[GraphPath] = []
        for section, origin in seeds.items():
            for link in self.links[section]:
                if link == origin or not filters.allows(link.evidence.record):
                    continue
                choices = by_document.get(link.evidence.record.document_id, ())
                overlapping = [passage for passage in choices if min(passage.end, link.evidence.end)
                               - max(passage.start, link.evidence.start) >= 80]
                if overlapping:
                    paths.append(GraphPath(section, origin, link, overlapping[0]))
        paths.sort(key=lambda path: positions[path.passage.key])
        distinct = {}
        for path in paths:
            distinct.setdefault(path.passage.key, path)
        paths = list(distinct.values())[:8]
        bonuses = {path.passage.key: 0.35 / (RRF_CONSTANT + i) for i, path in enumerate(paths, 1)}
        reranked = [Hit(hit.passage, hit.score + bonuses.get(hit.passage.key, 0.0)) for hit in baseline]
        return sorted(reranked, key=lambda hit: -hit.score), paths
