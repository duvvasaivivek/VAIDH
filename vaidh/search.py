"""Offset-preserving corpus passages and public legal retrieval."""

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Callable

import numpy as np


CHUNK_WORDS = 180
CHUNK_OVERLAP = 50
MIN_CHUNK_WORDS = 120
RRF_CONSTANT = 60
METHODS = ('Sparse', 'Dense', 'Hybrid')
STOPWORDS = frozenset(('a an and are as at be been being by can could did do does for from had has have how '
                       'in is it may of on or shall should that the their them then there these they this '
                       'to was were what when where whether which who will with would').split())
_WORD = re.compile(r'\b[^\W_]+\b')


def terms(text: str) -> list[str]:
    return [token for token in _WORD.findall(text.casefold()) if token not in STOPWORDS]


@dataclass(frozen=True)
class PageRange:
    page: int
    start: int
    end: int


@dataclass(frozen=True)
class Record:
    document_id: str
    title: str
    document_type: str
    court: str | None
    decision_date: str | None
    text: str = field(repr=False)
    text_sha256: str
    pages: tuple[PageRange, ...] = ()
    pdf_digest: str | None = None


@dataclass(frozen=True)
class Passage:
    record: Record
    start: int
    end: int

    @property
    def text(self) -> str:
        return self.record.text[self.start:self.end]

    @property
    def key(self) -> tuple[str, str, int, int]:
        return self.record.document_id, self.record.text_sha256, self.start, self.end

    @property
    def pages(self) -> tuple[int, ...]:
        return tuple(page.page for page in self.record.pages if page.start < self.end and self.start < page.end)


@dataclass(frozen=True)
class Filters:
    court: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    document_type: str | None = None

    @classmethod
    def from_query(cls, row: dict) -> 'Filters':
        return cls(row.get('court'), row.get('decision_date_from'), row.get('decision_date_to'),
                   row.get('document_type'))

    def allows(self, record: Record) -> bool:
        if self.court and (record.court or '').casefold() != self.court.casefold():
            return False
        if self.document_type and record.document_type != self.document_type:
            return False
        if self.date_from and (not record.decision_date or record.decision_date < self.date_from):
            return False
        if self.date_to and (not record.decision_date or record.decision_date > self.date_to):
            return False
        return True


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


def _split(record: Record) -> list[Passage]:
    passages = []
    ranges = record.pages or (PageRange(0, 0, len(record.text)),)
    for source_range in ranges:
        words = list(re.compile(r'\S+').finditer(record.text, source_range.start, source_range.end))
        start = 0
        while start < len(words):
            end = min(start + CHUNK_WORDS, len(words))
            if end < len(words):
                for candidate in range(end, start + MIN_CHUNK_WORDS - 1, -1):
                    token = words[candidate - 1].group().rstrip('”\'\"')
                    if token.endswith(('.', '!', '?')) and len(token) > 2:
                        end = candidate
                        break
            passages.append(Passage(record, words[start].start(), words[end - 1].end()))
            if end == len(words):
                break
            start = end - CHUNK_OVERLAP
    return passages


class Corpus:
    def __init__(self, path: Path):
        self.records: dict[str, Record] = {}
        self.passages: list[Passage] = []
        self.by_document: dict[str, list[int]] = defaultdict(list)
        self.words = 0
        with path.open(encoding='utf-8') as source:
            for line in source:
                row = json.loads(line)
                text_hash = sha256(row['text'].encode()).hexdigest()
                if text_hash != row['text_sha256']:
                    raise ValueError(f"Corpus source checksum mismatch for {row['document_id']}.")
                record = Record(
                    row['document_id'], row['title'], row['document_type'], row['court'], row['decision_date'],
                    row['text'], text_hash,
                    tuple(PageRange(p['page'], p['offset_start'], p['offset_end']) for p in row['page_map'] or ()),
                    (row.get('provenance') or {}).get('sha256'),
                )
                if record.document_id in self.records:
                    raise ValueError(f'Duplicate corpus document ID {record.document_id}.')
                self.records[record.document_id] = record
                self.words += len(record.text.split())
                for passage in _split(record):
                    self.by_document[record.document_id].append(len(self.passages))
                    self.passages.append(passage)
        if not self.records or any(not self.by_document[key] for key in self.records):
            raise ValueError('The corpus must contain searchable text for every document.')
        self.fingerprint = sha256('\n'.join(f'{p.key}' for p in self.passages).encode()).hexdigest()


class SparseIndex:
    def __init__(self, passages: list[Passage]):
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for index, passage in enumerate(passages):
            counts = Counter(terms(passage.text))
            lengths.append(counts.total())
            for token, frequency in counts.items():
                self.postings[token].append((index, frequency))
        average = max(sum(lengths) / len(lengths), 1)
        self.normalizers = 1.2 * (0.25 + 0.75 * np.asarray(lengths) / average)

    def idf(self, token: str) -> float:
        frequency = len(self.postings.get(token, ()))
        return math.log1p((len(self.normalizers) - frequency + 0.5) / (frequency + 0.5))

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.normalizers))
        for token in sorted(set(terms(query))):
            weight = self.idf(token)
            postings = self.postings.get(token, ())
            if not postings:
                continue
            indices, frequencies = np.asarray(postings, dtype=np.intp).T
            scores[indices] += weight * frequencies * 2.2 / (frequencies + self.normalizers[indices])
        return scores


class SearchIndex:
    def __init__(self, corpus: Corpus, vectors: np.ndarray | None = None,
                 encode_query: Callable[[str], np.ndarray] | None = None):
        self.corpus = corpus
        self.sparse = SparseIndex(corpus.passages)
        self.vectors = vectors
        self.encode_query = encode_query

    def rank(self, query: str, filters: Filters, methods: tuple[str, ...] = METHODS) -> dict[str, list[Hit]]:
        if not methods or any(method not in METHODS for method in methods):
            raise ValueError('Choose Sparse, Dense, or Hybrid.')
        eligible = np.asarray([i for i, passage in enumerate(self.corpus.passages) if filters.allows(passage.record)],
                              dtype=np.intp)
        if not eligible.size or not query.strip():
            return {method: [] for method in methods}
        scored: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        if 'Sparse' in methods or 'Hybrid' in methods:
            sparse_scores = self.sparse.scores(query)[eligible]
            order = np.argsort(-sparse_scores, kind='stable')
            order = order[sparse_scores[order] > 0]
            scored['Sparse'] = (eligible[order], sparse_scores[order])
        if 'Dense' in methods or 'Hybrid' in methods:
            if self.vectors is None or self.encode_query is None:
                raise ValueError('Prepare the dense index before using Dense or Hybrid search.')
            dense_scores = (self.vectors @ self.encode_query(query))[eligible]
            order = np.argsort(-dense_scores, kind='stable')
            scored['Dense'] = (eligible[order], dense_scores[order])
        if 'Hybrid' in methods:
            fused = np.zeros(len(self.corpus.passages))
            for indices, _ in scored.values():
                fused[indices] += 1 / (RRF_CONSTANT + np.arange(1, indices.size + 1))
            order = np.argsort(-fused[eligible], kind='stable')
            scored['Hybrid'] = (eligible[order], fused[eligible[order]])
        return {
            method: [Hit(self.corpus.passages[index], float(score)) for index, score in zip(*scored[method])]
            for method in methods
        }
