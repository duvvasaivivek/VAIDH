"""Validate reviewed question–passage labels and materialize exact source text."""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from vaidh.search import Corpus, Passage


ANNOTATIONS_PATH = Path('annotations/relevance.json')
PAIRS_PATH = Path('.vaidh/reranker/relevance-pairs.jsonl')
QUOTE_WORDS = 12
_TOKEN = re.compile(r'\w+')


@dataclass(frozen=True)
class Pair:
    question_id: str
    question: str
    family: str
    partition: str
    passage: Passage
    kind: str
    reason: str

    @property
    def label(self) -> int:
        return int(self.kind == 'relevant')


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def _words(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


def _quotes(text: str) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[start:start + QUOTE_WORDS]) for start in range(len(words) - QUOTE_WORDS + 1)}


def read_pairs(root: Path, corpus: Corpus) -> list[Pair]:
    pack_splits = {row['document_id']: row for row in _rows(root / 'data/clean_corpus/splits.jsonl')}
    references = [ref for row in _rows(root / 'data/evaluation/retrieval_reference_passages.jsonl')
                  for ref in row['relevant_passages']]
    public_families = {row['case_family_id'] for row in pack_splits.values() if row['split'] == 'public_eval'}
    public_families.update(pack_splits[ref['document_id']]['case_family_id'] for ref in references)
    public_questions = {tuple(_words(row['question'])) for row in _rows(root / 'data/evaluation/retrieval_queries.jsonl')
                        if row.get('question')}
    public_quotes = set().union(*(_quotes(ref['exact_text']) for ref in references))
    groups = json.loads((root / ANNOTATIONS_PATH).read_text(encoding='utf-8'))
    seen_ids: set[str] = set()
    seen_questions: set[tuple[str, ...]] = set()
    partitions: dict[str, set[str]] = defaultdict(set)
    pairs: list[Pair] = []
    for group in groups:
        document_id = group['document_id']
        split = pack_splits[document_id]
        family = group['case_family_id']
        partition = group['partition']
        if (split['split'] != 'train' or split['case_family_id'] != family or family in public_families
                or partition not in ('train', 'validation')):
            raise ValueError(f'{document_id} is outside the permitted case-family split.')
        if corpus.records[document_id].text_sha256 != group['text_sha256']:
            raise ValueError(f'The reviewed text version changed for {document_id}.')
        partitions[partition].add(family)
        indexed_passages = (corpus.passages[index] for index in corpus.by_document[document_id])
        passages = {(passage.start, passage.end): passage for passage in indexed_passages}
        for question in group['questions']:
            question_id, text = question['id'], question['question']
            words = tuple(_words(text))
            if not words or words in public_questions or words in seen_questions or question_id in seen_ids:
                raise ValueError(f'{question_id} is duplicated or matches a public question.')
            seen_ids.add(question_id)
            seen_questions.add(words)
            spans: set[tuple[int, int]] = set()
            kinds: set[str] = set()
            for row in question['pairs']:
                span = tuple(row['span'])
                kind, reason = row['kind'], row['reason'].strip()
                if span not in passages or span in spans or not reason or kind not in ('relevant', 'hard_negative', 'negative'):
                    raise ValueError(f'{question_id} has an invalid, duplicate, or unchecked passage.')
                passage = passages[span]
                if _quotes(passage.text) & public_quotes:
                    raise ValueError(f'{question_id} contains text quoted from a public reference: {span}.')
                spans.add(span)
                kinds.add(kind)
                pairs.append(Pair(question_id, text, family, partition, passage, kind, reason))
            if not {'relevant', 'hard_negative'} <= kinds:
                raise ValueError(f'{question_id} needs both a relevant passage and a checked hard negative.')
    train_questions = {pair.question_id for pair in pairs if pair.partition == 'train'}
    validation_questions = seen_ids - train_questions
    if (len(pairs) < 60 or len(train_questions) < 10 or len(partitions['train']) < 5
            or len(validation_questions) < 3 or len(partitions['validation']) < 2
            or partitions['train'] & partitions['validation']):
        raise ValueError('Relevance data does not meet the required row counts and whole-family holdout.')
    return pairs


def write_pairs(root: Path, pairs: list[Pair]) -> Path:
    path = root / PAIRS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as output:
        for pair in pairs:
            document, digest, start, end = pair.passage.key
            row = {'question_id': pair.question_id, 'question': pair.question, 'document_id': document,
                   'case_family_id': pair.family, 'partition': pair.partition, 'text_sha256': digest,
                   'offset_start': start, 'offset_end': end, 'exact_passage': pair.passage.text,
                   'label': pair.label, 'kind': pair.kind, 'reason': pair.reason}
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
    return path
