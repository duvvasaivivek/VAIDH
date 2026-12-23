"""Evaluate frozen retrieval settings on the ten supplied public cases."""

import argparse
import json
from pathlib import Path
from statistics import mean

from vaidh.answers import cited_answer, petition_question
from vaidh.documents import Catalog, DocumentKey
from vaidh.legal_graph import GRAPH_CASES, LegalGraph
from vaidh.pdf import extract_page
from vaidh.search import METHODS, Corpus, Filters, Hit, Passage
from vaidh.search_index import load_corpus, open_index


REPORT_PATH = Path('.vaidh/search-evaluation.json')
REFERENCE_OVERLAP = 0.50


def score(hits: list[Hit], references: list[dict], k: int = 5) -> dict[str, float]:
    found = set()
    first = 0
    for rank, hit in enumerate(hits[:k], 1):
        passage = hit.passage
        for index, reference in enumerate(references):
            if (passage.record.document_id != reference['document_id']
                    or passage.record.text_sha256 != reference['text_sha256']):
                continue
            length = reference['offset_end'] - reference['offset_start']
            overlap = min(passage.end, reference['offset_end']) - max(passage.start, reference['offset_start'])
            if length > 0 and overlap >= REFERENCE_OVERLAP * length:
                found.add(index)
                first = first or rank
    return {'recall_at_5': len(found) / len(references) if references else 0.0,
            'mrr_at_5': 1 / first if first else 0.0}


def passage_location(passage: Passage) -> dict:
    document, digest, start, end = passage.key
    return {'document_id': document, 'text_sha256': digest, 'start': start, 'end': end,
            'pdf_pages': list(passage.pages)}


def _results(hits: list[Hit]) -> list[dict]:
    return [dict(passage_location(hit.passage), rank=rank, retrieval_score=hit.score)
            for rank, hit in enumerate(hits[:5], 1)]


def mean_metrics(rows: list[dict]) -> dict[str, float]:
    return {key: mean(row[key] for row in rows) for key in ('recall_at_5', 'mrr_at_5')}


def public_cases(root: Path, corpus: Corpus):
    catalog = Catalog(root)
    queries = [json.loads(line) for line in catalog.read_input('data/evaluation/retrieval_queries.jsonl').splitlines()]
    references = {
        row['query_id']: row['relevant_passages']
        for row in map(json.loads, catalog.read_input('data/evaluation/retrieval_reference_passages.jsonl').splitlines())
    }
    for items in references.values():
        for reference in items:
            record = corpus.records[reference['document_id']]
            span = record.text[reference['offset_start']:reference['offset_end']]
            if span != reference['exact_text'] or record.text_sha256 != reference['text_sha256']:
                raise ValueError(f'Reference passages no longer align with {record.document_id}.')

    for row in queries:
        if row['input_type'] == 'petition':
            key = DocumentKey(row['matter_id'], row['input_document_id'], 'v1')
            petition = catalog.get(key, row['matter_id'])
            question = petition_question(extract_page(petition, 1).text)
            if not question:
                raise ValueError('The petition did not yield a legal research question.')
        else:
            question = row['question']
        yield row, question, Filters.from_query(row), references[row['query_id']]


def evaluate(root: Path) -> dict:
    corpus = load_corpus(root)
    index = open_index(root, corpus)
    graph = LegalGraph(corpus)
    cases = []
    graph_cases = []
    for row, question, filters, expected in public_cases(root, corpus):
        query_id = row['query_id']
        ranked = index.rank(question, filters)
        results = {method: dict(score(ranked[method], expected), top_5=_results(ranked[method])) for method in METHODS}
        cases.append({'query_id': query_id, 'input_type': row['input_type'], 'results': results})
        if query_id in GRAPH_CASES:
            after, paths = graph.expand(question, filters, ranked['Hybrid'])
            graph_cases.append({
                'query_id': query_id,
                'off': dict(score(ranked['Hybrid'], expected), top_5=_results(ranked['Hybrid']),
                            answer=[passage_location(part.evidence) for part in cited_answer(question, ranked['Hybrid'], index.sparse)]),
                'on': dict(score(after, expected), top_5=_results(after),
                           answer=[passage_location(part.evidence) for part in cited_answer(
                               question, after, index.sparse, tuple(path.passage for path in paths))]),
                'paths': [{'section': path.section,
                           'from': passage_location(path.origin.evidence) if path.origin else None,
                           'to': passage_location(path.destination.evidence),
                           'result': passage_location(path.passage)} for path in paths],
            })
    return {
        'coverage': {'records': len(corpus.records), 'words': corpus.words, 'chunks': len(corpus.passages)},
        'corpus_fingerprint': corpus.fingerprint,
        'matching': 'Same document ID and text hash, covering at least half the reference span',
        'cases': cases,
        'mean': {method: mean_metrics([case['results'][method] for case in cases]) for method in METHODS},
        'graph': {
            'record_ids': graph.record_ids,
            'cases': graph_cases,
            'mean': {mode: mean_metrics([case[mode] for case in graph_cases]) for mode in ('off', 'on')},
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = evaluate(root)
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'coverage': data['coverage'], 'mean': data['mean'], 'graph_mean': data['graph']['mean']}, indent=2))
    print(f'Saved per-case rankings and graph paths to {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
