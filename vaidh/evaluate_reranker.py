"""Compare frozen rerankers on one unchanged Hybrid pool per public query."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from vaidh.evaluate_search import mean_metrics, passage_location, public_cases, score
from vaidh.reranker import (EVALUATION_PATH, POOL_SIZE, VARIANT_LABELS, RelevanceFeatures,
                            load_models, rerank, write_json)
from vaidh.search import Hit
from vaidh.search_index import load_corpus, open_index


def _order(hits: list[Hit]) -> list[dict]:
    return [dict(passage_location(hit.passage), rank=rank, score=hit.score)
            for rank, hit in enumerate(hits, 1)]


def evaluate(root: Path) -> dict:
    corpus = load_corpus(root)
    models = load_models(root, corpus)
    index = open_index(root, corpus)
    features = RelevanceFeatures(index)
    rows = []
    for row, question, filters, references in public_cases(root, corpus):
        pool = index.rank(question, filters, ('Hybrid',))['Hybrid'][:POOL_SIZE]
        matrix = features.matrix(question, [hit.passage for hit in pool], dense=True)
        ranked = {'Hybrid': pool, **{VARIANT_LABELS[name]: rerank(pool, model, matrix)
                                    for name, model in models.variants.items()}}
        rows.append({
            'query_id': row['query_id'], 'question_sha256': sha256(question.encode()).hexdigest(),
            'filters': asdict(filters), 'pool_size': len(pool),
            'pool_reference_recall': score(pool, references, k=len(pool))['recall_at_5'],
            'methods': {method: dict(score(hits, references), order=_order(hits)) for method, hits in ranked.items()},
        })
    methods = ('Hybrid', *VARIANT_LABELS.values())
    return {'corpus_fingerprint': corpus.fingerprint, 'models_sha256': models.digest,
            'preferred': VARIANT_LABELS[models.preferred], 'maximum_pool_size': POOL_SIZE, 'graph': 'off',
            'matching': 'Same document ID and text hash, covering at least half the reference span',
            'cases': rows, 'mean': {method: mean_metrics([row['methods'][method] for row in rows]) for method in methods}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        report = evaluate(root)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Reranker evaluation failed: {error}\n')
    write_json(root / EVALUATION_PATH, report)
    print(json.dumps({'preferred': report['preferred'], 'mean': report['mean']}, indent=2))
    print(f'Saved per-question scores and fixed-pool orders to {root / EVALUATION_PATH}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
