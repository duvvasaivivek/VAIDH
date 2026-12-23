"""Select a retrieval refinement on held-out sources and compare the frozen setting."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from vaidh.evaluate_search import mean_metrics, passage_location, public_cases, score
from vaidh.relevance import read_pairs
from vaidh.reranker import RelevanceFeatures, load_models, write_json
from vaidh.retrieval_refinement import (CANDIDATE_POLICIES, PROFILE_PATH, PUBLIC_PATH, REFINED_METHOD, RERANK_WEIGHTS,
                                        Profile, blend, candidate_pool, score_pool)
from vaidh.search import Corpus, Filters, Passage
from vaidh.search_index import load_corpus, open_index
from vaidh.short_windows import ShortWindowIndex


DEVELOPMENT_PATH = Path('annotations/retrieval-dev.json')
VALIDATION_PATH = Path('.vaidh/retrieval-refinement/window-validation.json')
ORIGINAL = 'Frozen Phase 4 reranker'


def _reference(passage: Passage) -> dict:
    return {'document_id': passage.record.document_id, 'text_sha256': passage.record.text_sha256,
            'offset_start': passage.start, 'offset_end': passage.end}


def _development_cases(root: Path, corpus: Corpus) -> list[tuple[str, str, list[dict]]]:
    validation: dict[str, tuple[str, str, list[dict]]] = {}
    for pair in read_pairs(root, corpus):
        if pair.partition == 'validation' and pair.label:
            case = validation.setdefault(pair.question_id, (pair.question_id, pair.question, []))
            case[2].append(_reference(pair.passage))
    splits = {row['document_id']: row for row in map(json.loads, (root / 'data/clean_corpus/splits.jsonl')
                                                     .read_text(encoding='utf-8').splitlines())}
    annotated = json.loads((root / DEVELOPMENT_PATH).read_text(encoding='utf-8'))
    for row in annotated:
        document = row['document_id']
        record = corpus.records[document]
        split = splits[document]
        start, end = row['span']
        if (split['split'] != 'dev' or row['case_family_id'] != split['case_family_id']
                or row['text_sha256'] != record.text_sha256 or not 0 <= start < end <= len(record.text)
                or row['id'] in validation or not row['question'].strip() or not row['reason'].strip()):
            raise ValueError(f"Invalid independent development case {row['id']}.")
        validation[row['id']] = (row['id'], row['question'], [_reference(Passage(record, start, end))])
    return list(validation.values())


def _order(hits) -> list[dict]:
    return [dict(passage_location(hit.passage), score=hit.score, rank=rank)
            for rank, hit in enumerate(hits, 1)]


def evaluate(root: Path) -> dict:
    corpus = load_corpus(root)
    models = load_models(root, corpus)
    model = models.variants[models.preferred]
    index = open_index(root, corpus)
    windows = ShortWindowIndex(root, corpus)
    features = RelevanceFeatures(index)
    trials = {Profile(policy, weight): [] for policy in CANDIDATE_POLICIES for weight in RERANK_WEIGHTS}
    validation = _development_cases(root, corpus)
    for case_id, question, references in validation:
        ranked = index.rank(question, Filters(court='Supreme Court of India'))
        window_scores = windows.contributions(question, ranked['Hybrid'], index)
        for policy in CANDIDATE_POLICIES:
            pool = candidate_pool(policy, question, ranked, index, window_scores)
            reordered = score_pool(question, pool, features, model)
            coverage = score(pool, references, k=len(pool))['recall_at_5']
            for weight in RERANK_WEIGHTS:
                metrics = score(blend(pool, reordered, weight), references)
                trials[Profile(policy, weight)].append({'case': case_id, 'pool_recall': coverage, **metrics})
    summary = {profile: dict(mean_metrics(rows), pool_recall=mean(row['pool_recall'] for row in rows))
               for profile, rows in trials.items()}
    # Keep development Recall@5 first, MRR@5 second, then prefer recoverable pool coverage.
    selected = max(summary, key=lambda profile: tuple(summary[profile][key]
                   for key in ('recall_at_5', 'mrr_at_5', 'pool_recall')))
    freeze = {'profile': asdict(selected), 'corpus_fingerprint': corpus.fingerprint, 'models_sha256': models.digest,
              'development_cases': len(validation), 'validation': summary[selected],
              'original_hybrid_validation': summary[Profile('hybrid', 0.0)],
              'original_reranker_validation': summary[Profile('hybrid', 1.0)]}
    write_json(root / VALIDATION_PATH, dict(freeze, trials=[{'profile': asdict(profile), 'mean': summary[profile],
                                                            'cases': rows} for profile, rows in trials.items()]))
    write_json(root / PROFILE_PATH, freeze)
    profile_digest = sha256((root / PROFILE_PATH).read_bytes()).hexdigest()
    print(json.dumps(freeze, indent=2), flush=True)

    public = []
    for row, question, filters, references in public_cases(root, corpus):
        ranked = index.rank(question, filters)
        baseline = candidate_pool('hybrid', question, ranked, index)
        original = score_pool(question, baseline, features, model)
        window_scores = windows.contributions(question, ranked['Hybrid'], index)
        pool = candidate_pool(selected.candidates, question, ranked, index, window_scores)
        refined = blend(pool, score_pool(question, pool, features, model), selected.rerank_weight)
        methods = {'Hybrid': baseline, ORIGINAL: original, REFINED_METHOD: refined}
        public.append({'query_id': row['query_id'], 'filters': asdict(filters),
                       'methods': {name: dict(score(hits, references), order=_order(hits)) for name, hits in methods.items()},
                       'pool_recall': {'Hybrid': score(baseline, references, k=len(baseline))['recall_at_5'],
                                       REFINED_METHOD: score(pool, references, k=len(pool))['recall_at_5']}})
    results = {'profile_sha256': profile_digest, 'profile': asdict(selected), 'graph': 'off', 'cases': public,
               'mean': {method: mean_metrics([case['methods'][method] for case in public])
                        for method in ('Hybrid', ORIGINAL, REFINED_METHOD)},
               'mean_pool_recall': {method: mean(case['pool_recall'][method] for case in public)
                                    for method in ('Hybrid', REFINED_METHOD)}}
    write_json(root / PUBLIC_PATH, results)
    print(json.dumps({'public': results['mean'], 'pool_recall': results['mean_pool_recall']}, indent=2))
    return results


if __name__ == '__main__':
    evaluate(Path(__file__).resolve().parents[1])
