"""Candidate selection and rank fusion for the held-out retrieval experiment."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from vaidh.reranker import POOL_SIZE, RelevanceFeatures, RelevanceModel, rerank
from vaidh.search import RRF_CONSTANT, Corpus, Hit, SearchIndex, terms


WINDOW_POLICIES = ('short_windows', 'hybrid_with_windows')
CANDIDATE_POLICIES = ('hybrid', 'lexical_weighted', 'focused', 'source_diverse', *WINDOW_POLICIES)
RERANK_WEIGHTS = (0.0, 0.25, 0.50, 0.75, 1.0)
REFINED_METHOD = 'Refined Hybrid'
PROFILE_PATH = Path('.vaidh/retrieval-refinement/window-profile.json')
PUBLIC_PATH = Path('.vaidh/retrieval-refinement/window-public.json')
CANDIDATE_LABELS = {
    'hybrid': 'Hybrid candidates', 'lexical_weighted': 'Keyword-weighted Hybrid candidates',
    'focused': 'Proximity-weighted Hybrid candidates', 'source_diverse': 'Source-diverse Hybrid candidates',
    'short_windows': 'Short evidence windows', 'hybrid_with_windows': 'Hybrid and short evidence windows',
}


@dataclass(frozen=True)
class Profile:
    candidates: str
    rerank_weight: float


def load_profile(root: Path, corpus: Corpus, models_digest: str) -> Profile:
    row = json.loads((root / PROFILE_PATH).read_text(encoding='utf-8'))
    profile = Profile(**row['profile'])
    if (row['corpus_fingerprint'] != corpus.fingerprint or row['models_sha256'] != models_digest
            or profile.candidates not in CANDIDATE_POLICIES or profile.rerank_weight not in RERANK_WEIGHTS):
        raise ValueError('The refinement profile does not match the active corpus and reranker.')
    return profile


def _weighted_order(baseline: list[Hit], additions: dict[tuple, float]) -> list[Hit]:
    updated = (Hit(hit.passage, hit.score + additions.get(hit.passage.key, 0.0)) for hit in baseline)
    return sorted(updated, key=lambda hit: -hit.score)


def _focused_order(question: str, ranked: dict[str, list[Hit]], index: SearchIndex) -> list[Hit]:
    query = terms(question)
    weights = {token: index.sparse.idf(token) for token in dict.fromkeys(query)}
    total_weight = sum(weights.values()) or 1.0
    phrases = set(zip(query, query[1:]))
    candidates = {hit.passage.key: hit for method in ('Hybrid', 'Sparse', 'Dense') for hit in ranked[method][:100]}
    focused = []
    for hit in candidates.values():
        tokens = terms(hit.passage.text)
        best = 0.0
        for start in range(0, len(tokens), 20):
            window = tokens[start:start + 40]
            coverage = sum(weights.get(token, 0.0) for token in sorted(set(window))) / total_weight
            phrase_hits = len(phrases.intersection(zip(window, window[1:])))
            best = max(best, coverage + 0.20 * phrase_hits / max(1, len(phrases)))
        if best:
            focused.append((best, hit.passage.key))
    focused.sort(key=lambda entry: -entry[0])
    additions = {key: 0.75 / (RRF_CONSTANT + rank) for rank, (_, key) in enumerate(focused, 1)}
    return _weighted_order(ranked['Hybrid'], additions)


def _diverse_pool(baseline: list[Hit]) -> list[Hit]:
    selected = baseline[:5]
    counts = Counter(hit.passage.record.document_id for hit in selected)
    overflow = []
    for hit in baseline[5:]:
        document = hit.passage.record.document_id
        if counts[document] >= 3:
            overflow.append(hit)
            continue
        selected.append(hit)
        counts[document] += 1
        if len(selected) == POOL_SIZE:
            return selected
    return (selected + overflow)[:POOL_SIZE]


def candidate_pool(policy: str, question: str, ranked: dict[str, list[Hit]], index: SearchIndex,
                   window_scores: dict[tuple, float] | None = None) -> list[Hit]:
    baseline = ranked['Hybrid']
    if policy == 'lexical_weighted':
        additions = {hit.passage.key: 1 / (RRF_CONSTANT + rank) for rank, hit in enumerate(ranked['Sparse'], 1)}
        return _weighted_order(baseline, additions)[:POOL_SIZE]
    if policy == 'focused':
        return _focused_order(question, ranked, index)[:POOL_SIZE]
    if policy == 'source_diverse':
        return _diverse_pool(baseline)
    if policy in WINDOW_POLICIES:
        if window_scores is None:
            raise ValueError('Build and load the short evidence window index first.')
        if policy == 'short_windows':
            hits = (Hit(hit.passage, window_scores[hit.passage.key]) for hit in baseline)
            return sorted(hits, key=lambda hit: -hit.score)[:POOL_SIZE]
        additions = {key: 0.75 * value for key, value in window_scores.items()}
        return _weighted_order(baseline, additions)[:POOL_SIZE]
    if policy != 'hybrid':
        raise ValueError('Unknown candidate policy.')
    return baseline[:POOL_SIZE]


def blend(pool: list[Hit], reordered: list[Hit], weight: float) -> list[Hit]:
    if weight == 0:
        return pool
    if weight == 1:
        return reordered
    learned_ranks = {hit.passage.key: rank for rank, hit in enumerate(reordered, 1)}
    combined = [Hit(hit.passage, (1 - weight) / (RRF_CONSTANT + rank)
                    + weight / (RRF_CONSTANT + learned_ranks[hit.passage.key]))
                for rank, hit in enumerate(pool, 1)]
    return sorted(combined, key=lambda hit: -hit.score)


def score_pool(question: str, pool: list[Hit], features: RelevanceFeatures, model: RelevanceModel) -> list[Hit]:
    matrix = features.matrix(question, [hit.passage for hit in pool], dense='minilm_cosine' in model.features)
    return rerank(pool, model, matrix)
