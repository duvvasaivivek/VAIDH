"""Feature extraction and inference for frozen passage relevance models."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from vaidh.search import Corpus, Hit, Passage, SearchIndex, terms
from vaidh.search_index import MODEL_REVISION


POOL_SIZE = 20
RERANKED_METHOD = 'Hybrid + reranker'
MODELS_PATH = Path('.vaidh/reranker/models.json')
TRAINING_PATH = Path('.vaidh/reranker/training.json')
EVALUATION_PATH = Path('.vaidh/reranker/evaluation.json')
FEATURE_VERSION = 1
FEATURE_NAMES = ('bm25', 'idf_coverage', 'term_density', 'minilm_cosine')
VARIANTS = {'lexical': FEATURE_NAMES[:-1], 'lexical_dense': FEATURE_NAMES}
VARIANT_LABELS = {'lexical': 'Hybrid + lexical reranker', 'lexical_dense': 'Hybrid + lexical + MiniLM reranker'}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as output:
            temporary_path = Path(output.name)
            json.dump(payload, output, indent=2, ensure_ascii=False, allow_nan=False)
            output.write('\n')
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


class RelevanceFeatures:
    def __init__(self, index: SearchIndex):
        self.index = index
        self.positions = {passage.key: position for position, passage in enumerate(index.corpus.passages)}

    def matrix(self, question: str, passages: list[Passage], *, dense: bool) -> np.ndarray:
        width = len(FEATURE_NAMES) if dense else len(FEATURE_NAMES) - 1
        if not passages:
            return np.empty((0, width), dtype=np.float64)
        positions = [self.positions[passage.key] for passage in passages]
        question_terms = frozenset(terms(question))
        weights = {term: self.index.sparse.idf(term) for term in sorted(question_terms)}
        total_weight = sum(weights.values()) or 1.0
        bm25 = self.index.sparse.scores(question)[positions]
        rows = []
        for raw_score, passage in zip(bm25, passages, strict=True):
            passage_terms = terms(passage.text)
            matched = question_terms.intersection(passage_terms)
            coverage = sum(weights[token] for token in sorted(matched)) / total_weight
            density = sum(token in question_terms for token in passage_terms) / max(1, len(passage_terms))
            rows.append((raw_score, coverage, density))
        features = np.asarray(rows, dtype=np.float64)
        if dense:
            if self.index.vectors is None or self.index.encode_query is None:
                raise ValueError('Prepare the MiniLM index before computing dense reranker features.')
            similarities = self.index.vectors[positions] @ self.index.encode_query(question)
            features = np.column_stack((features, similarities))
        return features


@dataclass(frozen=True)
class RelevanceModel:
    features: tuple[str, ...]
    weights: tuple[float, ...]
    intercept: float

    def scores(self, matrix: np.ndarray) -> np.ndarray:
        logits = matrix[:, :len(self.features)] @ self.weights + self.intercept
        return 1 / (1 + np.exp(-np.clip(logits, -700, 700)))


@dataclass(frozen=True)
class Models:
    preferred: str
    variants: dict[str, RelevanceModel]
    digest: str


def load_models(root: Path, corpus: Corpus) -> Models:
    raw = (root / MODELS_PATH).read_bytes()
    data = json.loads(raw)
    if (data['feature_version'] != FEATURE_VERSION or data['corpus_fingerprint'] != corpus.fingerprint
            or data['minilm_revision'] != MODEL_REVISION or data['preferred'] not in VARIANTS):
        raise ValueError('The frozen reranker does not match this index. Rerun vaidh.train_reranker.')
    variants = {}
    for name, features in VARIANTS.items():
        row = data['models'][name]
        weights = tuple(row['weights'])
        intercept = row['intercept']
        if tuple(row['features']) != features or len(weights) != len(features) or not np.isfinite((*weights, intercept)).all():
            raise ValueError('The frozen reranker parameters are invalid.')
        variants[name] = RelevanceModel(features, weights, intercept)
    return Models(data['preferred'], variants, sha256(raw).hexdigest())


def rerank(pool: list[Hit], model: RelevanceModel, matrix: np.ndarray) -> list[Hit]:
    result = [Hit(hit.passage, float(score)) for hit, score in zip(pool, model.scores(matrix), strict=True)]
    return sorted(result, key=lambda hit: -hit.score)
