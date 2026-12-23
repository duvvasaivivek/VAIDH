"""Train and freeze passage scorers using whole-family validation."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from vaidh.relevance import Pair, read_pairs, write_pairs
from vaidh.reranker import (FEATURE_VERSION, MODELS_PATH, TRAINING_PATH, VARIANTS,
                            RelevanceFeatures, RelevanceModel, write_json)
from vaidh.search_index import MODEL_REVISION, load_corpus, open_index


REGULARIZATION_GRID = (0.1, 1.0, 10.0)


def _fit(matrix: np.ndarray, labels: np.ndarray, feature_names: tuple[str, ...], c: float) -> RelevanceModel:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    inputs = matrix[:, :len(feature_names)]
    scaler = StandardScaler().fit(inputs)
    classifier = LogisticRegression(C=c, solver='lbfgs', max_iter=500).fit(scaler.transform(inputs), labels)
    weights = classifier.coef_[0] / scaler.scale_
    intercept = float(classifier.intercept_[0] - weights @ scaler.mean_)
    return RelevanceModel(feature_names, tuple(float(weight) for weight in weights), intercept)


def _groups(pairs: list[Pair]) -> dict[str, list[int]]:
    questions: dict[str, list[int]] = defaultdict(list)
    for index, pair in enumerate(pairs):
        questions[pair.question_id].append(index)
    return questions


def _validation(model: RelevanceModel, matrix: np.ndarray, pairs: list[Pair], groups: dict[str, list[int]]) -> dict:
    scores = model.scores(matrix)
    results = []
    for question_id, indices in groups.items():
        if pairs[indices[0]].partition != 'validation':
            continue
        ranks = sorted(indices, key=lambda index: (-scores[index], pairs[index].passage.key))
        rr = next((1 / rank for rank, index in enumerate(ranks[:5], 1) if pairs[index].label), 0.0)
        results.append({'question_id': question_id, 'mrr_at_5': rr, 'order': [
            {'document_id': pairs[index].passage.record.document_id, 'start': pairs[index].passage.start,
             'end': pairs[index].passage.end, 'label': pairs[index].label, 'score': float(scores[index])}
            for index in ranks
        ]})
    return {'mrr_at_5': mean(row['mrr_at_5'] for row in results), 'questions': results}


def dataset_summary(pairs: list[Pair]) -> dict:
    result = {}
    for partition in ('train', 'validation'):
        rows = [pair for pair in pairs if pair.partition == partition]
        result[partition] = {
            'pairs': len(rows), 'questions': len({pair.question_id for pair in rows}),
            'families': sorted({pair.family for pair in rows}),
            'hard_negatives': sum(pair.kind == 'hard_negative' for pair in rows),
        }
    return result


def train(root: Path, prepare_only: bool = False) -> dict:
    corpus = load_corpus(root)
    pairs = read_pairs(root, corpus)
    pairs_path = write_pairs(root, pairs)
    summary = dataset_summary(pairs)
    print(json.dumps(summary, indent=2), flush=True)
    print(f'Checked source passages saved to {pairs_path}', flush=True)
    if prepare_only:
        return summary

    index = open_index(root, corpus)
    feature_extractor = RelevanceFeatures(index)
    groups = _groups(pairs)
    matrix = np.empty((len(pairs), len(VARIANTS['lexical_dense'])), dtype=np.float64)
    for positions in groups.values():
        question = pairs[positions[0]].question
        matrix[positions] = feature_extractor.matrix(question, [pairs[i].passage for i in positions], dense=True)
    train_mask = np.asarray([pair.partition == 'train' for pair in pairs])
    labels = np.asarray([pair.label for pair in pairs], dtype=np.int64)

    trials = []
    for c in REGULARIZATION_GRID:
        fits = {name: _fit(matrix[train_mask], labels[train_mask], features, c)
                for name, features in VARIANTS.items()}
        scores = {name: _validation(model, matrix, pairs, groups) for name, model in fits.items()}
        trials.append({'c': c, 'mean_validation_mrr': mean(row['mrr_at_5'] for row in scores.values()),
                       'variants': scores})
    selected = max(trials, key=lambda row: (row['mean_validation_mrr'], -row['c']))
    # Both configurations use the same C. A tie between the models favors fewer inputs.
    preferred = max(VARIANTS, key=lambda name: (selected['variants'][name]['mrr_at_5'], -len(VARIANTS[name])))
    final_models = {name: _fit(matrix[train_mask], labels[train_mask], features, selected['c'])
                    for name, features in VARIANTS.items()}
    model_data = {
        'feature_version': FEATURE_VERSION, 'corpus_fingerprint': corpus.fingerprint,
        'minilm_revision': MODEL_REVISION, 'pairs_sha256': sha256(pairs_path.read_bytes()).hexdigest(),
        'preferred': preferred, 'regularization_c': selected['c'],
        'validation_mrr_at_5': {name: row['mrr_at_5'] for name, row in selected['variants'].items()},
        'models': {name: asdict(model) for name, model in final_models.items()},
    }
    write_json(root / TRAINING_PATH, {'dataset': summary, 'objective': 'L2-regularized binary logistic loss',
                                    'selection': 'Shared C by mean MRR@5 across variants, then variant by MRR@5',
                                    'trials': trials, 'model': model_data})
    write_json(root / MODELS_PATH, model_data)
    print(f'Frozen both rerankers. Validation selected {preferred} at C={selected["c"]}.')
    return model_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Check and export annotations without loading MiniLM.')
    args = parser.parse_args()
    try:
        train(Path(__file__).resolve().parents[1], prepare_only=args.prepare_only)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Reranker preparation failed: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
