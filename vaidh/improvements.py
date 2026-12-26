"""Isolated development-selected retrieval and meeting experiments."""
import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from vaidh.meetings import CONTEXT, LABELS, load_split, write_json
from vaidh.search import Filters, Hit

HOME = Path('.vaidh/improvements')


def improved_pool(ranked, windows, budget):
    scores, passages = {}, {}
    orders = [ranked['Sparse'], ranked['Dense']]
    orders.append(sorted(ranked['Hybrid'], key=lambda h: -windows[h.passage.key]))
    for order in orders:
        for rank, hit in enumerate(order, 1):
            key = hit.passage.key
            passages[key] = hit.passage
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
    return [Hit(passages[k], scores[k]) for k in sorted(scores, key=lambda k: (-scores[k], k))[:budget]]


def search(root, expanded=False):
    from vaidh.evaluate_refinement import _development_cases
    from vaidh.evaluate_search import public_cases, score, mean_metrics
    from vaidh.reranker import RelevanceFeatures, load_models
    from vaidh.retrieval_refinement import blend, score_pool
    from vaidh.search_index import load_corpus, open_index
    from vaidh.short_windows import ShortWindowIndex
    corpus = load_corpus(root)
    index = open_index(root, corpus)
    windows = ShortWindowIndex(root, corpus)
    models = load_models(root, corpus)
    features, model = RelevanceFeatures(index), models.variants[models.preferred]
    policies = ('fusion','focused','diverse') if expanded else ('fusion',)
    trials = {(policy, budget, weight): [] for policy in policies for budget in (20, 50, 100) for weight in (0.5, 1.0)}
    baseline = []
    for case_id, question, references in _development_cases(root, corpus):
        ranked = index.rank(question, Filters(court='Supreme Court of India'))
        contributions = windows.contributions(question, ranked['Hybrid'], index)
        baseline.append(score(ranked['Hybrid'], references))
        for policy in policies:
            for budget in (20, 50, 100):
                pool = next_pool(policy, ranked, contributions, budget, question, index)
                learned = score_pool(question, pool, features, model)
                for weight in (0.5, 1.0):
                    trials[policy, budget, weight].append(dict(score(blend(pool, learned, weight), references),
                        pool_recall=score(pool, references, len(pool))['recall_at_5']))
    summary = {key: dict(mean_metrics(rows), pool_recall=mean(r['pool_recall'] for r in rows)) for key, rows in trials.items()}
    original = mean_metrics(baseline)
    eligible = [k for k in summary if summary[k]['recall_at_5'] >= original['recall_at_5']
                and summary[k]['mrr_at_5'] > original['mrr_at_5']]
    selected = max(eligible or list(summary), key=lambda k: (summary[k]['pool_recall'], summary[k]['recall_at_5'], summary[k]['mrr_at_5'], -k[1]))
    promote = summary[selected]['recall_at_5'] >= original['recall_at_5'] and summary[selected]['mrr_at_5'] > original['mrr_at_5']
    profile = {'policy': selected[0], 'budget': selected[1], 'weight': selected[2], 'development': summary[selected], 'baseline': original,
               'promoted': promote, 'corpus_fingerprint': corpus.fingerprint, 'models_digest': models.digest}
    stem = 'search-next' if expanded else 'search'
    write_json(root / HOME / f'{stem}-profile.json', profile)  # Freeze before public scoring.
    if expanded and promote:
        original_profile = root / HOME / 'search-profile.json'
        archive_profile = root / HOME / 'search-first-profile.json'
        if original_profile.is_file() and not archive_profile.exists():
            write_json(archive_profile, json.loads(original_profile.read_text()))
        write_json(root / HOME / 'search-profile.json', profile)
    results = []
    for row, question, filters, references in public_cases(root, corpus):
        ranked = index.rank(question, filters)
        pool = next_pool(selected[0], ranked, windows.contributions(question, ranked['Hybrid'], index), selected[1], question, index)
        hits = blend(pool, score_pool(question, pool, features, model), selected[2])
        results.append({'query_id': row['query_id'], **score(hits, references),
                        'pool_recall': score(pool, references, len(pool))['recall_at_5'],
                        'order': [list(h.passage.key) for h in hits]})
    write_json(root / HOME / f'{stem}-evaluation.json', {'profile': profile,
        'trials': [{'policy':p,'budget': b, 'weight': w, **v} for (p,b,w), v in summary.items()],
        'cases': results, 'mean': mean_metrics(results)})
    print(json.dumps(profile), flush=True)


def next_pool(policy, ranked, windows, budget, question, index):
    if policy == 'focused':
        from vaidh.retrieval_refinement import _focused_order
        return _focused_order(question, ranked, index)[:budget]
    pool = improved_pool(ranked, windows, len(ranked['Hybrid']) if policy == 'diverse' else budget)
    if policy != 'diverse':
        return pool
    counts, chosen, overflow = {}, [], []
    for hit in pool:
        key = hit.passage.record.document_id
        if counts.get(key, 0) >= 3:
            overflow.append(hit)
        else:
            chosen.append(hit)
            counts[key] = counts.get(key, 0) + 1
    return (chosen + overflow)[:budget]


def meeting_worker(root, strategy):
    from vaidh.train_meetings import train
    if strategy == 'turns':
        CONTEXT['strategy'] = 'turns'
    train(root, device='cuda' if __import__('torch').cuda.is_available() else 'cpu',
          output_dir=root / HOME / strategy)


def meeting(root):
    from vaidh.meeting_model import metrics, predict, tokenize
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    original = json.loads((root / '.vaidh/meetings/training.json').read_text())
    trials = {}
    for strategy in ('spans', 'turns'):
        subprocess.run([sys.executable, '-X', 'utf8', '-u', '-m', 'vaidh.improvements', '--worker', strategy],
                       cwd=root, check=True)
        trials[strategy] = json.loads((root / HOME / strategy / 'training.json').read_text())
    selected = max(trials, key=lambda s: (trials[s]['selected_dev_macro_f1'], s == 'spans'))
    promote = trials[selected]['selected_dev_macro_f1'] > original['selected_dev_macro_f1']
    profile = {'strategy': selected, 'promoted': promote, 'baseline_dev_macro_f1': original['selected_dev_macro_f1'],
               'selected_dev_macro_f1': trials[selected]['selected_dev_macro_f1'], 'context': trials[selected]['context'],
               'directory': (HOME / selected).as_posix(), 'trials': {k: v['selected_dev_macro_f1'] for k,v in trials.items()}}
    write_json(root / HOME / 'meeting-profile.json', profile)  # Selection uses dev, never public scores.
    CONTEXT.clear()
    CONTEXT.update(profile['context'])
    meetings, targets = load_split(root, 'public_eval')
    path = root / HOME / selected / 'model'
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
    predictions, confidence = predict(model, tokenize(tokenizer, meetings))
    report = dict(metrics([x for group in targets for x in group], predictions), profile=profile)
    report['predictions'] = [{'meeting_id': m.meeting_id, 'span_id': s.span_id, 'prediction': LABELS[p], 'confidence': c}
        for (m,s),p,c in zip([(m,s) for m in meetings for s in m.spans], predictions, confidence)]
    write_json(root / HOME / 'meeting-evaluation.json', report)
    print(json.dumps(profile), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('spans', 'turns'))
    parser.add_argument('--task', choices=('search', 'meeting'), default='search')
    parser.add_argument('--expanded', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.worker:
        meeting_worker(root, args.worker)
    elif args.task == 'meeting':
        meeting(root)
    else:
        search(root, args.expanded)
