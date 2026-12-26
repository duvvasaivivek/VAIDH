"""Development-selected cross-encoder reranking; original experiments stay frozen."""
import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import mean
from threading import Lock

from vaidh.meetings import write_json
from vaidh.search import Hit, Filters

MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2'
HOME = Path('.vaidh/semantic-search')
METHOD = 'Semantic Hybrid'


def active_profile(root, corpus):
    try:
        profile = json.loads((root / HOME / 'profile.json').read_text())
        metadata = json.loads((root / HOME / 'model.json').read_text())
        if (profile['promoted'] and profile['corpus_fingerprint'] == corpus.fingerprint
                and profile['model'] == metadata and (root / HOME / 'model/model.safetensors').is_file()):
            return profile
    except (OSError,ValueError,KeyError):
        pass
    return None


def run_search(question, ranked, index, windows, scorer, profile):
    from vaidh.retrieval_refinement import blend
    pool = pools(question,ranked,windows.contributions(question,ranked['Hybrid'],index),index)[profile['policy']][:profile['budget']]
    return blend(pool,semantic_order(pool,scorer.scores(question,pool)),profile['weight'])


def download(root):
    import requests
    from huggingface_hub import snapshot_download
    response = requests.get(f'https://huggingface.co/api/models/{MODEL}', timeout=10)
    response.raise_for_status()
    revision = response.json()['sha']
    directory = root / HOME / 'model'
    snapshot_download(MODEL, revision=revision, local_dir=directory,
                      allow_patterns=['*.json', '*.txt', 'model.safetensors', 'README.md'])
    write_json(root / HOME / 'model.json', {'model': MODEL, 'revision': revision,
               'weights_sha256': sha256((directory / 'model.safetensors').read_bytes()).hexdigest()})


class SemanticScorer:
    def __init__(self, root, device='cpu'):
        from sentence_transformers import CrossEncoder
        import torch
        path = root / HOME / 'model'
        self.metadata = json.loads((root / HOME / 'model.json').read_text())
        if sha256((path / 'model.safetensors').read_bytes()).hexdigest() != self.metadata['weights_sha256']:
            raise ValueError('Semantic model checksum mismatch.')
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        self.model = CrossEncoder(str(path), device=device, max_length=512, local_files_only=True)
        self.lock = Lock()

    def scores(self, question, pool):
        if not pool:
            return {}
        with self.lock:
            scores = self.model.predict([(question, h.passage.record.title + '\n' + h.passage.text) for h in pool],
                                         batch_size=32, show_progress_bar=False)
        return {h.passage.key: float(score) for h, score in zip(pool, scores)}


def semantic_order(pool, scores):
    if not {h.passage.key for h in pool} <= set(scores):
        raise ValueError('Semantic scores must cover the supplied candidates.')
    return sorted([Hit(h.passage, scores[h.passage.key]) for h in pool], key=lambda h: (-h.score, h.passage.key))


def pools(question, ranked, contributions, index):
    from vaidh.improvements import next_pool
    focused = next_pool('focused', ranked, contributions, 200, question, index)
    fusion = next_pool('fusion', ranked, contributions, 200, question, index)
    scores, passages = {}, {}
    for order in (focused, fusion, ranked['Hybrid'][:200]):
        for rank, hit in enumerate(order, 1):
            key = hit.passage.key
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
            passages[key] = hit.passage
    union = [Hit(passages[k], scores[k]) for k in sorted(scores, key=lambda k: (-scores[k],k))[:200]]
    return {'focused': focused, 'union': union}


def evaluate(root, device):
    from vaidh.evaluate_refinement import _development_cases
    from vaidh.evaluate_search import public_cases, score, mean_metrics
    from vaidh.search_index import load_corpus, open_index
    from vaidh.short_windows import ShortWindowIndex
    from vaidh.retrieval_refinement import blend, score_pool
    from vaidh.improvements import next_pool
    from vaidh.reranker import load_models, RelevanceFeatures
    corpus = load_corpus(root)
    index, windows = open_index(root, corpus), ShortWindowIndex(root, corpus)
    scorer = SemanticScorer(root, device)
    models = load_models(root, corpus)
    features = RelevanceFeatures(index)
    incumbent = json.loads((root / '.vaidh/improvements/search-profile.json').read_text())
    trials = {(policy,budget,weight): [] for policy in ('focused','union')
              for budget in (50,100,200) for weight in (0.5,1.0)}
    baseline, development_predictions = [], []
    for identifier, question, refs in _development_cases(root, corpus):
        ranked = index.rank(question, Filters(court='Supreme Court of India'))
        contributions = windows.contributions(question, ranked['Hybrid'], index)
        candidates = pools(question, ranked, contributions, index)
        unique = {h.passage.key:h for pool in candidates.values() for h in pool}
        semantic = scorer.scores(question, list(unique.values()))
        old_pool = next_pool(incumbent.get('policy','fusion'), ranked, contributions, incumbent['budget'], question, index)
        baseline.append(score(blend(old_pool, score_pool(question, old_pool, features, models.variants[models.preferred]), incumbent['weight']), refs))
        for policy, pool in candidates.items():
            for budget in (50,100,200):
                subset = pool[:budget]
                reranked = semantic_order(subset, semantic)
                for weight in (0.5,1.0):
                    trials[policy,budget,weight].append(dict(score(blend(subset,reranked,weight), refs),
                        pool_recall=score(subset,refs,len(subset))['recall_at_5']))
        development_predictions.append({'id': identifier, 'scores': [{'key':list(k),'score':v} for k,v in semantic.items()]})
        print(f'Development {identifier} scored', flush=True)
    summary = {key:dict(mean_metrics(rows),pool_recall=mean(r['pool_recall'] for r in rows)) for key,rows in trials.items()}
    old = mean_metrics(baseline)
    selected = max(summary, key=lambda k:(summary[k]['recall_at_5'], summary[k]['mrr_at_5'], -k[1], k[2]))
    metrics = summary[selected]
    promote = metrics['recall_at_5'] >= old['recall_at_5'] and metrics['mrr_at_5'] > old['mrr_at_5']
    profile = {'policy':selected[0], 'budget':selected[1], 'weight':selected[2], 'development':metrics,
               'incumbent_development':old, 'promoted':promote, 'corpus_fingerprint':corpus.fingerprint,
               'model':scorer.metadata, 'graph':'off', 'matching':'Same document/hash and at least 50% reference span coverage'}
    write_json(root / HOME / 'profile.json', profile)  # Freeze selection before public cases are loaded.
    write_json(root / HOME / 'development.json', {'profile':profile,
        'trials':[dict(policy=p,budget=b,weight=w,**v) for (p,b,w),v in summary.items()],
        'predictions':development_predictions})
    print('Frozen profile: '+json.dumps(profile), flush=True)
    results = []
    for row, question, filters, refs in public_cases(root, corpus):
        started = time.perf_counter()
        ranked = index.rank(question,filters)
        contributions = windows.contributions(question,ranked['Hybrid'],index)
        pool = pools(question,ranked,contributions,index)[selected[0]][:selected[1]]
        ordered = blend(pool,semantic_order(pool,scorer.scores(question,pool)),selected[2])
        results.append({'query_id':row['query_id'], **score(ordered,refs),
                        'pool_recall':score(pool,refs,len(pool))['recall_at_5'],
                        'seconds':time.perf_counter()-started,
                        'order':[{'key':list(h.passage.key),'score':h.score} for h in ordered]})
    report = {'profile':profile,'cases':results,'mean':mean_metrics(results),
              'mean_pool_recall':mean(r['pool_recall'] for r in results),
              'latency_device':device, 'mean_seconds':mean(r['seconds'] for r in results),
              'limitations':'25 repeatedly used development questions and ten public cases are small, exposed sets. '
                            'Scores do not establish generalization; new independent tests are needed.'}
    write_json(root / HOME / 'evaluation.json', report)
    print(json.dumps({'mean':report['mean'],'promoted':promote}),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if args.download:
        download(root)
    evaluate(root,args.device)
