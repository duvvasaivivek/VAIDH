"""Fixed-source scoring/window and redundancy ablations selected only on development data."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean

from vaidh.meetings import write_json
from vaidh.search import Hit, Filters
from vaidh.strong_search import HOME as SEMANTIC_HOME, SemanticScorer, pools, semantic_order

HOME = Path('.vaidh/logic-experiment')


def evidence_windows(text, words=80, stride=52):
    matches = list(re.finditer(r'\S+', text))
    if not matches:
        return []
    last = max(0,len(matches)-words)
    starts = list(dict.fromkeys([*range(0,last,stride),last]))
    return [text[matches[s].start():matches[min(s+words,len(matches))-1].end()] for s in starts]


def diversify(hits, overlap=None, per_document=None):
    """Stable reorder only: retain every candidate, deferring duplicates to the suffix."""
    chosen, deferred, counts = [], [], {}
    for hit in hits:
        passage = hit.passage
        identifier = passage.record.document_id
        duplicate = False
        if overlap is not None:
            for old in chosen:
                other = old.passage
                if identifier == other.record.document_id and passage.record.text_sha256 == other.record.text_sha256:
                    intersection = max(0,min(passage.end,other.end)-max(passage.start,other.start))
                    if intersection / min(passage.end-passage.start, other.end-other.start) > overlap:
                        duplicate = True
                        break
        if duplicate or (per_document is not None and counts.get(identifier,0) >= per_document):
            deferred.append(hit)
        else:
            chosen.append(hit)
            counts[identifier] = counts.get(identifier,0)+1
    return chosen + deferred


def score_variants(scorer, question, pool):
    import numpy as np
    pairs, mapping = [], []
    for hit in pool:
        passage = hit.passage
        mapping.append((passage.key,'plain',len(pairs)))
        pairs.append((question,passage.text))
        for text in evidence_windows(passage.text):
            mapping.append((passage.key,'window',len(pairs)))
            pairs.append((question,text))
    if not pool:
        return {mode:{} for mode in ('title','plain','window','mixed')}
    titled = scorer.scores(question,pool)
    with scorer.lock:
        scores = scorer.model.predict(pairs,batch_size=32,show_progress_bar=False)
    plain, window = {}, {}
    for key,kind,index in mapping:
        value = float(scores[index])
        if not np.isfinite(value):
            raise ValueError('Nonfinite semantic score.')
        if kind == 'plain':
            plain[key] = value
        else:
            window[key] = max(window.get(key,float('-inf')),value)
    # Ranks avoid mixing logits with differently scaled window maxima.
    orders = {mode:semantic_order(pool,values) for mode,values in [('plain',plain),('window',window)]}
    ranks = {mode:{h.passage.key:i for i,h in enumerate(order,1)} for mode,order in orders.items()}
    mixed = {h.passage.key:0.5/(60+ranks['plain'][h.passage.key])+0.5/(60+ranks['window'][h.passage.key]) for h in pool}
    return {'title':titled,'plain':plain,'window':window,'mixed':mixed}


def reordered(pool, variants, config):
    hits = semantic_order(pool,variants[config['scoring']])
    return diversify(hits,config['overlap'],config['per_document'])


def evaluate(root,device):
    from vaidh.evaluate_refinement import _development_cases
    from vaidh.evaluate_search import public_cases, score, mean_metrics
    from vaidh.search_index import load_corpus,open_index
    from vaidh.short_windows import ShortWindowIndex
    corpus = load_corpus(root)
    index, windows, scorer = open_index(root,corpus), ShortWindowIndex(root,corpus), SemanticScorer(root,device)
    incumbent = json.loads((root / SEMANTIC_HOME / 'profile.json').read_text())
    configs = [dict(scoring=mode,overlap=overlap,per_document=cap)
               for mode in ('title','plain','window','mixed')
               for overlap,cap in ((None,None),(0.2,None),(0.5,None),(None,2),(None,3))]
    trials = [[] for _ in configs]
    baselines, candidates_log = [], []
    for identifier,question,refs in _development_cases(root,corpus):
        ranked = index.rank(question,Filters(court='Supreme Court of India'))
        pool = pools(question,ranked,windows.contributions(question,ranked['Hybrid'],index),index)[incumbent['policy']][:incumbent['budget']]
        variants = score_variants(scorer,question,pool)
        baselines.append(score(semantic_order(pool,variants['title']),refs))
        for config,rows in zip(configs,trials):
            rows.append(dict(query_id=identifier,**score(reordered(pool,variants,config),refs)))
        candidates_log.append({'id':identifier,'candidates':[list(h.passage.key) for h in pool],
            'scores':{mode:[{'key':list(k),'score':v} for k,v in values.items()] for mode,values in variants.items()}})
        print(f'Development {identifier} scored',flush=True)
    summaries = [mean_metrics(rows) for rows in trials]
    baseline = mean_metrics(baselines)
    selected = max(range(len(configs)),key=lambda i:(summaries[i]['recall_at_5'],summaries[i]['mrr_at_5'],-i))
    improved = summaries[selected]['recall_at_5'] >= baseline['recall_at_5'] and summaries[selected]['mrr_at_5'] > baseline['mrr_at_5']
    profile = {'config':configs[selected],'development':summaries[selected],'baseline_development':baseline,
               'improved_on_development':improved,'candidate_profile':incumbent,
               'corpus_fingerprint':corpus.fingerprint,'model':scorer.metadata,
               'matching':'Unchanged: same document/hash, at least half the reference span',
               'requirements':'Original Task 3 fixed-20-pool comparisons untouched; this is an additional ranking experiment.'}
    write_json(root/HOME/'profile.json',profile)
    write_json(root/HOME/'development.json',{'profile':profile,'trials':[
        dict(config=c,mean=s,cases=rows) for c,s,rows in zip(configs,summaries,trials)],'predictions':candidates_log})
    print('Frozen development selection: '+json.dumps(profile),flush=True)
    cases = []
    for row,question,filters,refs in public_cases(root,corpus):
        ranked = index.rank(question,filters)
        pool = pools(question,ranked,windows.contributions(question,ranked['Hybrid'],index),index)[incumbent['policy']][:incumbent['budget']]
        variants = score_variants(scorer,question,pool)
        original = semantic_order(pool,variants['title'])
        new = reordered(pool,variants,configs[selected])
        cases.append({'query_id':row['query_id'],'baseline':score(original,refs),'selected':score(new,refs),
                       'pool_recall':score(pool,refs,len(pool))['recall_at_5'],
                       'order':[{'key':list(h.passage.key),'score':h.score} for h in new]})
    result = {'profile':profile,'cases':cases,'mean':{key:mean_metrics([r[key] for r in cases]) for key in ('baseline','selected')},
              'limitations':'Previously exposed development/public cases; additional independent validation remains necessary. '
                             'No public metric used for configuration selection; no source/chunk/matching changes.'}
    write_json(root/HOME/'evaluation.json',result)
    print(json.dumps(result['mean']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    args=parser.parse_args()
    evaluate(Path(__file__).resolve().parents[1],args.device)
