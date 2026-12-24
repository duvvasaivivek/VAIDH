"""Compare original and vectorized BM25 in full-corpus CPU Hybrid search."""

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import mean, median
from types import MethodType

import numpy as np

from vaidh.evaluate_search import mean_metrics, public_cases, score
from vaidh.meetings import write_json
from vaidh.search import terms
from vaidh.search_index import load_corpus, open_index


REPORT_PATH = Path('.vaidh/performance.json')


def reference_scores(self, query):
    """The pre-optimization implementation, retained only for paired measurement."""
    scores = np.zeros(len(self.normalizers))
    for token in sorted(set(terms(query))):
        weight = self.idf(token)
        for index, frequency in self.postings.get(token, ()):
            scores[index] += weight * frequency * 2.2 / (frequency + self.normalizers[index])
    return scores


def worker(root: Path, mode: str, repeats: int) -> dict:
    import psutil

    process = psutil.Process()
    corpus = load_corpus(root)
    cases = list(public_cases(root, corpus))
    initialization = time.perf_counter()
    index = open_index(root, corpus)
    initialized_seconds = time.perf_counter() - initialization
    if mode == 'before':
        index.sparse.scores = MethodType(reference_scores, index.sparse)
    for _, question, filters, _ in cases:
        index.rank(question, filters, ('Hybrid',))
    rss_start = process.memory_info().rss
    peak = [rss_start]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    durations, requests = [], []
    try:
        for repeat in range(repeats):
            for row, question, filters, references in cases:
                started = time.perf_counter()
                hits = index.rank(question, filters, ('Hybrid',))['Hybrid']
                seconds = time.perf_counter() - started
                durations.append(seconds)
                requests.append({'repeat': repeat + 1, 'query_id': row['query_id'], 'seconds': seconds,
                                 **score(hits, references),
                                 'top_5': [hit.passage.key for hit in hits[:5]]})
    finally:
        peak[0] = max(peak[0], process.memory_info().rss)
        stop.set()
        monitor.join()
    return {'mode': mode, 'requests': requests, 'requests_count': len(requests),
            'mean': mean_metrics(requests), 'mean_ms': mean(durations) * 1000,
            'median_ms': median(durations) * 1000, 'p95_ms': float(np.percentile(durations, 95)) * 1000,
            'rss_start_mib': rss_start / 1024**2, 'peak_sampled_rss_mib': peak[0] / 1024**2,
            'index_model_initialization_seconds': initialized_seconds,
            'coverage': {'records': len(corpus.records), 'words': corpus.words, 'passages': len(corpus.passages)}}


def benchmark(root: Path, repeats: int = 3) -> dict:
    if repeats < 1:
        raise ValueError('Repeat count must be positive.')
    results = {}
    for mode in ('before', 'after'):
        output = root / '.vaidh' / f'performance-{mode}.json'
        command = [sys.executable, '-X', 'utf8', '-m', 'vaidh.benchmark', '--worker', mode,
                   '--repeats', str(repeats)]
        completed = subprocess.run(command, cwd=root, env=dict(os.environ, PYTHONUNBUFFERED='1'),
                                   text=True, encoding='utf-8', capture_output=True)
        (root / '.vaidh' / f'performance-{mode}.log').write_text(completed.stdout + completed.stderr, encoding='utf-8')
        if completed.returncode:
            raise RuntimeError(f'{mode} benchmark failed; see .vaidh/performance-{mode}.log')
        results[mode] = json.loads(output.read_text(encoding='utf-8'))
        print(f'{mode}: {results[mode]["mean_ms"]:.2f} ms/request', flush=True)
    same = all(a['top_5'] == b['top_5'] for a, b in zip(results['before']['requests'], results['after']['requests']))
    report = {'configuration': 'CPU Hybrid, graph off, fixed MiniLM model, 244 records / 1,000,000 words',
              'optimization': 'Replace per-posting Python BM25 arithmetic with NumPy batch arithmetic; no new cache',
              'protocol': f'Separate worker processes; one full ten-query warmup per worker, then {repeats} repeats '
                          'of the same ten requests with supplied filters. Model/index load excluded from request latency '
                          'and reported separately. No query/result cache. RSS sampled every 10 ms during requests.',
              'environment': {'platform': platform.platform(), 'python': platform.python_version(),
                              'logical_cpus': os.cpu_count()},
              'identical_top_five': same, 'before': results['before'], 'after': results['after'],
              'speedup': results['before']['mean_ms'] / results['after']['mean_ms'],
              'limitations': 'Sequential before/after runs are subject to thermal and background-load variation; '
                             'sampled RSS may miss short peaks. Full-model CPU inference remains part of Hybrid latency.'}
    if not same or results['before']['mean'] != results['after']['mean']:
        raise ValueError('The optimization changed top-five results or quality; do not accept it.')
    write_json(root / REPORT_PATH, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=('before', 'after'))
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.worker:
        result = worker(root, args.worker, args.repeats)
        write_json(root / '.vaidh' / f'performance-{args.worker}.json', result)
    else:
        result = benchmark(root, args.repeats)
        print(json.dumps({key: result[key] for key in ('speedup', 'identical_top_five')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
