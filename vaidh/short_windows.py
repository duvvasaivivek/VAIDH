"""Index short evidence windows while retaining the original cited passages."""

import argparse
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from vaidh.search import RRF_CONSTANT, Corpus, Hit, Passage, SearchIndex, SparseIndex
from vaidh.search_index import DIMENSIONS, MODEL_REVISION, Encoder, load_corpus


WINDOW_WORDS = 80
WINDOW_STRIDE = 52
_WORD = re.compile(r'\S+')


def window_path(root: Path, corpus: Corpus) -> Path:
    return root / '.vaidh' / f'window-{WINDOW_WORDS}-{WINDOW_STRIDE}-{MODEL_REVISION[:12]}-{corpus.fingerprint}.npy'


def _windows(corpus: Corpus) -> tuple[list[Passage], np.ndarray, np.ndarray]:
    windows: dict[tuple, tuple[int, Passage]] = {}
    parents, children = [], []
    for parent, passage in enumerate(corpus.passages):
        words = list(_WORD.finditer(passage.text))
        final_start = max(0, len(words) - WINDOW_WORDS)
        for start in (*range(0, final_start, WINDOW_STRIDE), final_start):
            end = min(len(words), start + WINDOW_WORDS)
            window = Passage(passage.record, passage.start + words[start].start(), passage.start + words[end - 1].end())
            child, _ = windows.setdefault(window.key, (len(windows), window))
            parents.append(parent)
            children.append(child)
    return [passage for _, passage in windows.values()], np.asarray(parents), np.asarray(children)


def prepare(root: Path, corpus: Corpus, device: str) -> Path:
    path = window_path(root, corpus)
    if path.is_file():
        return path
    passages, _, _ = _windows(corpus)
    print(f'Encoding {len(passages):,} unique evidence windows on {device}.', flush=True)
    vectors = Encoder(device=device).encode([passage.text for passage in passages], progress=True)
    path.parent.mkdir(exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temp = Path(output.name)
            np.save(output, vectors, allow_pickle=False)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return path


class ShortWindowIndex:
    def __init__(self, root: Path, corpus: Corpus):
        windows, self.parents, self.children = _windows(corpus)
        self.corpus = corpus
        self.vectors = np.load(window_path(root, corpus), allow_pickle=False)
        if self.vectors.shape != (len(windows), DIMENSIONS) or self.vectors.dtype != np.float32:
            raise ValueError('The evidence window index does not match the corpus.')
        self.sparse = SparseIndex(windows)
        self.positions = {passage.key: index for index, passage in enumerate(corpus.passages)}

    def contributions(self, question: str, baseline: list[Hit], index: SearchIndex) -> dict[tuple, float]:
        if index.encode_query is None:
            raise ValueError('Evidence window search requires the local MiniLM encoder.')
        eligible = np.array([self.positions[hit.passage.key] for hit in baseline], dtype=np.intp)
        dense = self.vectors @ index.encode_query(question)
        methods = ((self.sparse.scores(question), True), (dense, False))
        fused = np.zeros(len(self.corpus.passages))
        for values, require_match in methods:
            maxima = np.full(len(self.corpus.passages), -np.inf)
            np.maximum.at(maxima, self.parents, values[self.children])
            order = np.argsort(-maxima[eligible], kind='stable')
            if require_match:
                order = order[maxima[eligible[order]] > 0]
            fused[eligible[order]] += 1 / (RRF_CONSTANT + np.arange(1, order.size + 1))
        return {hit.passage.key: float(fused[position]) for hit, position in zip(baseline, eligible, strict=True)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    print(prepare(root, load_corpus(root), args.device))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
