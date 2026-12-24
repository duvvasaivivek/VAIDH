"""Build and load local dense embeddings for the supplied corpus."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np

from vaidh.search import Corpus, SearchIndex


MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
MODEL_REVISION = 'c9745ed1d9f207416be6d2e6f8de32d1f16199bf'
DIMENSIONS = 384
BATCH_SIZE = 32


def load_corpus(root: Path) -> Corpus:
    return Corpus(root / 'data/clean_corpus/documents.jsonl')


def index_path(root: Path, corpus: Corpus) -> Path:
    return root / '.vaidh' / f'dense-{MODEL_REVISION[:12]}-{corpus.fingerprint}.npy'


def model_snapshot(download: bool = False) -> Path:
    # Submission bundles carry the pinned model locally so inference needs no personal cache/account.
    bundled = Path(__file__).resolve().parents[1] / '.vaidh' / 'base-model'
    if bundled.is_dir():
        import json
        metadata = json.loads((bundled / 'revision.json').read_text(encoding='utf-8'))
        required = ('config.json', 'model.safetensors', 'tokenizer.json', '1_Pooling/config.json')
        if (metadata != {'model': MODEL_NAME, 'revision': MODEL_REVISION}
                or not all((bundled / name).is_file() for name in required)):
            raise FileNotFoundError('The bundled MiniLM model is incomplete or has the wrong revision.')
        return bundled
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot = Path(snapshot_download(
            MODEL_NAME, revision=MODEL_REVISION, local_files_only=not download,
            allow_patterns=('*.json', '*.txt', 'model.safetensors'),
        ))
    except LocalEntryNotFoundError as error:
        raise FileNotFoundError('The local MiniLM model is missing. Run python -m vaidh.search_index --download.') from error
    if not all((snapshot / name).is_file() for name in ('config.json', 'model.safetensors', 'tokenizer.json',
                                                       '1_Pooling/config.json')):
        raise FileNotFoundError('The local MiniLM model is incomplete. Run python -m vaidh.search_index --download.')
    return snapshot


def dense_available(root: Path, corpus: Corpus) -> bool:
    if not index_path(root, corpus).is_file():
        return False
    try:
        model_snapshot()
    except (FileNotFoundError, ImportError):
        return False
    return True


class Encoder:
    def __init__(self, download: bool = False, device: str = 'cpu'):
        snapshot = model_snapshot(download)
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = SentenceTransformer(str(snapshot), device=device, local_files_only=True)
        self.lock = Lock()

    def encode(self, texts: list[str], progress: bool = False) -> np.ndarray:
        with self.lock:
            return self.model.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                                     show_progress_bar=progress).astype(np.float32, copy=False)

    def query(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


def _read_vectors(path: Path, corpus: Corpus) -> np.ndarray:
    vectors = np.load(path, allow_pickle=False)
    if vectors.shape != (len(corpus.passages), DIMENSIONS) or vectors.dtype != np.float32:
        raise ValueError('The dense index has an unexpected shape or format. Rebuild it with --rebuild.')
    return vectors


def prepare(root: Path, corpus: Corpus, download: bool = False, rebuild: bool = False, device: str = 'cpu') -> Path:
    path = index_path(root, corpus)
    if path.is_file() and not rebuild:
        _read_vectors(path, corpus)
        model_snapshot(download)
        return path
    path.parent.mkdir(exist_ok=True)
    vectors = Encoder(download=download, device=device).encode(
        [passage.text for passage in corpus.passages], progress=True
    )
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary_path = Path(output.name)
            np.save(output, vectors, allow_pickle=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def open_index(root: Path, corpus: Corpus, dense: bool = True) -> SearchIndex:
    if not dense:
        return SearchIndex(corpus)
    path = index_path(root, corpus)
    if not path.is_file():
        raise FileNotFoundError('Dense search is unavailable. Run python -m vaidh.search_index to prepare it.')
    vectors = _read_vectors(path, corpus)
    return SearchIndex(corpus, vectors, Encoder().query)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Allow fetching the pinned model if it is not cached.')
    parser.add_argument('--rebuild', action='store_true', help='Replace the embeddings for this corpus configuration.')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu', help='Device used for indexing.')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    corpus = load_corpus(root)
    path = prepare(root, corpus, download=args.download, rebuild=args.rebuild, device=args.device)
    print(f'{len(corpus.records)} records, {corpus.words:,} words, {len(corpus.passages):,} passages')
    print(path.relative_to(root))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
