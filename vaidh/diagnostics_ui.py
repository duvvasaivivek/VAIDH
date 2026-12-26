"""Measured quality/performance and a reproducible, safely simulated PDF failure."""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import streamlit as st
from pypdfium2 import PdfiumError

from vaidh.benchmark import REPORT_PATH
from vaidh.pdf import page_count


LOG = logging.getLogger(__name__)


def simulate_failure(root: Path, matter: str | None) -> dict:
    request_id = uuid4().hex[:12]
    try:
        page_count(b'This is a deliberately invalid PDF for the failure demonstration.')
    except (PdfiumError, ValueError) as error:
        receipt = {'request_id': request_id, 'step': 'pdf_open', 'status': 'failed',
                   'error_type': type(error).__name__, 'matter_id': matter,
                   'message': 'The test PDF is unreadable. Choose a valid PDF and retry.',
                   'timestamp': datetime.now(timezone.utc).isoformat()}
        directory = root / '.vaidh'
        directory.mkdir(exist_ok=True)
        with (directory / 'diagnostics.jsonl').open('a', encoding='utf-8') as output:
            output.write(json.dumps(receipt) + '\n')
        LOG.warning('pdf_open failed request_id=%s error=%s', request_id, type(error).__name__)
        return receipt
    raise RuntimeError('The deliberate failure unexpectedly succeeded.')


def show_diagnostics(root: Path, matter: str | None) -> None:
    st.header('Checks & performance')
    semantic_report = root / '.vaidh/semantic-search/evaluation.json'
    if semantic_report.is_file():
        with st.expander('Semantic reranker evaluation'):
            semantic = json.loads(semantic_report.read_text())
            st.write(semantic['mean'])
            st.write('Development-selected profile:', semantic['profile'])
            st.caption(semantic['limitations'])
    for name in ('search', 'meeting'):
        path = root / '.vaidh/improvements' / f'{name}-profile.json'
        if path.is_file():
            with st.expander(f'{name.capitalize()} development-selected experiment'):
                st.json(json.loads(path.read_text()))
                evaluation = root / '.vaidh/improvements' / f'{name}-evaluation.json'
                if evaluation.is_file():
                    data = json.loads(evaluation.read_text())
                    if name == 'meeting':
                        st.write(f'Frozen public macro-F1: {data["macro_f1"]:.4f}')
                        st.dataframe(data['per_class'], hide_index=True)
                    else:
                        st.write(data['mean'])
    try:
        report = json.loads((root / REPORT_PATH).read_text(encoding='utf-8'))
        st.subheader('Full-corpus search benchmark')
        st.caption(report['configuration'])
        st.dataframe([{'Version': name, 'Mean latency (ms)': row['mean_ms'], 'p95 latency (ms)': row['p95_ms'],
                       'Sampled peak RAM (MiB)': row['peak_sampled_rss_mib'],
                       'Recall@5': row['mean']['recall_at_5'], 'MRR@5': row['mean']['mrr_at_5']}
                      for name, row in (('Before', report['before']), ('After', report['after']))], hide_index=True)
        st.write(f'Mean speed ratio: {report["speedup"]:.2f}× · identical top-five results: {report["identical_top_five"]}')
        st.caption(report['optimization'])
        st.caption(report['protocol'])
        st.caption(report['limitations'])
        st.write('Growth: BM25 postings, full dense-vector scoring and sorting grow with the corpus. '
                 'A larger corpus would benefit from an approximate-nearest-neighbor index and a bounded candidate pool. '
                 'A GPU could accelerate embedding inference, but does not remove Python/index overhead or source checks.')
    except (OSError, ValueError, KeyError):
        st.info('Run python -m vaidh.benchmark to prepare the measured comparison.')
    st.subheader('Failure demonstration')
    if st.button('Simulate unreadable PDF', key='simulate-failure'):
        st.session_state.failure_receipt = simulate_failure(root, matter)
    receipt = st.session_state.get('failure_receipt')
    if receipt and receipt['matter_id'] == matter:
        st.error(receipt['message'])
        st.caption(f'Diagnostic ID {receipt["request_id"]} · step {receipt["step"]} · {receipt["error_type"]}. '
                   'The diagnostic is saved locally; no private document content is logged.')
