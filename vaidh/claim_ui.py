"""Inspectable claim checking with matter-scoped evidence and reference-free inference."""

import json
from pathlib import Path

import streamlit as st

from vaidh.claims import Citation, check_claim
from vaidh.documents import Catalog
from vaidh.evaluate_claims import REPORT_PATH
from vaidh.evidence import _SENTENCE, payment_claim
from vaidh.pdf import SourceSpan, extract_page, render_page
from vaidh.search import Passage
from vaidh.search_index import load_corpus


def clear_claims() -> None:
    st.session_state.pop('claim_run', None)
    st.session_state.pop('claim_source', None)
    st.session_state.pop('claim_comparison', None)


@st.cache_resource
def _corpus(root: Path):
    return load_corpus(root)


def _open_source(source) -> None:
    st.session_state.claim_source = source
    st.session_state.workspace_source = source


def _show_source(catalog: Catalog, matter: str | None) -> None:
    source = st.session_state.get('claim_source')
    if source is None:
        return
    st.subheader('Checked citation')
    if isinstance(source, SourceSpan):
        document = catalog.get(source.page.key, matter)
        st.caption(f'{document.filename} · {document.key.version} · physical page {source.page.page} · '
                   f'characters {source.start}–{source.end}')
        if catalog.newer_versions(document.key, matter):
            st.info('A newer copy is available. This citation remains attached to the original version.')
        st.text(source.text)
        st.image(render_page(document, source.page.page), caption='Original cited PDF page', width='stretch')
    elif isinstance(source, Passage):
        st.caption(f'{source.record.document_id} · characters {source.start}–{source.end} · '
                   f'text {source.record.text_sha256[:12]}')
        st.text(source.text)


def show_claims(root: Path, catalog: Catalog, matter: str | None) -> None:
    st.header('Claim support')
    st.caption('Checks whether a permitted citation supports a statement. A party assertion does not prove payment. '
               'This conservative English checker can leave a statement for review.')
    rows = [json.loads(line) for line in catalog.read_input('data/references/claim_checks.jsonl').splitlines()]
    cases = {row['claim_id']: row for row in rows if row['matter_id'] == matter}
    choice = st.selectbox('Statement example', ['Custom statement', *cases], key=f'claim-case-{matter}',
                          on_change=clear_claims)
    citation = None
    if choice in cases:
        row = cases[choice]
        claim = st.text_area('Statement', value=row['claim'], key=f'claim-text-{matter}-{choice}', on_change=clear_claims)
        citation = Citation.from_dict(row['cited_evidence'])
        st.caption(f'Cited identity: {citation.document_id} · {citation.version_id}')
    else:
        claim = st.text_area('Statement', key=f'claim-custom-{matter}', on_change=clear_claims, max_chars=2000)
        documents = catalog.list_for(matter)
        document = st.selectbox('Evidence document', documents, format_func=lambda doc: doc.filename,
                                key=f'claim-document-{matter}', on_change=clear_claims)
        if document:
            page = st.selectbox('Evidence physical page', document.pages, key=f'claim-page-{matter}', on_change=clear_claims)
            extracted = extract_page(document, page, 'Native')
            spans = [(match.start(), match.end()) for match in _SENTENCE.finditer(extracted.text)]
            if spans:
                selected = st.selectbox('Cited passage', spans,
                                        format_func=lambda bounds: ' '.join(extracted.text[slice(*bounds)].split()),
                                        key=f'claim-passage-{matter}', on_change=clear_claims)
                citation = Citation(document.key.document_id, document.key.version, page, *selected)
            else:
                st.info('No native text is available for this source. Choose a readable evidence passage.')
    if st.button('Check statement', key='claim-check', disabled=not claim.strip() or citation is None):
        result = check_claim(claim, catalog, _corpus(root), matter, citation)
        st.session_state.claim_run = {'matter': matter, 'claim': claim, 'result': result}
        if catalog.store:
            catalog.store.save(matter, 'claim', claim[:90], st.session_state.claim_run)
    run = st.session_state.get('claim_run')
    if run and run['matter'] == matter:
        result = run['result']
        st.subheader(result.status.capitalize())
        st.write(result.reason)
        if result.source is not None:
            st.button('Open checked citation', key='claim-open', on_click=_open_source, args=(result.source,))
    if matter == 'matter-a':
        if st.button('Compare original and corrected evidence', key='claim-counterfactual'):
            replies = sorted((doc for doc in catalog.list_for(matter) if 'response' in doc.filename.lower()),
                             key=lambda doc: doc.key.version)
            original = payment_claim(extract_page(replies[0], 1, 'Native'))
            fixed = f'The reply says that {original.amount.value} was paid on {original.date.value}.'
            compared = []
            for reply in replies:
                payment = payment_claim(extract_page(reply, 1, 'Native'))
                source = payment.amount.source
                citation = Citation(reply.key.document_id, reply.key.version, 1, source.start, source.end)
                compared.append((reply.filename, check_claim(fixed, catalog, None, matter, citation)))
            st.session_state.claim_comparison = {'claim': fixed, 'rows': compared}
        comparison = st.session_state.get('claim_comparison')
        if comparison:
            st.write(comparison['claim'])
            for i, (filename, result) in enumerate(comparison['rows']):
                st.write(f'{filename}: {result.status} — {result.reason}')
                if result.source:
                    st.button(f'Open {filename} evidence', key=f'claim-compare-{i}',
                              on_click=_open_source, args=(result.source,))
    _show_source(catalog, matter)
    try:
        report = json.loads((root / REPORT_PATH).read_text(encoding='utf-8'))
        with st.expander('Nine-case evaluation'):
            st.write(f'Accuracy {report["accuracy"]:.1%} · false acceptance {report["false_acceptance_rate"]:.1%} · '
                     f'needs review {report["undecided_count"]}')
            st.dataframe([{key: row[key] for key in ('claim_id', 'decision', 'expected', 'reason')}
                          for row in report['cases'] if row['matter_id'] == matter], hide_index=True)
            st.caption(report['limitation'])
    except (OSError, ValueError, KeyError):
        st.caption('Run python -m vaidh.evaluate_claims to prepare the nine-case report.')
