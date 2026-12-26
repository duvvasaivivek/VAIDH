"""Streamlit search, answer evidence, and evaluation views."""

import json
import logging
from datetime import date
from hashlib import sha256
from pathlib import Path

import streamlit as st
from pypdfium2 import PdfiumError

from vaidh.answers import cited_answer, petition_question
from vaidh.documents import Catalog, DocumentKey
from vaidh.evaluate_search import REPORT_PATH
from vaidh.legal_graph import GRAPH_CASES, SECTION_SOURCES, GraphPath, LegalGraph
from vaidh.pdf import extract_page, render_page
from vaidh.reranker import (EVALUATION_PATH, POOL_SIZE, RERANKED_METHOD, VARIANT_LABELS,
                            Models, RelevanceFeatures, load_models, rerank)
from vaidh.retrieval_refinement import (CANDIDATE_LABELS, PROFILE_PATH, PUBLIC_PATH, REFINED_METHOD, WINDOW_POLICIES,
                                        Profile, blend, candidate_pool, load_profile, score_pool)
from vaidh.search import METHODS, Corpus, Filters, Passage
from vaidh.search_index import dense_available, index_path, load_corpus, open_index
from vaidh.short_windows import ShortWindowIndex, window_path
from vaidh.strong_search import HOME as SEMANTIC_HOME, METHOD as SEMANTIC_METHOD, active_profile, run_search


LOG = logging.getLogger(__name__)


@st.cache_resource
def _semantic_scorer(root: Path, weights_updated_ns: int):
    from vaidh.strong_search import SemanticScorer
    return SemanticScorer(root)


@st.cache_resource
def _corpus(root: Path):
    return load_corpus(root)


@st.cache_resource
def _search_index(root: Path, dense: bool, index_updated_ns: int):
    return open_index(root, _corpus(root), dense=dense)


@st.cache_resource
def _window_index(root: Path, index_updated_ns: int):
    return ShortWindowIndex(root, _corpus(root))


def clear_research() -> None:
    st.session_state.pop('legal_run', None)
    st.session_state.pop('legal_source', None)


def _choose_source(source: Passage) -> None:
    st.session_state.legal_source = source
    st.session_state.workspace_source = source


def _source_button(label: str, source: Passage, key: str) -> None:
    st.button(label, key=key, on_click=_choose_source, args=(source,))


def _inspect(catalog: Catalog, passage: Passage) -> None:
    record = passage.record
    st.subheader('Cited source')
    st.button('Close source', on_click=lambda: st.session_state.pop('legal_source', None))
    st.markdown(f'**{record.title}**')
    st.caption(f'{record.document_id} · characters {passage.start}–{passage.end} · text {record.text_sha256[:12]}')
    st.text(passage.text)
    if passage.pages and record.pdf_digest:
        try:
            pdf = catalog.reference_pdf(record.pdf_digest)
            for page in passage.pages:
                st.image(render_page(pdf, page), caption=f'{pdf.filename} · physical page {page}', width='stretch')
        except (KeyError, OSError, ValueError, PdfiumError) as error:
            LOG.warning('statute_pdf failed (%s)', type(error).__name__)
            st.warning('The cited statute text is available above. Its original PDF could not be opened.')


def _parse_date(value: str) -> str | None:
    value = value.strip()
    if not value:
        return None
    parsed = date.fromisoformat(value).isoformat()
    if parsed != value:
        raise ValueError('Enter dates as YYYY-MM-DD.')
    return parsed


def _form(root: Path, catalog: Catalog, matter: str | None, corpus: Corpus, models: Models | None,
          profile: Profile | None) -> None:
    rows = [json.loads(line) for line in catalog.read_input('data/evaluation/retrieval_queries.jsonl').splitlines()]
    typed_cases = {row['query_id']: row for row in rows if row['input_type'] != 'petition'}
    inputs = ['Typed question', 'Evaluation question']
    if matter == 'matter-a':
        inputs.append('Client A petition')
    input_type = st.radio('Question source', inputs, horizontal=True, key=f'legal-input-{matter}')
    dense_path = index_path(root, corpus)
    dense_ready = dense_available(root, corpus)
    available_methods = METHODS if dense_ready else ('Sparse',)
    if dense_ready and models:
        available_methods += (RERANKED_METHOD,)
        if (profile and profile not in (Profile('hybrid', 0.0), Profile('hybrid', 1.0))
                and (profile.candidates not in WINDOW_POLICIES or window_path(root, corpus).is_file())):
            available_methods += (REFINED_METHOD,)
    improvement_path = root / '.vaidh/improvements/search-profile.json'
    if dense_ready and models and improvement_path.is_file():
        candidate_profile = json.loads(improvement_path.read_text())
        if (candidate_profile.get('promoted') and candidate_profile['corpus_fingerprint'] == corpus.fingerprint
                and candidate_profile['models_digest'] == models.digest and window_path(root, corpus).is_file()):
            available_methods += ('Improved Hybrid',)
    if not dense_ready:
        st.caption('Dense and Hybrid need the local MiniLM model and index. Run python -m vaidh.search_index --download.')
    semantic_profile = active_profile(root, corpus) if dense_ready else None
    if semantic_profile:
        available_methods += (SEMANTIC_METHOD,)
    with st.form('legal-search'):
        if input_type == 'Typed question':
            question = st.text_input('Research question', max_chars=500, key=f'legal-query-{matter}')
        elif input_type == 'Evaluation question':
            question_id = st.selectbox('Evaluation case', list(typed_cases),
                                       format_func=lambda key: f'{key} · {typed_cases[key]["question"]}')
            question = typed_cases[question_id]['question']
            if question_id in GRAPH_CASES:
                st.caption('This case is included in the graph evaluation.')
        else:
            st.caption('The app derives the question from the petition and searches the shared library.')
        first, second = st.columns(2)
        method = first.selectbox('Search method', available_methods,
                                 index=len(available_methods)-1 if available_methods[-1] in ('Improved Hybrid', SEMANTIC_METHOD) else (2 if dense_ready else 0))
        if semantic_profile:
            st.caption('Semantic Hybrid uses a local cross-encoder reranker. It can take longer on the CPU; '
                       'all original methods remain available.')
        use_graph = second.checkbox('Compare graph off and on (Hybrid)', value=False, disabled=not dense_ready)
        if input_type == 'Typed question':
            with st.expander('Search filters'):
                left, right = st.columns(2)
                court = left.selectbox('Court', [None, *sorted({r.court for r in corpus.records.values() if r.court})],
                                       format_func=lambda value: value or 'Any')
                kind = right.selectbox('Document type', [None, 'judgment', 'statutory_extract'],
                                       format_func=lambda value: value or 'Any')
                start_date = left.text_input('Decision date from', placeholder='YYYY-MM-DD')
                end_date = right.text_input('Decision date to', placeholder='YYYY-MM-DD')
        submitted = st.form_submit_button('Search')

    improvement_path = root / '.vaidh/improvements/search-profile.json'
    if not submitted:
        return
    clear_research()
    try:
        if input_type == 'Typed question':
            date_from, date_to = _parse_date(start_date), _parse_date(end_date)
            if date_from and date_to and date_from > date_to:
                raise ValueError('The start date must be on or before the end date.')
            filters = Filters(court, date_from, date_to, kind)
        elif input_type == 'Evaluation question':
            filters = Filters.from_query(typed_cases[question_id])
        else:
            row = next(row for row in rows if row['input_type'] == 'petition')
            document = catalog.get(DocumentKey(row['matter_id'], row['input_document_id'], 'v1'), matter)
            question = petition_question(extract_page(document, 1).text) or ''
            filters = Filters.from_query(row)
        if not question.strip():
            raise ValueError('Enter a research question or select a petition with an explicit research issue.')
        dense = method != 'Sparse'
        modified_at = dense_path.stat().st_mtime_ns if dense and dense_path.is_file() else 0
        with st.spinner('Searching the legal library…'):
            index = _search_index(root, dense, modified_at)
            retrieval_method = 'Hybrid' if method in (RERANKED_METHOD, REFINED_METHOD, 'Improved Hybrid', SEMANTIC_METHOD) else method
            retrieval_methods = METHODS if method == REFINED_METHOD else (retrieval_method,)
            ranked = index.rank(question, filters, retrieval_methods)
            baseline = ranked[retrieval_method]
            if method == SEMANTIC_METHOD and semantic_profile:
                weights = root / SEMANTIC_HOME / 'model/model.safetensors'
                scorer = _semantic_scorer(root, weights.stat().st_mtime_ns)
                windows = _window_index(root, window_path(root, corpus).stat().st_mtime_ns)
                baseline = run_search(question, index.rank(question, filters), index, windows, scorer, semantic_profile)
            if method == 'Improved Hybrid' and improvement_path.is_file():
                profile_row = json.loads(improvement_path.read_text())
                if (profile_row.get('promoted') and profile_row['corpus_fingerprint'] == corpus.fingerprint
                        and models and profile_row['models_digest'] == models.digest):
                    from vaidh.improvements import next_pool
                    windows = _window_index(root, window_path(root, corpus).stat().st_mtime_ns)
                    expanded = index.rank(question, filters)
                    pool = next_pool(profile_row.get('policy', 'fusion'), expanded,
                                     windows.contributions(question, expanded['Hybrid'], index), profile_row['budget'], question, index)
                    baseline = blend(pool, score_pool(question, pool, RelevanceFeatures(index), models.variants[models.preferred]),
                                     profile_row['weight'])
            graph = method == 'Hybrid' and use_graph
            after, paths = LegalGraph(corpus).expand(question, filters, baseline) if graph else (baseline, [])
            orders = {}
            if method == RERANKED_METHOD and models:
                pool = baseline[:POOL_SIZE]
                features = RelevanceFeatures(index).matrix(question, [hit.passage for hit in pool], dense=True)
                reordered = {name: rerank(pool, model, features) for name, model in models.variants.items()}
                after = reordered[models.preferred]
                orders = {'Hybrid': pool, **{VARIANT_LABELS[name]: hits for name, hits in reordered.items()}}
            if method == REFINED_METHOD and models and profile:
                window_scores = None
                if profile.candidates in WINDOW_POLICIES:
                    updated_at = window_path(root, corpus).stat().st_mtime_ns
                    window_scores = _window_index(root, updated_at).contributions(question, baseline, index)
                pool = candidate_pool(profile.candidates, question, ranked, index, window_scores)
                learned_order = score_pool(question, pool, RelevanceFeatures(index), models.variants[models.preferred])
                after = blend(pool, learned_order, profile.rerank_weight)
            st.session_state.legal_run = {
                'question': question, 'filters': filters, 'method': method, 'hits': after[:5],
                'answer': cited_answer(question, after, index.sparse, tuple(path.passage for path in paths)),
                'paths': paths, 'graph': graph,
                'baseline_answer': cited_answer(question, baseline, index.sparse) if graph else [],
                'reranker_orders': orders,
                'preferred_reranker': VARIANT_LABELS[models.preferred] if orders else '',
                'refinement': CANDIDATE_LABELS[profile.candidates] if method == REFINED_METHOD and profile else '',
            }
            if catalog.store:
                from vaidh.search_index import MODEL_REVISION
                st.session_state.legal_run['corpus_fingerprint'] = corpus.fingerprint
                st.session_state.legal_run['model_revision'] = MODEL_REVISION
                st.session_state.legal_run['semantic_profile'] = semantic_profile if method == SEMANTIC_METHOD else None
                st.session_state.legal_run['reranker_digest'] = models.digest if models else None
                catalog.store.save(matter, 'research', question[:90], st.session_state.legal_run)
    except FileNotFoundError as error:
        st.error(str(error))
    except ValueError as error:
        st.error(str(error))
    except (OSError, RuntimeError, ImportError, KeyError, PdfiumError) as error:
        LOG.warning('legal_search failed (%s)', type(error).__name__)
        st.error('Search failed. Check the local data and dense model setup, or retry with Sparse search.')


def _answer(parts, key: str) -> None:
    if not parts:
        st.info('The retrieved passages do not provide enough evidence for a cited answer.')
    for number, part in enumerate(parts, 1):
        st.text(' '.join(part.evidence.text.split()))
        _source_button(f'Cite [{number}] · {part.evidence.record.title}', part.evidence, f'answer-{key}-{number}')


def _show_path(path: GraphPath, index: int) -> None:
    section = SECTION_SOURCES[path.section][0]
    origin = path.origin.evidence.record.title if path.origin else 'Question topic'
    st.markdown(f'**{origin} → {section} → {path.destination.evidence.record.title}**')
    st.caption(f'The destination {path.destination.relation} {section}.')
    if path.origin:
        _source_button('Open link evidence at origin', path.origin.evidence, f'graph-from-{index}')
    _source_button('Open link evidence at destination', path.destination.evidence, f'graph-to-{index}')
    _source_button('Open graph-retrieved passage', path.passage, f'graph-result-{index}')


def _show_run(run: dict) -> None:
    st.subheader(run['question'])
    filters = run['filters']
    st.caption(f'{run["method"]} · Court {filters.court or "Any"} · Type {filters.document_type or "Any"} '
               f'· Dates {filters.date_from or "Any"} to {filters.date_to or "Any"}')
    if run.get('refinement'):
        st.caption(run['refinement'])
    if run['graph']:
        left, right = st.columns(2)
        with left:
            st.markdown('**Answer with graph off**')
            _answer(run['baseline_answer'], 'off')
        with right:
            st.markdown('**Answer with graph on**')
            _answer(run['answer'], 'on')
        if run['paths']:
            with st.expander('Examined graph paths'):
                for number, path in enumerate(run['paths'], 1):
                    _show_path(path, number)
            if run['baseline_answer'] == run['answer']:
                st.caption('The graph did not change the cited answer for this query.')
        else:
            st.caption('No graph path returned a passage under these filters.')
    else:
        st.markdown('**Answer from retrieved sources**')
        _answer(run['answer'], 'base')
    st.markdown('**Ranked passages**')
    for number, hit in enumerate(run['hits'], 1):
        record = hit.passage.record
        with st.expander(f'{number}. {record.title}'):
            st.caption(f'{record.decision_date or "Date unavailable"} · {record.document_type} · Score {hit.score:.4f}')
            st.text(hit.passage.text)
            _source_button('Open source passage', hit.passage, f'hit-{number}')
    if orders := run.get('reranker_orders'):
        with st.expander('Compare candidate order'):
            st.caption(f'{run["preferred_reranker"]} was selected on held-out families. '
                       f'All three orders use the same {len(orders["Hybrid"])} candidates with graph off.')
            st.dataframe([{'Method': method, 'Rank': rank, 'Source': hit.passage.record.title,
                           'Passage': f'{hit.passage.record.document_id}:{hit.passage.start}–{hit.passage.end}',
                           'Score': hit.score}
                          for method, hits in orders.items() for rank, hit in enumerate(hits[:5], 1)], hide_index=True)


def _show_evaluation(root: Path, fingerprint: str) -> None:
    with st.expander('Search evaluation'):
        try:
            report = json.loads((root / REPORT_PATH).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            st.caption('Run python -m vaidh.evaluate_search to create the local evaluation report.')
            return
        if report['corpus_fingerprint'] != fingerprint:
            st.caption('The corpus changed. Rebuild the index and rerun the evaluation.')
            return
        st.dataframe([{'Method': method, **metrics} for method, metrics in report['mean'].items()], hide_index=True)
        st.caption(report['matching'])
        st.dataframe([{'Case': case['query_id'], 'Method': method, 'Recall@5': result['recall_at_5'],
                       'MRR@5': result['mrr_at_5'], 'First result': result['top_5'][0]['document_id']
                       if result['top_5'] else ''}
                      for case in report['cases'] for method, result in case['results'].items()], hide_index=True)
        st.markdown('**Graph comparison**')
        st.dataframe([{'Graph': mode, **metrics} for mode, metrics in report['graph']['mean'].items()], hide_index=True)
        st.dataframe([{'Case': case['query_id'], 'Graph': mode, 'Recall@5': case[mode]['recall_at_5'],
                       'MRR@5': case[mode]['mrr_at_5'], 'Paths': len(case['paths']) if mode == 'on' else 0}
                      for case in report['graph']['cases'] for mode in ('off', 'on')], hide_index=True)


def _show_reranker_evaluation(root: Path, models: Models | None) -> None:
    with st.expander('Reranker evaluation'):
        if models is None:
            st.caption('Run python -m vaidh.train_reranker to train and freeze the two configurations.')
            return
        try:
            report = json.loads((root / EVALUATION_PATH).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            st.caption('Run python -m vaidh.evaluate_reranker to measure both frozen configurations.')
            return
        if report['models_sha256'] != models.digest:
            st.caption('The frozen models changed. Rerun python -m vaidh.evaluate_reranker.')
            return
        st.caption(f'{report["preferred"]} was selected on held-out case families. '
                   f'Graph off. Up to {report["maximum_pool_size"]} Hybrid candidates per case.')
        st.dataframe([{'Method': method, 'Recall@5': metrics['recall_at_5'], 'MRR@5': metrics['mrr_at_5']}
                      for method, metrics in report['mean'].items()], hide_index=True)
        st.dataframe([{'Case': case['query_id'], 'Method': method, 'Recall@5': result['recall_at_5'],
                       'MRR@5': result['mrr_at_5'], 'Candidates': case['pool_size']}
                      for case in report['cases'] for method, result in case['methods'].items()], hide_index=True)


def _show_refinement(root: Path, profile: Profile) -> None:
    try:
        report = json.loads((root / PUBLIC_PATH).read_text(encoding='utf-8'))
        digest = sha256((root / PROFILE_PATH).read_bytes()).hexdigest()
    except (OSError, ValueError):
        return
    if report['profile_sha256'] != digest:
        return
    with st.expander('Retrieval refinement'):
        st.caption(f'{CANDIDATE_LABELS[profile.candidates]} with a reranker rank weight of {profile.rerank_weight:g}. '
                   'The setting was selected on independent development and held-out cases.')
        st.dataframe([{'Method': method, 'Recall@5': metrics['recall_at_5'], 'MRR@5': metrics['mrr_at_5']}
                      for method, metrics in report['mean'].items()], hide_index=True)


def show_research(root: Path, catalog: Catalog, matter: str | None) -> None:
    st.header('Legal research')
    try:
        corpus = _corpus(root)
    except (OSError, ValueError, KeyError) as error:
        LOG.warning('load_corpus failed (%s)', type(error).__name__)
        st.error('The public corpus could not be loaded. Check data/clean_corpus/documents.jsonl.')
        return
    st.caption(f'{len(corpus.records):,} public records · {corpus.words:,} words · {len(corpus.passages):,} passages')
    try:
        models = load_models(root, corpus)
    except (OSError, ValueError, KeyError):
        models = None
    try:
        profile = load_profile(root, corpus, models.digest) if models else None
    except (OSError, ValueError, KeyError, TypeError):
        profile = None
    _form(root, catalog, matter, corpus, models, profile)
    if source := st.session_state.get('legal_source'):
        _inspect(catalog, source)
    if run := st.session_state.get('legal_run'):
        _show_run(run)
    _show_evaluation(root, corpus.fingerprint)
    _show_reranker_evaluation(root, models)
    if profile:
        _show_refinement(root, profile)
