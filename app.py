"""Vaidh's local document intake and evidence-review UI."""

import logging
import os
import sqlite3
from pathlib import Path

import streamlit as st
from pypdfium2 import PdfiumError

from vaidh.documents import Catalog, Document
from vaidh.claim_ui import clear_claims, show_claims
from vaidh.evidence import Field, entities, payment_claim
from vaidh.meeting_ui import clear_meeting, show_meeting
from vaidh.pdf import OcrError, PageText, SourceSpan, extract_page, page_count, render_page
from vaidh.research_ui import clear_research, show_research
from vaidh.workspace import Workspace


ROOT = Path(__file__).resolve().parent
SCOPES = {'Client A': 'matter-a', 'Client B': 'matter-b', 'Shared PDFs': None}
LOG = logging.getLogger(__name__)


def clear_source() -> None:
    st.session_state.pop('source_span', None)


def clear_matter_context() -> None:
    for key in list(st.session_state):
        if str(key).startswith(('review-',)):
            st.session_state.pop(key, None)
    st.session_state.pop('workspace_source', None)
    clear_source()
    clear_research()
    clear_meeting()
    clear_claims()
    st.session_state.pop('failure_receipt', None)
    st.session_state.get('page_cache', {}).clear()
    st.session_state.get('previews', {}).clear()


def open_source(source: SourceSpan) -> None:
    st.session_state.source_span = source
    st.session_state.workspace_source = source


def get_page(document: Document, page: int, mode: str = 'Automatic') -> PageText:
    key = (document.key, page, mode)
    cache = st.session_state.page_cache
    if key in cache:
        return cache[key]
    result = extract_page(document, page, mode)
    if not result.warning:
        cache[key] = result
    return result


def field_button(column, field: Field, key: str) -> None:
    value = field.value or 'Missing'
    if field.source is None:
        column.write(value)
    else:
        column.button(value, key=key, on_click=open_source, args=(field.source,))


def compare_payments(catalog: Catalog, matter: str) -> None:
    st.header('Payment comparison')
    documents = catalog.list_for(matter)
    if len(documents) < 2:
        st.info('Upload at least two PDFs to compare their payment assertions.')
        return
    flexible = st.checkbox('Choose any PDF pair', value=matter not in ('matter-a', 'matter-b'), key=f'flexible-{matter}')
    left_page = right_page = 1
    if flexible:
        by_key = {f'{d.key.document_id}|{d.key.version}': d for d in documents}
        keys = list(by_key)
        previous = catalog.store.setting(matter, 'comparison', {}) if catalog.store else {}
        left_id = st.selectbox('First PDF', keys, index=keys.index(previous.get('left')) if previous.get('left') in keys else 0,
                               format_func=lambda k: f'{by_key[k].filename} · {by_key[k].key.version}', key=f'compare-left-{matter}')
        choices = [k for k in keys if k != left_id]
        right_id = st.selectbox('Second PDF', choices, index=choices.index(previous.get('right')) if previous.get('right') in choices else 0,
                                format_func=lambda k: f'{by_key[k].filename} · {by_key[k].key.version}', key=f'compare-right-{matter}')
        left, right = by_key[left_id], by_key[right_id]
        left_page = st.selectbox('First PDF physical page', left.pages, key=f'compare-page-left-{matter}-{left_id}')
        right_page = st.selectbox('Second PDF physical page', right.pages, key=f'compare-page-right-{matter}-{right_id}')
        if catalog.store:
            catalog.store.set_setting(matter, 'comparison', {'left':left_id,'right':right_id})
    elif matter == 'matter-a':
        left = next(doc for doc in catalog.list_for(matter) if doc.key.document_id == 'matter-a-petition')
        responses = [doc for doc in catalog.list_for(matter) if doc.key.document_id == 'matter-a-response']
        initial = next(doc for doc in responses if doc.active_at_start)
        versions = {doc.key.version: doc for doc in responses}
        if 'active_reply' not in st.session_state:
            st.session_state.active_reply = catalog.store.setting(matter, 'active_reply', initial.key.version) if catalog.store else initial.key.version
        if st.session_state.active_reply not in versions:
            st.session_state.active_reply = initial.key.version
        version = st.selectbox(
            'Reply used for comparison',
            list(versions),
            index=list(versions).index(st.session_state.active_reply),
            format_func=lambda item: versions[item].filename,
            key='reply_version',
        )
        st.session_state.active_reply = version
        if catalog.store:
            catalog.store.set_setting(matter, 'active_reply', version)
        right = versions[version]
        if right.key != initial.key:
            previous_source = payment_claim(get_page(initial, 1)).date.source
            if previous_source is not None:
                st.button('Open original reply citation', on_click=open_source, args=(previous_source,))
    else:
        docs = {doc.key.document_id: doc for doc in catalog.list_for(matter)}
        left, right = docs['matter-b-note'], docs['matter-b-response']

    first, second = payment_claim(get_page(left, left_page)), payment_claim(get_page(right, right_page))
    st.caption('The table records what each document asserts. Select a value to inspect its evidence.')
    labels = st.columns([1, 2, 2, 1])
    for column, title in zip(labels, ('Field', left.title, right.title, 'Comparison')):
        column.markdown(f'**{title}**')
    for name, label in (('status', 'Payment status'), ('amount', 'Amount'), ('date', 'Payment date')):
        field, left_column, right_column, comparison = st.columns([1, 2, 2, 1])
        field.write(label)
        left_value, right_value = getattr(first, name), getattr(second, name)
        field_button(left_column, left_value, f'left-{name}')
        field_button(right_column, right_value, f'right-{name}')
        if left_value.value and right_value.value:
            comparison.write('Agree' if left_value.value == right_value.value else 'Conflict')
        else:
            comparison.write('Incomplete')


def import_panel(catalog: Catalog, matter: str | None) -> None:
    with st.expander('Import a PDF'):
        language = st.radio('Language', ['en', 'hi'], format_func={'en': 'English', 'hi': 'Hindi'}.get,
                            horizontal=True, key=f'import-language-{matter}')
        file = st.file_uploader('PDF file', type=['pdf'], max_upload_size=25, key=f'upload-{matter}')
        revise = st.checkbox('Import corrected version', key=f'revise-{matter}')
        previous = None
        if revise:
            candidates = [d for d in catalog.list_for(matter) if d.key.version.startswith('v')]
            if candidates:
                previous = st.selectbox('Document being revised', candidates, format_func=lambda d: d.filename,
                                        key=f'revision-target-{matter}')
            else:
                st.info('No versioned document is available to revise.')
        make_current = st.checkbox('Use corrected reply now', value=True, key=f'make-current-{matter}') if revise else False
        try:
            if st.button('Import PDF', disabled=file is None, key=f'import-{matter}'):
                content = file.getvalue()
                pages = page_count(content)
                if not pages:
                    raise ValueError('The PDF is empty.')
                if revise:
                    if previous is None:
                        raise ValueError('Select a document being revised.')
                    document = catalog.import_revision(previous.key, file.name, content, matter, language, pages)
                    duplicate = False
                    if make_current and previous.key.document_id == 'matter-a-response':
                        catalog.store.set_setting(matter, 'active_reply', document.key.version)
                        st.session_state.active_reply = document.key.version
                        st.session_state.pop('reply_version', None)
                else:
                    document, duplicate = catalog.import_upload(file.name, content, matter, language, pages)
                if duplicate:
                    st.success(f'{file.name} matches {document.filename}. Both names refer to the same source.')
                else:
                    st.success(f'Imported {document.filename}.')
            if matter is None and st.button('Import supplied Hindi duplicate'):
                path = catalog.required['duplicate_check']['alias']
                content = catalog.read_input(path)
                original_path = catalog.required['duplicate_check']['original']
                original = next(doc for doc in catalog.list_for(None) if doc.filename == Path(original_path).name)
                if content != original.content:
                    raise ValueError('The supplied alias differs from the original PDF.')
                document, _ = catalog.import_upload(Path(path).name, content, None, 'hi', len(original.pages))
                st.success(f'{Path(path).name} matches {document.filename}. Both names refer to the same source.')
                st.code(document.digest, language=None)
        except (OSError, PdfiumError, ValueError) as error:
            LOG.warning('pdf_import failed (%s)', type(error).__name__)
            st.error(f'PDF import failed. {error}')


def show_page(catalog: Catalog, matter: str | None) -> None:
    st.header('Source viewer')
    documents = catalog.list_for(matter)
    if not documents:
        st.info('This matter has no PDFs yet. Import a PDF to open its source.')
        return
    choices = {document.key: document for document in documents}
    selected = st.selectbox('Document', list(choices), format_func=lambda key: choices[key].filename,
                            key=f'document-{matter}', on_change=clear_source)
    document = catalog.get(selected, matter)
    page_number = st.selectbox('Physical page', document.pages, key=f'page-{document.digest}', on_change=clear_source)
    mode = st.radio('Extraction method', ['Automatic', 'Native', 'OCR'], horizontal=True,
                    key='extraction_method', on_change=clear_source)
    source = st.session_state.get('source_span')
    if source is not None:
        document = catalog.get(source.page.key, matter)
        page_number = source.page.page
        page = source.page
        st.button('Return to selected document', on_click=clear_source)
    else:
        try:
            page = get_page(document, page_number, mode)
        except OcrError as error:
            LOG.warning('ocr_extract failed (%s)', type(error).__name__)
            page = PageText(document.key, page_number, 'OCR', '', str(error))

    st.subheader(f'{document.filename} · {document.key.version} · p. {page_number}')
    st.caption(f'Document ID: {document.key.document_id}')
    newer = catalog.newer_versions(document.key, matter)
    if newer:
        st.info(f'Newer copy available: {", ".join(version.filename for version in newer)}. This page shows the original version.')
    if document.aliases:
        st.caption('Also imported as ' + ', '.join(document.aliases))

    original, extracted = st.columns(2)
    preview_key = (document.key, page_number)
    if preview_key not in st.session_state.previews:
        st.session_state.previews[preview_key] = render_page(document, page_number)
    original.image(st.session_state.previews[preview_key], caption='Original PDF page', width='stretch')
    extracted.subheader(f'{page.method} text')
    if page.warning:
        extracted.warning(page.warning)
    if source is not None:
        extracted.markdown('**Cited passage**')
        extracted.text(source.text)
        extracted.caption(f'Character offsets {source.start}–{source.end} (end exclusive)')
    if page.text:
        with extracted.container(height=360):
            st.text(page.text)
    matches = entities(page)
    if matches:
        st.subheader('Extracted details')
        for entity in matches:
            st.button(f'{entity.label} · {" ".join(entity.source.text.split())}',
                      key=f'entity-{page.key}-{page.page}-{entity.source.start}-{entity.label}',
                      on_click=open_source, args=(entity.source,))


def main() -> None:
    st.set_page_config(page_title='Vaidh', layout='wide')
    st.title('Vaidh')
    if 'catalog' not in st.session_state:
        try:
            demo = os.environ.get('VAIDH_DEMO') == '1'
            store = Workspace(Path(os.environ['VAIDH_WORKSPACE_DIR']) if os.environ.get('VAIDH_WORKSPACE_DIR') else
                              ROOT / '.vaidh' / ('demo-workspace' if demo else 'workspace'))
            st.session_state.catalog = Catalog(ROOT, store)
            st.session_state.workspace_store = store
        except (OSError, ValueError, KeyError, sqlite3.DatabaseError) as error:
            LOG.warning('load_pack failed (%s)', type(error).__name__)
            st.error('The local assessment pack could not be opened. Check the data directory and its manifests.')
            st.stop()
        st.session_state.page_cache = {}
        st.session_state.previews = {}
    try:
        catalog = Catalog(ROOT, st.session_state.catalog.store)
        st.session_state.catalog = catalog
    except (OSError, ValueError, KeyError, sqlite3.DatabaseError):
        st.error('The saved workspace could not be loaded. Retain the database and restore a compatible backup.')
        st.stop()
    with st.sidebar.expander('Manage matters'):
        new_name = st.text_input('New matter name', key='new-matter-name')
        if st.button('Create matter', key='create-matter'):
            try:
                catalog.store.create_matter(new_name)
                clear_matter_context()
                st.session_state['evidence-scope'] = new_name.strip()
                st.rerun()
            except ValueError as error:
                st.error(str(error))
        managed = [m for m in catalog.store.matters(True) if m['id'] not in ('matter-a','matter-b')]
        if managed:
            selected = st.selectbox('Matter to manage', managed, format_func=lambda m: m['name'])
            renamed = st.text_input('Matter name', value=selected['name'], key=f'matter-name-{selected["id"]}')
            archived = st.checkbox('Archived', value=bool(selected['archived']), key=f'matter-archived-{selected["id"]}')
            if st.button('Save matter changes'):
                try:
                    catalog.store.update_matter(selected['id'], renamed, archived)
                    st.session_state.pop('evidence-scope', None)
                    clear_matter_context()
                    st.rerun()
                except ValueError as error:
                    st.error(str(error))
    scopes = {m['name']:m['id'] for m in catalog.store.matters()}
    scopes['Shared PDFs'] = None
    scope = st.sidebar.radio('Evidence scope', list(scopes), key='evidence-scope', on_change=clear_matter_context)
    matter = scopes[scope]
    workspace = st.sidebar.radio('Workspace', ['Client workspace', 'Documents', 'Legal research', 'Meeting minutes', 'Claim support',
                                              'Checks & performance'])
    if st.sidebar.button('Reset demo' if os.environ.get('VAIDH_DEMO') == '1' else 'Reset view', key='reset-demo'):
        if os.environ.get('VAIDH_DEMO') == '1':
            catalog.store.reset_demo()
        st.session_state.clear()
        st.rerun()
    if workspace == 'Client workspace':
        from vaidh.dashboard import show_dashboard
        show_dashboard(ROOT, catalog, matter, import_panel, compare_payments, show_page)
        return
    if workspace == 'Legal research':
        show_research(ROOT, catalog, matter)
        return
    if workspace == 'Meeting minutes':
        show_meeting(ROOT, matter)
        return
    if workspace == 'Claim support':
        show_claims(ROOT, catalog, matter)
        return
    if workspace == 'Checks & performance':
        from vaidh.diagnostics_ui import show_diagnostics
        show_diagnostics(ROOT, matter)
        return
    st.sidebar.caption('Documents and completed reviews are saved locally in this scope.')
    import_panel(catalog, matter)
    try:
        if matter is not None:
            compare_payments(catalog, matter)
        show_page(catalog, matter)
        if matter is not None:
            with st.expander('Client meeting minutes'):
                show_meeting(ROOT, matter)
    except (PermissionError, PdfiumError, ValueError) as error:
        LOG.warning('source_view failed (%s)', type(error).__name__)
        st.error('The requested source could not be opened in this scope.')


if __name__ == '__main__':
    main()
