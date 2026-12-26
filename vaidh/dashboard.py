"""Unified local client workflow and scoped saved-result reopening."""
import streamlit as st
from vaidh.research_ui import show_research
from vaidh.claim_ui import show_claims
from vaidh.meeting_ui import show_meeting
from vaidh.pdf import SourceSpan, render_page
from vaidh.search import Passage


def show_dashboard(root, catalog, matter, import_panel, compare, show_page):
    st.header('Client workspace' if matter else 'Shared document library')
    documents = catalog.list_for(matter)
    columns = st.columns(3)
    columns[0].metric('Document versions', len(documents))
    columns[1].metric('Documents', len({d.key.document_id for d in documents}))
    columns[2].write('Current reply: ' + str(catalog.store.setting(matter, 'active_reply', 'v1'))
                     if matter == 'matter-a' else ('Private matter' if matter else 'Shared public sources'))
    tabs = st.tabs(['Documents & comparison', 'Research', 'Claim checks', 'Meeting review', 'History'])
    with tabs[0]:
        import_panel(catalog, matter)
        if matter:
            compare(catalog, matter)
        show_page(catalog, matter)
    with tabs[1]:
        show_research(root, catalog, matter)
    with tabs[2]:
        show_claims(root, catalog, matter)
    with tabs[3]:
        show_meeting(root, matter)
        run = st.session_state.get('meeting_run')
        if run:
            actions = run['minutes']['sections']['Actions']
            st.caption(f'{sum(not a["owner"] for a in actions)} actions without an owner; '
                       f'{sum(not a["deadline"] for a in actions)} without a deadline.')
    with tabs[4]:
        rows = catalog.store.history(matter)
        if not rows:
            st.info('Completed research, claim checks and reviewed minutes will appear here.')
        else:
            selected = st.selectbox('Saved work', rows, format_func=lambda r: f'{r["created"][:19]} · {r["kind"]} · {r["title"]}')
            payload = catalog.store.load(matter, selected['id'])
            st.caption('Historical result: sources and model settings are retained as originally saved.')
            st.write(payload.get('claim') or payload.get('question') or payload.get('meeting_id', ''))
            sources = []
            if 'result' in payload:
                st.write(payload['result'].status + ': ' + payload['result'].reason)
                if payload['result'].source:
                    sources.append(payload['result'].source)
            for hit in payload.get('hits', []):
                sources.append(hit.passage)
            if 'sections' in payload:
                for name, entries in payload['sections'].items():
                    if entries:
                        st.subheader(name)
                        for entry in entries:
                            st.write(entry['text'])
                            for source in entry['sources']:
                                st.text(source['text'])
            for i, source in enumerate(sources):
                with st.expander(f'Open saved source {i + 1}'):
                    if isinstance(source, SourceSpan):
                        document = catalog.get(source.page.key, matter)
                        st.caption(f'{document.filename} · {document.key.version} · p. {source.page.page}')
                        if catalog.newer_versions(document.key, matter):
                            st.info('A newer version is available; this is the original citation.')
                        st.image(render_page(document, source.page.page), width='stretch')
                    elif isinstance(source, Passage):
                        st.caption(f'{source.record.document_id} · {source.start}–{source.end}')
                    st.text(source.text)
    source = st.session_state.get('workspace_source')
    if source:
        with st.expander('Source inspector', expanded=True):
            if isinstance(source, SourceSpan):
                document = catalog.get(source.page.key, matter)
                st.caption(f'{document.filename} · {document.key.version} · p. {source.page.page}')
                if catalog.newer_versions(document.key, matter):
                    st.info('A newer version exists; this is the original citation.')
                st.text(source.text)
                st.image(render_page(document, source.page.page), width='stretch')
            elif isinstance(source, Passage):
                st.caption(f'{source.record.document_id} · {source.start}–{source.end}')
                st.text(source.text)
            elif isinstance(source, tuple) and source[0] == matter:
                from vaidh.meetings import client_meeting
                try:
                    meeting = catalog.store.transcript(matter, 'upload-' + source[1])
                except PermissionError:
                    meeting = client_meeting(root, matter)
                if meeting.source_sha256 == source[1]:
                    span = next(s for s in meeting.spans if s.span_id == source[2])
                    st.caption(f'{span.speaker} · {span.turn_id} · {span.start}–{span.end}')
                    st.text(span.text)
