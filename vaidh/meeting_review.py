"""Audited human review overlays; raw predictions are never changed."""
import json
import streamlit as st
from vaidh.meetings import LABELS
from vaidh.meeting_minutes import generate_minutes
from vaidh.workspace import ConflictError


def reviewed_predictions(predictions, events):
    latest = {e['span']: e['role'] for e in events}
    return [dict(row, label=latest[row['span_id']], original_label=row['label'])
            if latest.get(row['span_id']) else dict(row) for row in predictions]


def show_review(store, meeting, digest, run):
    events = store.reviews(meeting.matter_id, meeting.meeting_id, meeting.source_sha256, digest)
    latest = {e['span']: e for e in events}
    effective = reviewed_predictions(run['predictions'], events)
    by_id = {r['span_id']: r for r in run['predictions']}
    with st.expander('Review and correct roles'):
        st.dataframe([{'Span': s.span_id, 'Speaker': s.speaker, 'Source': s.text,
                       'Original role': by_id[s.span_id]['label'], 'Confidence': by_id[s.span_id]['confidence'],
                       'Reviewed role': latest.get(s.span_id, {}).get('role') or by_id[s.span_id]['label'],
                       'Status': 'Reviewed' if s.span_id in latest else 'Unreviewed'} for s in meeting.spans], hide_index=True)
        spans = {s.span_id: s for s in meeting.spans}
        selected_span = st.selectbox('Span to review', list(spans),
                                     format_func=lambda identifier: f'{identifier} · {spans[identifier].text}',
                                     key='review-span')
        span = spans[selected_span]
        role = st.selectbox('Reviewed role', LABELS, index=LABELS.index(latest.get(span.span_id, {}).get('role') or by_id[span.span_id]['label']),
                            key=f'review-role-{span.span_id}')
        note = st.text_input('Reviewer note (optional)', key=f'review-note-{span.span_id}')
        revision = events[-1]['id'] if events else 0
        expected_key = f'review-revision-{meeting.source_sha256}-{digest}'
        expected = st.session_state.setdefault(expected_key, revision)
        save = st.button('Save role correction', key='review-save')
        restore = st.button('Restore original model role', key='review-restore')
        if save or restore:
            try:
                store.correct(meeting.matter_id, meeting.meeting_id, meeting.source_sha256, digest, span.span_id,
                              None if restore else role, note, expected)
                st.session_state.pop(expected_key, None)
                st.rerun()
            except ConflictError as error:
                st.warning(str(error))
                if st.button('Reload review'):
                    st.session_state.pop(expected_key, None)
                    st.rerun()
        st.download_button('Export correction history', json.dumps({'matter_id': meeting.matter_id,
            'meeting_id': meeting.meeting_id, 'source_sha256': meeting.source_sha256,
            'model_sha256': digest, 'events': events}, indent=2), 'corrections.json')
    minutes = generate_minutes(meeting, effective)
    view = st.radio('Minutes version', ['Model minutes', 'Reviewed minutes'], horizontal=True)
    if view == 'Reviewed minutes':
        text = '# Reviewed meeting minutes\n\n' + '\n\n'.join(
            f'## {name}\n' + '\n'.join(f'- {e["speaker"]}: {e["text"]} '
                f'[{", ".join(s["span_id"] for s in e["sources"])}]' for e in entries)
            for name, entries in minutes['sections'].items() if entries)
        st.download_button('Export reviewed minutes', text, 'reviewed-minutes.md')
        if st.button('Save reviewed minutes'):
            store.save(meeting.matter_id, 'meeting', meeting.meeting_id,
                       dict(minutes, model_sha256=digest, review_revision=revision))
        return dict(run, minutes=minutes)
    return run
