"""Matter-scoped predicted roles, extractive minutes, and transcript citations."""

import json
import logging
from pathlib import Path

import streamlit as st

from vaidh.meeting_minutes import checked_predictions, generate_minutes
from vaidh.meeting_model import MeetingPredictor, checkpoint_digest, model_home
from vaidh.meetings import ARTIFACT_DIR, CONTEXT, LABELS, client_meeting


LOG = logging.getLogger(__name__)


def clear_meeting() -> None:
    if isinstance(st.session_state.get('workspace_source'), tuple):
        st.session_state.pop('workspace_source', None)
    for key in list(st.session_state):
        if str(key).startswith('review-'):
            st.session_state.pop(key, None)
    st.session_state.pop('meeting_run', None)
    st.session_state.pop('meeting_source', None)


@st.cache_resource
def _predictor(root: Path, checkpoint_updated_ns: int, metadata_updated_ns: int) -> MeetingPredictor:
    return MeetingPredictor(root)


@st.cache_data
def _model_digest(path: Path, updated_ns: int) -> str:
    return checkpoint_digest(path)


def _open_source(matter: str, source_hash: str, span_id: str) -> None:
    st.session_state.meeting_source = (matter, source_hash, span_id)
    st.session_state.workspace_source = (matter, source_hash, span_id)


def _saved_predictions(root: Path, meeting, digest: str) -> list[dict] | None:
    path = root / ARTIFACT_DIR / 'predictions' / meeting.matter_id / 'client-a.json'
    try:
        row = json.loads(path.read_text(encoding='utf-8'))
        if (row['matter_id'] != meeting.matter_id or row['meeting_id'] != meeting.meeting_id
                or row['source_sha256'] != meeting.source_sha256 or row['model_sha256'] != digest):
            return None
        checked_predictions(meeting, row['spans'])
        return row['spans']
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _evaluation(root: Path, digest: str) -> None:
    try:
        report = json.loads((root / ARTIFACT_DIR / 'evaluation.json').read_text(encoding='utf-8'))
        if report['model_sha256'] != digest:
            return
        with st.expander('Meeting model evaluation'):
            st.caption(f'{report["meetings"]} evaluation meetings, {report["fine_tuned"]["spans"]} spans. '
                       'Same architecture, labels, spans and context before/after fine-tuning. '
                       'Checkpoint selected on development macro-F1; undefined class scores are zero.')
            st.dataframe([{'Model': name, 'Macro-F1': report[key]['macro_f1']}
                          for name, key in (('Initial 12-label head', 'initial'), ('Fine-tuned', 'fine_tuned'))],
                         hide_index=True)
            st.dataframe([{'Model': name, **row} for name, key in (('Initial', 'initial'), ('Fine-tuned', 'fine_tuned'))
                          for row in report[key]['per_class']], hide_index=True)
    except (OSError, ValueError, KeyError, TypeError):
        st.caption('Run python -m vaidh.evaluate_meetings to prepare the model comparison.')


def show_meeting(root: Path, matter: str | None) -> None:
    st.header('Meeting minutes')
    if matter is None:
        clear_meeting()
        st.info('No meeting is available in this evidence scope.')
        return
    try:
        store = st.session_state.get('workspace_store')
        from vaidh.transcripts import import_transcript
        if store:
            import_transcript(store, matter)
        options = {'Client A preparation meeting': None} if matter == 'matter-a' else {}
        if store:
            options.update({f'{r["title"]} · {r["id"][-8:]}': r['id'] for r in store.transcripts(matter)})
        if not options:
            clear_meeting()
            st.info('No meeting is available in this evidence scope. Import a transcript above.')
            return
        selected = st.selectbox('Meeting', list(options), key=f'meeting-selection-{matter}', on_change=clear_meeting)
        meeting = store.transcript(matter, options[selected]) if options[selected] else client_meeting(root, matter)
        path = model_home(root)
        metadata = json.loads((path / 'training.json').read_text(encoding='utf-8'))
        checkpoint_stat = (path / 'model/model.safetensors').stat()
        digest = _model_digest(path / 'model', checkpoint_stat.st_mtime_ns)
        if (not metadata.get('complete') or metadata['selected_model_sha256'] != digest
                or metadata['labels'] != list(LABELS) or metadata['context'].get('version') != CONTEXT['version']):
            raise ValueError('The meeting model is incomplete or incompatible. Rerun training.')
        key = (matter, meeting.source_sha256, digest)
        run = st.session_state.get('meeting_run')
        if run and run['key'] != key:
            clear_meeting()
            run = None
        if not run:
            predictions = _saved_predictions(root, meeting, digest)
            if predictions:
                run = {'key': key, 'predictions': predictions, 'minutes': generate_minutes(meeting, predictions)}
                st.session_state.meeting_run = run
        st.caption(f'{selected} · {meeting.meeting_date}. '
                   'Minutes use predicted roles and exact transcript excerpts. Statements remain attributed assertions.')
        if st.button('Re-run meeting model' if run else 'Generate meeting minutes', key='meeting-predict'):
            with st.spinner('Classifying meeting spans on the CPU...'):
                predictor = _predictor(root, checkpoint_stat.st_mtime_ns, (path / 'training.json').stat().st_mtime_ns)
                predictions = predictor.classify(meeting)
                clear_meeting()
                run = {'key': key, 'predictions': predictions, 'minutes': generate_minutes(meeting, predictions)}
                st.session_state.meeting_run = run
        if run:
            from vaidh.meeting_review import show_review
            store = st.session_state.get('workspace_store')
            if store:
                run = show_review(store, meeting, digest, run)
            minutes, transcript = st.columns([3, 2])
            with minutes:
                st.subheader('Source-linked minutes')
                for section, entries in run['minutes']['sections'].items():
                    if not entries:
                        continue
                    with st.expander(section, expanded=section in ('Actions', 'Decisions')):
                        for i, entry in enumerate(entries):
                            st.write(f'{entry["speaker"]}: {entry["text"]}')
                            if entry.get('resolution_reason'):
                                st.caption(entry['resolution_reason'])
                            if entry['label'] == 'ACTION_ITEM':
                                st.caption(f'Owner: {entry["owner"] or "Not stated"} · '
                                           f'Deadline: {entry["deadline"] or "Not stated"} · {entry["state"]}')
                                if 'original_deadline' in entry:
                                    st.caption(f'Previously recorded deadline: {entry["original_deadline"] or "Not stated"}')
                            elif entry.get('state'):
                                st.caption(entry['state'])
                            for source in entry['sources']:
                                st.button(f'Open {source["turn_id"]} · {source["span_id"]}',
                                          key=f'meeting-cite-{entry["label"]}-{i}-{source["span_id"]}',
                                          on_click=_open_source, args=(matter, meeting.source_sha256, source['span_id']))
            with transcript:
                st.subheader('Meeting source')
                selected = st.session_state.get('meeting_source')
                if selected and selected[:2] == (matter, meeting.source_sha256):
                    span = next(span for span in meeting.spans if span.span_id == selected[2])
                    st.markdown(f'**{span.turn_id} · {span.speaker} · {span.span_id}**')
                    st.text(span.text)
                    st.caption(f'Characters {span.start}–{span.end}, end exclusive · '
                               f'{meeting.meeting_id} · source {meeting.source_sha256[:12]}')
                    st.text(meeting.text[max(0, span.start - 220):min(len(meeting.text), span.end + 220)])
                else:
                    st.caption('Select a source under a minute to inspect its exact transcript passage.')
                with st.expander('Full transcript'):
                    st.text(meeting.text)
            by_id = {row['span_id']: row for row in run['predictions']}
            with st.expander('Predicted semantic roles'):
                st.dataframe([{'Span': span.span_id, 'Turn': span.turn_id, 'Speaker': span.speaker,
                               'Predicted role': by_id[span.span_id]['label'],
                               'Confidence': by_id[span.span_id]['confidence'], 'Source text': span.text}
                              for span in meeting.spans], hide_index=True)
            st.caption(run['minutes']['limitations'])
        _evaluation(root, digest)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        clear_meeting()
        LOG.warning('meeting_minutes failed (%s): %s', type(error).__name__, error)
        st.error('Meeting minutes are unavailable. Check the local transcript and model artifacts.')
        st.caption('Prepare the model with python -m vaidh.train_meetings, then python -m vaidh.evaluate_meetings.')
