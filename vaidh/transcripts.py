"""Offset-preserving import of plain UTF-8 meeting transcripts without gold annotations."""
import re
from hashlib import sha256
from vaidh.meetings import Meeting, MeetingSpan

_TURN = re.compile(r'(?m)^(?:\[([^\]\r\n]+)\]\s*)?([\w][\w .\-\x27]{0,60}):[ \t]*')


def parse_transcript(text, matter, date='Not stated'):
    if matter is None or not text.strip():
        raise ValueError('Provide a nonempty transcript in a private matter.')
    if len(text.encode('utf-8')) > 2_000_000:
        raise ValueError('Transcript limit is 2 MB.')
    digest = sha256(text.encode('utf-8')).hexdigest()
    turns = list(_TURN.finditer(text))
    spans = []

    def segment(start, end, turn, speaker):
        for match in re.finditer(r'\S[^\n]*?(?:[.!?](?=\s|$)|(?=\n|$))', text[start:end]):
            left, right = start + match.start(), start + match.end()
            # Bound the target length so long unpunctuated lines cannot exceed the model's input budget.
            words = list(re.finditer(r'\S+', text[left:right]))
            ranges = []
            for word in words:
                for offset in range(word.start(), word.end(), 160):
                    a, b = left + offset, left + min(word.end(), offset + 160)
                    if ranges and b - ranges[-1][0] <= 160:
                        ranges[-1] = (ranges[-1][0], b)
                    else:
                        ranges.append((a,b))
            for a,b in ranges:
                spans.append(MeetingSpan(f'S{len(spans)+1:04d}', turn, speaker, a, b, text[a:b]))

    if turns:
        if text[:turns[0].start()].strip():
            segment(0, turns[0].start(), 'T0000', 'Not stated')
        for i, match in enumerate(turns):
            segment(match.end(), turns[i+1].start() if i+1 < len(turns) else len(text),
                    f'T{i+1:04d}', match[2].strip())
    else:
        segment(0, len(text), 'T0001', 'Not stated')
    if not spans:
        raise ValueError('No spoken text could be identified.')
    return Meeting('upload-' + digest, 'workspace transcript', digest, date or 'Not stated', matter, text, tuple(spans))


def import_transcript(store, matter):
    import streamlit as st
    with st.expander('Import meeting transcript'):
        title = st.text_input('Meeting title', key=f'transcript-title-{matter}')
        date = st.text_input('Meeting date (optional)', key=f'transcript-date-{matter}')
        upload = st.file_uploader('UTF-8 transcript (.txt)', type=['txt'], max_upload_size=2, key=f'transcript-file-{matter}')
        pasted = st.text_area('Or paste transcript', key=f'transcript-paste-{matter}',
                              help='Speaker: text, optionally preceded by [turn ID]. Without speaker markers, speakers remain Not stated.')
        if st.button('Import transcript', key=f'transcript-import-{matter}'):
            try:
                if upload and pasted.strip():
                    raise ValueError('Choose either the file or pasted text.')
                text = upload.getvalue().decode('utf-8-sig') if upload else pasted
                meeting = parse_transcript(text, matter, date)
                store.save_transcript(matter, title.strip() or (upload.name if upload else 'Imported meeting'), meeting)
                st.success('Transcript saved. Select it below and generate minutes.')
            except (ValueError, UnicodeError) as error:
                st.error(str(error))
