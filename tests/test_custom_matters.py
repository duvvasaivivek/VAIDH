import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from vaidh.workspace import Workspace
from vaidh.documents import Catalog, DocumentKey
from vaidh.transcripts import parse_transcript

ROOT = Path(__file__).resolve().parents[1]


class CustomMatterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/'workspace'
        self.store = Workspace(self.path)

    def test_migrate_create_rename_archive_reopen_and_scope(self):
        case = self.store.create_matter('New contract dispute')
        with self.assertRaises(ValueError):
            self.store.create_matter('new contract dispute')
        self.store.set_setting(case,'example','saved')
        self.store.update_matter(case, 'Renamed case', True)
        reopened = Workspace(self.path)
        self.assertNotIn(case,[m['id'] for m in reopened.matters()])
        self.assertEqual(reopened.setting(case,'example'),'saved')
        reopened.update_matter(case,'Renamed case',False)
        self.assertIn(case,[m['id'] for m in reopened.matters()])
        with self.assertRaises(PermissionError):
            reopened.history('../outside')
        self.assertTrue((self.path/'before-v2.sqlite3').is_file())

    def test_transcript_offsets_unknown_speakers_and_private_restart(self):
        case = self.store.create_matter('Transcript test')
        text = '[M1] Alice: I will collect the records.\nBob: The deadline is Friday.\n'
        meeting = parse_transcript(text, case)
        self.assertEqual([s.speaker for s in meeting.spans], ['Alice','Bob'])
        self.assertTrue(all(text[s.start:s.end]==s.text for s in meeting.spans))
        self.store.save_transcript(case,'Call',meeting)
        reopened = Workspace(self.path)
        self.assertEqual(reopened.transcript(case,meeting.meeting_id),meeting)
        with self.assertRaises(PermissionError):
            reopened.transcript('matter-b',meeting.meeting_id)
        plain = parse_transcript('No speaker markers here.','matter-a')
        self.assertEqual(plain.spans[0].speaker,'Not stated')
        long = parse_transcript('Alice: ' + 'x'*1000, case)
        self.assertTrue(all(len(s.text)<=160 for s in long.spans))
        with self.assertRaises(ValueError):
            parse_transcript('  ',case)

    @unittest.skipUnless((ROOT/'data/document_manifest.json').exists(),'local data')
    def test_custom_pdf_comparison_ui_and_meeting_inference(self):
        case = self.store.create_matter('My own case')
        catalog = Catalog(ROOT,self.store)
        for name in ('matter-a-petition','matter-a-response'):
            document = catalog.get(DocumentKey('matter-a',name,'v1'),'matter-a')
            catalog.import_upload(name+'.pdf',document.content,case,'en',1)
        meeting = parse_transcript('Alice: I will collect the records by Friday.\nBob: Agreed.',case)
        self.store.save_transcript(case,'Imported call',meeting)
        with patch.dict('os.environ',{'VAIDH_WORKSPACE_DIR':str(self.path),'VAIDH_DEMO':'0'}):
            app = AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
            app.sidebar.radio[0].set_value('My own case').run()
            self.assertFalse(app.exception)
            self.assertTrue(app.checkbox(key=f'flexible-{case}').value)
            self.assertTrue(any(s.label=='First PDF' for s in app.selectbox))
            app.sidebar.radio[1].set_value('Meeting minutes').run()
            app.button(key='meeting-predict').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state.meeting_run['predictions']),len(meeting.spans))
            self.assertEqual(app.session_state.meeting_run['key'][0],case)
            app.sidebar.radio[0].set_value('Client B').run()
            self.assertNotIn('meeting_run',app.session_state)
            self.assertFalse(any('Imported call' in s.options for s in app.selectbox))

    def test_create_empty_matter_ui(self):
        with patch.dict('os.environ',{'VAIDH_WORKSPACE_DIR':str(self.path),'VAIDH_DEMO':'0'}):
            app = AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
            app.text_input(key='new-matter-name').set_value('Empty new case').run()
            app.button(key='create-matter').click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.sidebar.radio[0].value,'Empty new case')
            self.assertTrue(any('Upload at least two' in i.value for i in app.info))


if __name__=='__main__':
    unittest.main()
