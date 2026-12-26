import tempfile
import unittest
from pathlib import Path
from vaidh.workspace import Workspace, ConflictError, decode
from vaidh.documents import Catalog, DocumentKey
from vaidh.meeting_review import reviewed_predictions

ROOT = Path(__file__).resolve().parents[1]


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'workspace'
        self.store = Workspace(self.path)

    def test_reopen_history_scope_and_safe_decode(self):
        identifier = self.store.save('matter-a', 'claim', 'Example', {'claim': 'example', 'key': DocumentKey('matter-a','a','v1')})
        reopened = Workspace(self.path)
        self.assertEqual(reopened.load('matter-a', identifier)['key'], DocumentKey('matter-a','a','v1'))
        with self.assertRaises(PermissionError):
            reopened.load('matter-b', identifier)
        self.assertEqual(reopened.history('matter-b'), [])
        with self.assertRaises(ValueError):
            decode({'$type':['os','system'], 'fields':{}})

    def test_reviews_are_append_only_optimistic_and_source_bound(self):
        args = ('matter-a', 'meeting', 'hash', 'model')
        self.store.correct(*args, 'S1', 'FACT', 'historical date', 0)
        first = self.store.reviews(*args)
        with self.assertRaises(ConflictError):
            self.store.correct(*args, 'S1', 'DEADLINE', '', 0)
        self.store.correct(*args, 'S1', None, 'restore', first[-1]['id'])
        events = self.store.reviews(*args)
        self.assertEqual(len(events), 2)
        self.assertEqual(self.store.reviews('matter-b', *args[1:]), [])
        self.assertEqual(self.store.reviews('matter-a', 'meeting', 'changed', 'model'), [])
        original = [{'span_id':'S1','label':'DEADLINE','confidence':0.8}]
        self.assertEqual(reviewed_predictions(original, first)[0]['label'], 'FACT')
        self.assertEqual(reviewed_predictions(original, events), original)

    def test_blobs_settings_and_normal_reset_survive(self):
        digest = self.store.blob('matter-a', b'content')
        self.store.set_setting('matter-a','active_reply','v2')
        reopened = Workspace(self.path)
        self.assertEqual(reopened.read_blob('matter-a', digest), b'content')
        self.assertEqual(reopened.setting('matter-a','active_reply'), 'v2')
        with self.assertRaises(FileNotFoundError):
            reopened.read_blob('matter-b', digest)
        with self.assertRaises(PermissionError):
            reopened.reset_demo()
        self.assertTrue((self.path / 'before-v1.sqlite3').is_file())

    @unittest.skipUnless((ROOT/'data/document_manifest.json').exists(), 'local data')
    def test_upload_alias_and_correction_survive_catalog_restart(self):
        catalog = Catalog(ROOT, self.store)
        source = catalog.get(DocumentKey('matter-a','matter-a-petition','v1'),'matter-a')
        uploaded, _ = catalog.import_upload('uploaded.pdf', source.content, 'matter-b', 'en', 1)
        catalog.import_upload('alias.pdf', source.content, 'matter-b','en',1)
        old = DocumentKey('matter-a','matter-a-response','v1')
        corrected = catalog.import_revision(old,'corrected.pdf',source.content,'matter-a','en',1)
        restarted = Catalog(ROOT, Workspace(self.path))
        self.assertIn('alias.pdf', restarted.get(uploaded.key,'matter-b').aliases)
        self.assertEqual(restarted.get(corrected.key,'matter-a').digest, source.digest)
        self.assertEqual(restarted.get(old,'matter-a').key, old)
        with self.assertRaises(PermissionError):
            restarted.get(corrected.key,'matter-b')

    def test_demo_reset_does_not_touch_normal_store(self):
        self.store.set_setting('matter-a','active_reply','v2')
        demo = Workspace(Path(self.temp.name)/'demo-workspace')
        demo.set_setting('matter-a','active_reply','v3')
        demo.reset_demo()
        self.assertIsNone(demo.setting('matter-a','active_reply'))
        self.assertEqual(self.store.setting('matter-a','active_reply'), 'v2')

    @unittest.skipUnless((ROOT/'.vaidh/meetings/evaluation.json').exists(), 'trained model')
    def test_role_review_ui_save_restore_and_history(self):
        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest
        with patch.dict('os.environ', {'VAIDH_WORKSPACE_DIR': str(self.path), 'VAIDH_DEMO': '0'}):
            app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=60).run()
            app.sidebar.radio[1].set_value('Meeting minutes').run()
            if 'meeting_run' not in app.session_state:
                app.button(key='meeting-predict').click().run()
            original = [dict(r) for r in app.session_state.meeting_run['predictions']]
            selector = next(s for s in app.selectbox if s.label == 'Span to review')
            selector.select('S009').run()
            app.selectbox(key='review-role-S009').select('FACT').run()
            app.button(key='review-save').click().run()
            self.assertFalse(app.exception)
            key = app.session_state.meeting_run['key']
            args = ('matter-a', 'matter-a-meeting', key[1], key[2])
            self.assertEqual(self.store.reviews(*args)[-1]['role'], 'FACT')
            self.assertEqual(app.session_state.meeting_run['predictions'], original)
            next(r for r in app.radio if r.label == 'Minutes version').set_value('Reviewed minutes').run()
            next(b for b in app.button if b.label == 'Save reviewed minutes').click().run()
            self.assertEqual(self.store.history('matter-a')[0]['kind'], 'meeting')
            app.button(key='review-restore').click().run()
            self.assertIsNone(self.store.reviews(*args)[-1]['role'])
            self.assertEqual(len(self.store.reviews(*args)), 2)


if __name__ == '__main__':
    unittest.main()
