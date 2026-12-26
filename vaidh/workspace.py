"""Local transactional workspace. No pickle or executable payloads are stored."""
import importlib
import json
import sqlite3
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

ALLOWED = {'vaidh.documents': {'DocumentKey'}, 'vaidh.pdf': {'PageText', 'SourceSpan'},
           'vaidh.search': {'Record', 'PageRange', 'Passage', 'Hit', 'Filters'},
           'vaidh.answers': {'AnswerPart'}, 'vaidh.legal_graph': {'Link', 'GraphPath'},
           'vaidh.claims': {'Check'}, 'vaidh.retrieval_refinement': {'Profile'}}
ALLOWED['vaidh.meetings'] = {'Meeting', 'MeetingSpan'}


def encode(value):
    if is_dataclass(value):
        module, name = type(value).__module__, type(value).__name__
        if name not in ALLOWED.get(module, set()):
            raise ValueError('Unsupported workspace value.')
        return {'$type': [module, name], 'fields': {f.name: encode(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, tuple):
        return {'$tuple': [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    return value


def decode(value):
    if isinstance(value, list):
        return [decode(v) for v in value]
    if isinstance(value, dict):
        if '$tuple' in value:
            return tuple(decode(v) for v in value['$tuple'])
        if '$type' in value:
            module, name = value['$type']
            if name not in ALLOWED.get(module, set()):
                raise ValueError('Unsupported workspace type.')
            return getattr(importlib.import_module(module), name)(**{k: decode(v) for k, v in value['fields'].items()})
        return {k: decode(v) for k, v in value.items()}
    return value


class ConflictError(ValueError):
    pass


class Workspace:
    def __init__(self, directory: Path):
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / 'workspace.sqlite3'
        with self.connect() as db:
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version > 2:
                raise ValueError('Workspace is newer than this application; restore a compatible backup.')
            if version == 0:
                backup = sqlite3.connect(self.directory / 'before-v1.sqlite3')
                db.backup(backup)
                backup.close()
                db.executescript('''
                    CREATE TABLE IF NOT EXISTS documents(scope TEXT, id TEXT, version TEXT, payload TEXT,
                        PRIMARY KEY(scope,id,version));
                    CREATE TABLE IF NOT EXISTS settings(scope TEXT, name TEXT, value TEXT, PRIMARY KEY(scope,name));
                    CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY, scope TEXT, kind TEXT, title TEXT,
                        created TEXT, payload TEXT);
                    CREATE TABLE IF NOT EXISTS reviews(id INTEGER PRIMARY KEY AUTOINCREMENT, scope TEXT,
                        meeting TEXT, source TEXT, model TEXT, span TEXT, role TEXT, note TEXT, created TEXT);
                    PRAGMA user_version=1;
                ''')
            if version < 2:
                backup = sqlite3.connect(self.directory / 'before-v2.sqlite3')
                db.backup(backup)
                backup.close()
                db.executescript('''BEGIN IMMEDIATE;
                    CREATE TABLE IF NOT EXISTS matters(id TEXT PRIMARY KEY, name TEXT UNIQUE COLLATE NOCASE,
                        archived INTEGER NOT NULL DEFAULT 0);
                    INSERT OR IGNORE INTO matters VALUES('matter-a','Client A',0);
                    INSERT OR IGNORE INTO matters VALUES('matter-b','Client B',0);
                    CREATE TABLE IF NOT EXISTS transcripts(scope TEXT, id TEXT, title TEXT, payload TEXT,
                        PRIMARY KEY(scope,id));
                    PRAGMA user_version=2;
                    COMMIT;''')

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA journal_mode=WAL')
        return db

    def scope(self, matter):
        if matter is not None:
            with self.connect() as db:
                if not db.execute('SELECT 1 FROM matters WHERE id=?', (matter,)).fetchone():
                    raise PermissionError('Unknown matter.')
        return matter or 'shared'

    def matters(self, include_archived=False):
        with self.connect() as db:
            return [dict(zip(('id','name','archived'), r)) for r in db.execute(
                'SELECT id,name,archived FROM matters WHERE archived=0 OR ? ORDER BY rowid', (include_archived,))]

    def create_matter(self, name):
        name = name.strip()
        if not name or len(name) > 100 or name.casefold() == 'shared pdfs':
            raise ValueError('Use a unique matter name of 1–100 characters.')
        identifier = 'matter-' + uuid4().hex
        with self.connect() as db:
            try:
                db.execute('INSERT INTO matters VALUES(?,?,0)', (identifier, name))
            except sqlite3.IntegrityError as error:
                raise ValueError('That matter name already exists.') from error
        return identifier

    def update_matter(self, matter, name, archived=False):
        self.scope(matter)
        name = name.strip()
        if matter in ('matter-a','matter-b'):
            raise ValueError('The supplied example matters are fixed; create your own matter to manage it.')
        if not name or len(name) > 100 or name.casefold() in ('client a','client b','shared pdfs'):
            raise ValueError('Choose a unique matter name of 1–100 characters.')
        with self.connect() as db:
            try:
                db.execute('UPDATE matters SET name=?,archived=? WHERE id=?', (name, int(archived), matter))
            except sqlite3.IntegrityError as error:
                raise ValueError('That matter name already exists.') from error

    def save_transcript(self, matter, title, meeting):
        if matter is None or meeting.matter_id != matter:
            raise PermissionError('A transcript must belong to the selected private matter.')
        scope = self.scope(matter)
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO transcripts VALUES(?,?,?,?)',
                       (scope, meeting.meeting_id, title[:150], json.dumps(encode(meeting))))

    def transcripts(self, matter):
        with self.connect() as db:
            return [dict(zip(('id','title'), r)) for r in db.execute('SELECT id,title FROM transcripts WHERE scope=?', (self.scope(matter),))]

    def transcript(self, matter, identifier):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM transcripts WHERE scope=? AND id=?', (self.scope(matter), identifier)).fetchone()
        if not row:
            raise PermissionError('Transcript is unavailable in this matter.')
        return decode(json.loads(row[0]))

    def put_document(self, matter, row):
        scope = self.scope(matter)
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT payload FROM documents WHERE scope=? AND id=? AND version=?',
                             (scope, row['id'], row['version'])).fetchone()
            if old:
                previous = json.loads(old[0])
                if previous['digest'] != row['digest']:
                    raise ConflictError('This version was saved by another operation. Reload and retry.')
                row = dict(row, aliases=sorted(set(previous['aliases']) | set(row['aliases'])))
            db.execute('INSERT OR REPLACE INTO documents VALUES(?,?,?,?)',
                       (scope, row['id'], row['version'], json.dumps(row)))

    def documents(self, matter):
        with self.connect() as db:
            return [json.loads(r[0]) for r in db.execute('SELECT payload FROM documents WHERE scope=?', (self.scope(matter),))]

    def blob(self, matter, content):
        digest = sha256(content).hexdigest()
        directory = self.directory / 'blobs' / self.scope(matter)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / digest
        if not path.exists():
            temporary = directory / uuid4().hex
            temporary.write_bytes(content)
            temporary.replace(path)
        return digest

    def read_blob(self, matter, digest):
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Invalid content hash.')
        content = (self.directory / 'blobs' / self.scope(matter) / digest).read_bytes()
        if sha256(content).hexdigest() != digest:
            raise ValueError('Stored PDF checksum mismatch.')
        return content

    def setting(self, matter, name, default=None):
        with self.connect() as db:
            row = db.execute('SELECT value FROM settings WHERE scope=? AND name=?', (self.scope(matter), name)).fetchone()
        return json.loads(row[0]) if row else default

    def set_setting(self, matter, name, value):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO settings VALUES(?,?,?)', (self.scope(matter), name, json.dumps(value)))

    def save(self, matter, kind, title, payload):
        identifier = uuid4().hex
        with self.connect() as db:
            db.execute('INSERT INTO history VALUES(?,?,?,?,?,?)', (identifier, self.scope(matter), kind, title,
                       datetime.now(timezone.utc).isoformat(), json.dumps(encode(payload))))
        return identifier

    def history(self, matter):
        with self.connect() as db:
            return [dict(zip(('id', 'kind', 'title', 'created'), row)) for row in db.execute(
                'SELECT id,kind,title,created FROM history WHERE scope=? ORDER BY created DESC LIMIT 100', (self.scope(matter),))]

    def load(self, matter, identifier):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM history WHERE scope=? AND id=?', (self.scope(matter), identifier)).fetchone()
        if not row:
            raise PermissionError('Saved result is outside this matter or unavailable.')
        return decode(json.loads(row[0]))

    def reviews(self, matter, meeting, source, model):
        with self.connect() as db:
            rows = db.execute('SELECT id,span,role,note,created FROM reviews WHERE scope=? AND meeting=? AND source=? AND model=? '
                              'ORDER BY id', (self.scope(matter), meeting, source, model)).fetchall()
        return [dict(zip(('id', 'span', 'role', 'note', 'created'), row)) for row in rows]

    def correct(self, matter, meeting, source, model, span, role, note, expected):
        from vaidh.meetings import LABELS
        if role is not None and role not in LABELS:
            raise ValueError('Unknown meeting role.')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            latest = db.execute('SELECT COALESCE(MAX(id),0) FROM reviews WHERE scope=? AND meeting=? AND source=? AND model=?',
                                (self.scope(matter), meeting, source, model)).fetchone()[0]
            if latest != expected:
                raise ConflictError('Another review was saved. Reload before saving your change.')
            db.execute('INSERT INTO reviews(scope,meeting,source,model,span,role,note,created) VALUES(?,?,?,?,?,?,?,?)',
                       (self.scope(matter), meeting, source, model, span, role, note, datetime.now(timezone.utc).isoformat()))

    def reset_demo(self):
        if self.directory.name != 'demo-workspace':
            raise PermissionError('Only the isolated demo workspace can be reset.')
        with self.connect() as db:
            for table in ('documents', 'settings', 'history', 'reviews', 'transcripts'):
                db.execute(f'DELETE FROM {table}')
            db.execute("DELETE FROM matters WHERE id NOT IN ('matter-a','matter-b')")

    def export_training_reviews(self, root):
        from vaidh.meetings import manifest
        entries = manifest(root)
        with self.connect() as db:
            rows = db.execute('SELECT scope,meeting,source,model,span,role,note,created FROM reviews ORDER BY id').fetchall()
        result = []
        latest = {tuple(row[:5]): row for row in rows}
        for row in latest.values():
            item = dict(zip(('scope','meeting','source','model','span','role','note','created'), row))
            entry = entries.get(item['meeting'])
            if entry and entry['split'] == 'train' and entry['sha256'] == item['source'] and item['role']:
                result.append(item)
        return result
