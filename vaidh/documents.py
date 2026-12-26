"""Document identity, matter scope, and immutable PDF versions."""

import json
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class DocumentKey:
    matter: str | None
    document_id: str
    version: str


@dataclass
class Document:
    key: DocumentKey
    filename: str
    title: str
    language: str
    content: bytes = field(repr=False)
    pages: tuple[int, ...]
    digest: str
    revision_of: str | None = None
    active_at_start: bool = True
    aliases: list[str] = field(default_factory=list)


class Catalog:
    def __init__(self, root: Path, store=None):
        self.store = store
        self.root = root.resolve()
        self.documents: dict[DocumentKey, Document] = {}
        self.by_content: dict[tuple[str | None, str], Document] = {}
        self.required = json.loads(self.read_input('data/required_inputs.json'))
        manifest = json.loads(self.read_input('data/document_manifest.json'))
        self._public_manifest = {row['path']: row for row in manifest['public_raw_documents']}
        self._pdf_references: dict[str, Document] = {}
        samples = {row['path']: row for row in self.required['pdf_processing_samples']}
        for row in manifest['public_raw_documents']:
            if row['path'] in samples:
                self._load(row, tuple(samples[row['path']]['pages']))
        client_paths = self.required['client_files']
        private_paths = set(client_paths['client_a']) | set(client_paths['client_b'])
        for row in manifest['private_matter_documents']:
            if row['path'] in private_paths:
                self._load(row, (1,))
        if store:
            for matter in [None, *(m['id'] for m in store.matters(include_archived=True))]:
                for row in store.documents(matter):
                    key = DocumentKey(matter, row['id'], row['version'])
                    if key in self.documents:
                        self.documents[key].aliases = row['aliases']
                        continue
                    content = store.read_blob(matter, row['digest'])
                    self._register(Document(key, row['filename'], row['filename'], row['language'], content,
                                            tuple(row['pages']), row['digest'], row.get('revision_of'),
                                            False, row['aliases']))

    def _persist(self, document):
        if self.store:
            self.store.blob(document.key.matter, document.content)
            self.store.put_document(document.key.matter, {'id': document.key.document_id, 'version': document.key.version,
                'filename': document.filename, 'language': document.language, 'digest': document.digest,
                'pages': document.pages, 'aliases': document.aliases, 'revision_of': document.revision_of})

    def import_revision(self, previous, filename, content, matter, language, page_count):
        from vaidh.pdf import page_count as actual_page_count
        if actual_page_count(content) != page_count:
            raise ValueError('PDF page count differs from the supplied metadata.')
        original = self.get(previous, matter)
        if not content or page_count < 1:
            raise ValueError('The PDF must contain pages.')
        versions = [d for d in self.list_for(matter) if d.key.document_id == previous.document_id]
        version = 'v' + str(max((int(d.key.version[1:]) for d in versions if d.key.version[1:].isdigit()), default=0) + 1)
        document = Document(DocumentKey(matter, previous.document_id, version), Path(filename).name, original.title,
                            language, content, tuple(range(1, page_count + 1)), sha256(content).hexdigest(), previous.version, False)
        if any(d.digest == document.digest for d in versions):
            raise ValueError('These bytes already belong to an existing version.')
        self._persist(document)
        self._register(document)
        return document

    def read_input(self, relative_path: str) -> bytes:
        path = (self.root / relative_path).resolve()
        if not path.is_relative_to(self.root / 'data'):
            raise ValueError('The input path must be inside the data directory.')
        return path.read_bytes()

    def _load(self, row: dict, pages: tuple[int, ...]) -> None:
        self._register(self._read_document(row, pages))

    def _read_document(self, row: dict, pages: tuple[int, ...]) -> Document:
        content = self.read_input(row['path'])
        digest = sha256(content).hexdigest()
        if digest != row['sha256']:
            raise ValueError(f"Source checksum differs from the manifest for {Path(row['path']).name}.")
        filename = Path(row['path']).name
        return Document(
            key=DocumentKey(row.get('matter_id'), row['document_id'], row['version_id']),
            filename=filename,
            title=row.get('title', filename),
            language=row['language'],
            content=content,
            pages=pages,
            digest=digest,
            revision_of=row.get('revision_of'),
            active_at_start=row.get('active_at_start', True),
        )

    def reference_pdf(self, digest: str) -> Document:
        if digest in self._pdf_references:
            return self._pdf_references[digest]
        for entry in self.required['source_references']:
            row = self._public_manifest[entry['path']]
            if row['sha256'] == digest:
                document = self._read_document(row, tuple(entry['clean_extract_pages']))
                self._pdf_references[digest] = document
                return document
        raise KeyError('No supplied public PDF matches the corpus source.')

    def _register(self, document: Document) -> None:
        if document.key in self.documents:
            raise ValueError('A document with this ID and version already exists.')
        self.documents[document.key] = document
        self.by_content[(document.key.matter, document.digest)] = document

    def import_upload(
        self, filename: str, content: bytes, matter: str | None, language: str, page_count: int
    ) -> tuple[Document, bool]:
        from vaidh.pdf import page_count as actual_page_count
        if actual_page_count(content) != page_count or page_count < 1:
            raise ValueError('PDF page count differs from the supplied metadata.')
        filename = Path(filename.replace('\\', '/')).name or 'upload.pdf'
        digest = sha256(content).hexdigest()
        existing = self.by_content.get((matter, digest))
        if existing is not None:
            if filename != existing.filename and filename not in existing.aliases:
                existing.aliases.append(filename)
                self._persist(existing)
            return existing, True
        document = Document(
            key=DocumentKey(matter, f'upload-{digest}', 'v1'),
            filename=filename,
            title=filename,
            language=language,
            content=content,
            pages=tuple(range(1, page_count + 1)),
            digest=digest,
        )
        self._persist(document)
        self._register(document)
        return document, False

    def get(self, key: DocumentKey, matter: str | None) -> Document:
        if key.matter is not None and key.matter != matter:
            raise PermissionError('This source is outside the selected matter.')
        return self.documents[key]

    def list_for(self, matter: str | None) -> list[Document]:
        return [document for document in self.documents.values() if document.key.matter == matter]

    def newer_versions(self, key: DocumentKey, matter: str | None) -> list[Document]:
        self.get(key, matter)
        return [
            document for document in self.list_for(key.matter)
            if document.key.document_id == key.document_id and document.revision_of == key.version
        ]
