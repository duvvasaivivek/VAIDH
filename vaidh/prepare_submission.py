"""Build the two-page report, truthful answer notes, demo plan and self-contained code ZIP."""

import json
import os
import zipfile
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from xml.sax.saxutils import escape

from vaidh.documents import Catalog, DocumentKey
from vaidh.evidence import payment_claim
from vaidh.pdf import extract_page
from vaidh.search_index import MODEL_NAME, MODEL_REVISION, model_snapshot


def _read(root, path):
    return json.loads((root / path).read_text(encoding='utf-8'))


def prepare_documents(root: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak

    search = _read(root, '.vaidh/search-evaluation.json')
    reranker = _read(root, '.vaidh/reranker/evaluation.json')
    meeting = _read(root, '.vaidh/meetings/evaluation.json')
    training = _read(root, '.vaidh/meetings/training.json')
    claims = _read(root, '.vaidh/claim-evaluation.json')
    performance = _read(root, '.vaidh/performance.json')
    verification = _read(root, '.vaidh/verification.json')
    output = root / 'output/pdf'
    output.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportBody', fontName='Helvetica', fontSize=9, leading=12,
                              spaceAfter=7, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name='ReportHeading', fontName='Helvetica-Bold', fontSize=12, leading=15,
                              textColor=colors.HexColor('#15405c'), spaceBefore=8, spaceAfter=5))
    story = []

    def paragraph(text):
        story.append(Paragraph(escape(text), styles['ReportBody']))

    def heading(text):
        story.append(Paragraph(escape(text), styles['ReportHeading']))

    def table(rows, widths):
        content = [[Paragraph(escape(str(cell)), styles['ReportBody']) for cell in row] for row in rows]
        result = Table(content, colWidths=widths, hAlign='LEFT')
        result.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8f0f5')),
                                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                                    ('LINEBELOW', (0, 0), (-1, 0), 0.5, colors.HexColor('#8ca9ba')),
                                    ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                                    ('TOPPADDING', (0, 0), (-1, -1), 3)]))
        story.extend([result, Spacer(1, 7)])

    heading('VAIDH | Technical report')
    paragraph('Local applied AI for legal document review. One Streamlit application combines scoped PDF intake, '
              'payment comparison, public-law research, claim checking and source-linked meeting minutes. '
              'All client material in this assignment is synthetic. No paid API or personal account is required for inference.')
    heading('1. Intake and source identity')
    paragraph('Native PDF extraction uses pypdfium2 with English/Hindi OCR fallback. Identity combines matter, document, '
              'version and content hash; duplicate aliases preserve the source. Citations retain physical pages and exact '
              'Unicode offsets. A corrected reply changes the current comparison while the old citation still opens the original. '
              'The petition payment date remains missing. Controlled scans: English CER 0/318 = 0%; Hindi 2/307 = 0.65% '
              '(NFC, collapsed whitespace). Entity extraction: 13/17 reference spans, precision 1.000, recall 0.765, F1 0.867.')
    heading('2. Retrieval and trained reranking')
    paragraph('All 244 supplied records / 1,000,000 words are indexed as 8,795 offset-preserving passages. '
              'BM25, pinned MiniLM cosine retrieval and reciprocal-rank fusion are compared with identical queries and filters. '
              'Passage matches require document ID, text hash and at least 50% reference-span coverage. Answers quote '
              'supporting and limiting source sentences and can abstain.')
    rows = [['Ten public cases', 'Recall@5', 'MRR@5']]
    for method, result in search['mean'].items():
        rows.append([method, f'{result["recall_at_5"]:.3f}', f'{result["mrr_at_5"]:.3f}'])
    for method, result in reranker['mean'].items():
        if method != 'Hybrid':
            rows.append([method.replace('Hybrid + ', ''), f'{result["recall_at_5"]:.3f}', f'{result["mrr_at_5"]:.3f}'])
    table(rows, [310, 90, 90])
    paragraph('Reranking uses 60 reviewed pairs from 20 questions: 45 training pairs across five families, 15 validation '
              'pairs across two held-out families. L2 logistic regression compares lexical features with the same features '
              'plus MiniLM similarity. Validation MRR@5 selected C=0.1 and lexical on a tie; both models were frozen before '
              'public evaluation and reorder the same up-to-20 Hybrid candidates. Q03 improved, but Q10 lost its top-five match. '
              'A separate development-selected refinement retained 0.550 recall with 0.403 MRR. Q02/Q06 lack a reference match in the pool.')
    paragraph('One source-backed ten-record graph is reused for Q01/Q08/Q09. Graph weighting promotes linked passages '
              'within the ranked public corpus; mean Recall@5 stays 0.667 and MRR@5 changes from 0.400 to 0.500. '
              'A mention is not endorsement. Court/date/type restrictions remain enforced, including unknown-metadata handling.')
    heading('3. Claim support')
    paragraph(f'Verified source spans are assessed before expected labels are read. Conservative English payment rules '
              f'distinguish attributed party assertions from court findings, absent information, changed dates and unrelated '
              f'public authority. C03/C04 hold the statement fixed and change its evidence. All nine checks: accuracy '
              f'{claims["accuracy"]:.1%}, false acceptance {claims["false_acceptance_rate"]:.1%}, '
              f'{claims["counts"].get("supported", 0)} supported, {claims["counts"].get("unsupported", 0)} unsupported, '
              f'{claims["undecided_count"]} undecided. C07 is denied before extraction and returns no private source. '
              'This small public suite does not establish general entailment accuracy.')
    story.append(PageBreak())
    heading('4. Contextual meeting fine-tuning')
    paragraph('The pinned MiniLM transformer receives the target span/speaker plus two preceding and two following spans '
              '(320 characters per side, 256 tokens). All 22.7M parameters are fine-tuned. Only source text and speakers enter '
              'the model; labels, split IDs and provenance metadata are excluded. Train: 80 meetings / 3,893 spans; dev: '
              '10 / 316; public: 10 / 337. Fixed 12-label mapping and span boundaries are used before and after training.')
    paragraph(f'AdamW, learning rate 3e-5, batch 24, weight decay 0.01, eight epochs, seed 42, 10% warmup/linear decay and '
              f'inverse-square-root class weighting. Development macro-F1 selected epoch {training["selected_epoch"]} '
              f'({training["selected_dev_macro_f1"]:.4f}) before public scoring. The initial predictor has pretrained weights '
              'and an initialized 12-label head; the trained version uses the same architecture and context. '
              'Training took 164 seconds on an RTX 4050 Laptop GPU, excluding imports/downloads.')
    table([['Same 337 public spans', 'Macro-F1'], ['Initial', f'{meeting["initial"]["macro_f1"]:.4f}'],
           ['Fine-tuned', f'{meeting["fine_tuned"]["macro_f1"]:.4f}']], [380, 110])
    paragraph('Minutes group exact excerpts using predicted roles and limited explicit decision/action-recording rules. '
              'Raw predictions and scores are unchanged by downstream rules. Owners/dates need supporting text; missing '
              'fields remain unset. Later cancellation/revision cues link both passages. FACT, DOCUMENT_STATUS and DECISION '
              'are weaker classes (F1 0.529/0.579/0.533); Client A includes historical-date and unassigned-action errors. '
              'Cross-turn links and paraphrased revisions may be missed. Fictional legal references remain unverified leads.')
    heading('5. Dependability and measured optimization')
    before, after = performance['before'], performance['after']
    table([['CPU Hybrid, same ten requests', 'Before', 'After'],
           ['Mean latency (ms)', f'{before["mean_ms"]:.2f}', f'{after["mean_ms"]:.2f}'],
           ['p95 latency (ms)', f'{before["p95_ms"]:.2f}', f'{after["p95_ms"]:.2f}'],
           ['Sampled peak RSS (MiB)', f'{before["peak_sampled_rss_mib"]:.1f}', f'{after["peak_sampled_rss_mib"]:.1f}'],
           ['Recall@5 / MRR@5', '0.550 / 0.360', '0.550 / 0.360']], [270, 110, 110])
    paragraph(f'NumPy batches replace Python per-posting BM25 arithmetic. Separate workers each warm all ten requests '
              f'once, then run three repeats (30 measured requests per version); no query/result cache. Model/index load '
              f'is excluded and recorded separately. Top-five orders match for every request. Mean speed ratio '
              f'{performance["speedup"]:.2f}x; tail latency and RAM are measured rather than assumed improvements. '
              'RSS is sampled every 10 ms; thermal/background effects and short memory peaks limit precision.')
    paragraph(f'{verification["test_count"]} regression tests passed, with {verification["skipped_tests"]} skipped. '
              'Checks cover duplicate import, corrected/old citations, client switching, scoped meeting/claim outputs, '
              'unavailable model and deliberately unreadable PDF. Failure receipts identify the step/request without '
              'logging private content. Model resources are shared; private outputs are session/matter/source/model scoped '
              'and cleared on client changes. Reset demo restores the original comparison.')
    heading('Reproduction, artifacts and limits')
    paragraph('README contains installation, startup, OCR, indexing, training, evaluation, benchmark and reset commands. '
              'The ZIP includes code, supplied synthetic assessment data, checked annotations, pinned model weights, '
              'embeddings, logs and predictions under .vaidh/. Tests and offline inference are checked from an extracted copy '
              'using the installed pinned Python environment; a separate clean dependency installation is not claimed. '
              'Core libraries: Streamlit, pypdfium2, Tesseract.js, NumPy, scikit-learn, PyTorch and Transformers. '
              'Implementation and documentation were assisted by OpenAI Codex. A human-recorded demo, genuine handwritten '
              'answer scan, upload permissions and final form submission remain the applicant\'s steps.')
    doc = SimpleDocTemplate(str(output / 'technical-report.pdf'), pagesize=(595.28, 841.89),
                            leftMargin=48, rightMargin=48, topMargin=30, bottomMargin=30)
    doc.build(story)
    prepare_notes(root, search, reranker, meeting, performance)


def prepare_notes(root, search, reranker, meeting, performance):
    directory = root / 'submission'
    directory.mkdir(exist_ok=True)
    catalog = Catalog(root)
    duplicate = catalog.get(DocumentKey(None, 'statute-contract-source-hi', 'download-snapshot'), None)
    query = next(row for row in search['cases'] if row['query_id'] == 'Q09')
    top = {method: result['top_5'][0]['document_id'] for method, result in query['results'].items()}
    pairs = [json.loads(line) for line in (root / '.vaidh/reranker/relevance-pairs.jsonl').read_text().splitlines()]
    pair_number, pair = next((i + 1, row) for i, row in enumerate(pairs) if row['kind'] == 'hard_negative')
    reply = catalog.get(DocumentKey('matter-a', 'matter-a-response', 'v1'), 'matter-a')
    original = payment_claim(extract_page(reply, 1, 'Native'))
    b = catalog.get(DocumentKey('matter-b', 'matter-b-note', 'v1'), 'matter-b')
    bank = payment_claim(extract_page(b, 1, 'Native'))
    answers = [
        f'Original reply, physical page 1: source and native extract both say “{original.amount.source.text.strip()}”. '
        'vaidh.pdf.extract_page(mode="Native") retains the amount/date and SourceSpan binds the source offsets; see '
        'tests/test_intake.py::test_payment_citations_target_the_selected_version.',
        f'The two supplied Hindi filenames have the same full SHA-256: {duplicate.digest}. Catalog.import_upload '
        'registers an alias, not another source. DocumentKey(matter-a, matter-a-response, v1), page 1 still opens '
        'the original reply after v2 is selected; tests/test_intake.py records this check.',
        f'Q09 first IDs: {top}. All agree on the Section 74 statute passage. Corpus coverage is 244 records, '
        '1,000,000 words and 8,795 passages; see vaidh.search.SearchIndex.rank and .vaidh/search-evaluation.json cases/Q09.',
        'The examined Section 74 link points to sc-796c056cd27c4167; its exact supporting text is at offsets '
        '23000–23364, with ranked passage 22782–23640. vaidh.legal_graph.LegalGraph uses source-backed mention links. '
        'Across Q01/Q08/Q09, graph-off/on Recall@5 is 0.667/0.667 and MRR@5 is 0.400/0.500; '
        '.vaidh/search-evaluation.json graph/cases stores the paths. This run promotes existing ranked passages.',
        f'Hard-negative JSONL row {pair_number}, question {pair["question_id"]}, document {pair["document_id"]}, '
        f'offsets {pair["offset_start"]}–{pair["offset_end"]}, label 0: {pair["reason"]} '
        'vaidh.relevance.read_pairs rejects public families/questions and 12-word public-reference quotations.',
        'The lexical versus lexical+MiniLM runs change only cosine similarity as an input feature; shared C=0.1. '
        'Both yield Recall@5 0.500 and MRR@5 0.450, versus Hybrid 0.550/0.360. In Q03, document '
        'sc-2438a5933b0f5db1 is first in both rerankers (the matching passage is at 85112); '
        'vaidh.evaluate_reranker and .vaidh/reranker/evaluation.json retain all candidate orders.',
        'The fixed 28 March claim is supported against original evidence (C03), unsupported against corrected '
        '30 March evidence (C04). vaidh.claims.check_claim validates source identity/content. The petition payment '
        'date is Field(value=None), not a borrowed invoice or reply date; .vaidh/claim-evaluation.json records both decisions.',
        f'Fine-tuning changes public macro-F1 from {meeting["initial"]["macro_f1"]:.4f} to '
        f'{meeting["fine_tuned"]["macro_f1"]:.4f}; see vaidh.train_meetings and .vaidh/meetings/evaluation.json. '
        'Client A S033 needs S034’s “recording this as an action” context. meeting_minutes.generate_minutes leaves '
        'the certificate owner/deadline unset and keeps later decision/revision citations. Raw role errors remain documented.',
        f'A current reply states 30 March; its old v1 citation still opens 28 March. After selecting B, '
        f'its note states {bank.amount.value}, {bank.date.value}. Catalog.get checks matter ownership; '
        'app.clear_matter_context clears private sources, minutes, claims and page/preview caches. '
        'See tests/test_intake.py and tests/test_claims.py scope-switch checks.',
        f'NumPy BM25 arithmetic replaces per-posting Python loops in SparseIndex.scores. CPU Hybrid mean latency '
        f'{performance["before"]["mean_ms"]:.2f} → {performance["after"]["mean_ms"]:.2f} ms; sampled peak RSS '
        f'{performance["before"]["peak_sampled_rss_mib"]:.1f} → {performance["after"]["peak_sampled_rss_mib"]:.1f} MiB. '
        'Each version uses ten warmups then 3×10 measured queries, no result cache. All top-five orders and '
        '0.550/0.360 quality match; vaidh.benchmark and .vaidh/performance.json include tail latency and limitations.'
    ]
    text = '# Handwriting reference notes\n\nThese are typed factual notes, not the required handwritten submission. '
    text += 'Verify the facts, write 2–4 lines per numbered answer in your own handwriting, then scan all ten into one PDF.\n\n'
    text += '\n\n'.join(f'{i}. {answer}' for i, answer in enumerate(answers, 1)) + '\n'
    (directory / 'handwriting-notes.md').write_text(text, encoding='utf-8')
    demo = '''# Demo recording plan (3 minutes 40 seconds)

Record the running application and explain these observed results in your own words. This file is a script, not a recorded demo.

| Time | Screen and action | Explanation |
| --- | --- | --- |
| 0:00–0:30 | Client A / Documents: click amount, select reply v2, open original reply citation | Amounts are party assertions; missing petition date stays missing. Old v1 remains inspectable after correction. |
| 0:30–1:05 | Legal research / Client A petition / Hybrid / Search; open a passage | The question is derived from the PDF. All 244 records and one million words are searchable. Each answer opens its exact source. |
| 1:05–1:35 | Evaluation question Q01 / Hybrid / Compare graph off and on / Search | Inspect the Section 74 link evidence. Explain the small source-backed graph and measured MRR 0.400→0.500. |
| 1:35–2:00 | Hybrid + reranker / Search / candidate-order comparison | 60 checked pairs, family-held-out selection. MRR improves but recall falls; show the measured limitation. |
| 2:00–2:30 | Claim support / Compare original and corrected evidence; open original | The identical 28 March claim is supported by v1 and unsupported by v2. Nine supplied checks score 9/9. |
| 2:30–3:05 | Meeting minutes: Actions, Decisions, Predicted semantic roles; open certificate citation | Fine-tuning improves macro-F1 0.052→0.811. The certificate action has no invented owner/deadline; the letter proposal is not a sending commitment. Roles still make errors. |
| 3:05–3:25 | Select Client B; show B Documents, then Meeting minutes | B shows its own note and has no access to A's transcript, minutes, claim results or caches. |
| 3:25–3:40 | Checks & performance / Simulate unreadable PDF | Show measured before/after latency/RAM and unchanged quality. The failure gives a clear message and diagnostic ID. |

Use Reset demo before recording. Record a genuine 3–4 minute screen video; do not present a script or generated screenshots as a recording.
'''
    (directory / 'demo-script.md').write_text(demo, encoding='utf-8')
    checklist = '''# Final submission checklist

- [ ] Review `output/pdf/technical-report.pdf` (two pages) and `output/submission/vaidh-code.zip`.
- [ ] Run the ZIP in a fresh extracted directory using the README commands; inspect `fresh-copy-check.json` for the recorded automated check.
- [ ] Record the 3–4 minute running-app demo using `demo-script.md`.
- [ ] Handwrite all ten numbered answers using verified facts in `handwriting-notes.md`; scan into one PDF.
- [ ] Upload the code ZIP, recorded video and handwritten PDF to your chosen file host.
- [ ] Open all three links in a private browser and confirm download/view access without approval.
- [ ] Complete the official form and retain its confirmation. The supplied brief lists 25 December 2026, 11:00 AM IST.

Uploading, public link permissions and final form submission have not been performed by this tooling.
'''
    (directory / 'submission-checklist.md').write_text(checklist, encoding='utf-8')


def _node_packages(root: Path):
    modules = root / '.vaidh/ocr/node_modules'
    queue = [modules / 'tesseract.js']
    seen = {}
    while queue:
        package = queue.pop().resolve()
        info = json.loads((package / 'package.json').read_text(encoding='utf-8'))
        name = info['name']
        if name in seen:
            if seen[name][1] != info['version']:
                raise ValueError(f'Cannot flatten conflicting OCR dependency versions: {name}')
            continue
        seen[name] = (package, info['version'])
        for dependency in info.get('dependencies', {}):
            candidates = [package / 'node_modules' / dependency]
            candidates.extend(parent / 'node_modules' / dependency for parent in package.parents)
            candidate = next((path for path in candidates if (path / 'package.json').is_file()), None)
            if candidate is None:
                raise FileNotFoundError(f'OCR dependency missing: {dependency}')
            queue.append(candidate)
    return {name: package for name, (package, _) in seen.items()}


def bundle(root: Path) -> Path:
    output = root / 'output/submission'
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'vaidh-code.zip'
    temporary = output / f'vaidh-code-{uuid4().hex}.zip.tmp'
    files = {}

    def add(path: Path, name: str):
        if path.is_file():
            files[name.replace('\\', '/')] = path

    for name in ('app.py', 'README.md', 'requirements.txt', 'requirements-submission.txt', '.gitignore',
                 'DATA_FORMAT.md', 'dataset_statistics.json', 'file_manifest.json'):
        add(root / name, name)
    for directory in ('vaidh', 'tests', 'annotations', 'submission', 'data'):
        for path in (root / directory).rglob('*'):
            if '__pycache__' not in path.parts and path.suffix not in ('.pyc', '.pyo'):
                add(path, str(path.relative_to(root)))
    for directory in ('reranker', 'retrieval-refinement', 'meetings', 'improvements', 'semantic-search', 'ocr/tessdata'):
        for path in (root / '.vaidh' / directory).rglob('*'):
            if path.name not in ('fresh-copy-check.json', 'training-review-candidates.json'):
                add(path, str(path.relative_to(root)))
    for pattern in ('*.npy', '*evaluation.json', 'performance*.json', 'performance*.log', 'verification.*'):
        for path in (root / '.vaidh').glob(pattern):
            add(path, str(path.relative_to(root)))
    snapshot = model_snapshot()
    for path in snapshot.rglob('*'):
        if path.name != 'revision.json':
            add(path, '.vaidh/base-model/' + path.relative_to(snapshot).as_posix())
    for name, package in _node_packages(root).items():
        for directory, directories, filenames in os.walk(package):
            directories[:] = [item for item in directories if item not in ('node_modules', '.git')]
            for filename in filenames:
                path = Path(directory) / filename
                add(path, '.vaidh/ocr/node_modules/' + name + '/' + path.relative_to(package).as_posix())
    add(root / 'output/pdf/technical-report.pdf', 'technical-report.pdf')
    checksums = {}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
            checksums[name] = sha256(path.read_bytes()).hexdigest()
        archive.writestr('.vaidh/base-model/revision.json', json.dumps({'model': MODEL_NAME, 'revision': MODEL_REVISION}))
        archive.writestr('PACKAGE_SHA256.json', json.dumps(checksums, indent=2))
        archive.writestr('NOTICE.md', 'The bundled assessment material is supplied synthetic/example data and attributed legal text. '
                         'Original law/source rights remain with their publishers. MiniLM: sentence-transformers/all-MiniLM-L6-v2, '
                         f'pinned revision {MODEL_REVISION}, Apache-2.0 per upstream model card '
                         '(https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). '
                         'OCR package licenses are retained in their package directories. '
                         'Python libraries are installed from requirements and are not redistributed as an environment.\n')
    temporary.replace(destination)
    print(f'Built {destination.name}: {destination.stat().st_size / 1024**2:.1f} MiB, {len(files)} source/artifact files.', flush=True)
    return destination


def main():
    root = Path(__file__).resolve().parents[1]
    prepare_documents(root)
    bundle(root)


if __name__ == '__main__':
    main()
