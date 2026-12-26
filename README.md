# Vaidh

## Requirement-preserving internal logic investigation

`python -m vaidh.logic_experiment --device cuda` evaluates 20 development configurations using the
already installed cross-encoder: title+passage versus passage-only scoring, 80-word window maxima,
equal-rank full/window mixing, overlap suppression at 0.2/0.5, and per-document limits of two/three.
All configurations reorder the same candidate passages; window scores are mapped back to unchanged
parent passages, never substituted as larger citations. Filters, hashes, offsets and the 50% reference
overlap criterion remain unchanged. Original Task 3 reports still compare both frozen rerankers on
the same at-most-20 Hybrid candidates; the optional 50-candidate app methods are separate experiments.

The development winner remained the incumbent (Recall@5 0.760, MRR@5 0.475). Passage-only scoring
reached 0.760/0.451; short-window maxima reached 0.640/0.458; a two-passage-per-document cap on the
incumbent reached 0.440/0.380. No candidate beat the incumbent, so no application default was changed.
The frozen selection reproduced public scores of 0.550/0.425. Detailed trials and exact candidate
keys/scores are under `.vaidh/logic-experiment/`. These exposed, repeatedly used small datasets cannot
establish generalization on fresh questions.

Current public candidate-pool recall is 0.850 while final Recall@5 is 0.550, so ordering still has
headroom. Q02 has no matched reference in its current candidate pool; a reranker alone cannot repair
that miss. More promising next experiments are query-normalized score calibration or pairwise ranking
trained only on permitted training families, plus separately validated passage/index construction.
Any new trained configurations must retain family-held-out validation and be frozen before public
evaluation. Changing match thresholds, inserting known positives or using public references to tune
query-specific behavior is not an acceptable way to raise these figures.

## Semantic Hybrid reranker

The latest optional/local model is `cross-encoder/ms-marco-MiniLM-L6-v2`, pinned to revision
`233902d25c440f23af6f7d6e94d2946bac0bee0a`. Unlike separate query/document embeddings, this pretrained
model jointly scores question–passage pairs. [Upstream model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2).
The original locally trained lexical/MiniLM ablations and their fixed candidate-pool reports are unchanged.

```powershell
.\.venv\Scripts\python.exe -m vaidh.strong_search --download --device cuda
```

Omit `--download` after setup; use `--device cpu` without CUDA. Download is a one-time public model fetch;
query and source text are scored locally. Weights and pinned metadata are saved in `.vaidh/semantic-search/`.
The experiment compares focused/union candidate pools, budgets 50/100/200, and rank-blend weights 0.5/1.0.
Selection uses the 25 development questions, prioritizing Recall@5 then MRR@5, with smaller pools on ties.
The chosen focused pool of 50 with pure cross-encoder ranking was frozen before public evaluation.

| Dataset | Previous active Recall@5 / MRR@5 | Semantic Hybrid Recall@5 / MRR@5 |
| --- | --- | --- |
| Development (25 questions) | 0.680 / 0.408 | 0.760 / 0.475 |
| Public (10 cases) | 0.550 / 0.403 | 0.550 / 0.425 |

The public gain is modest and recall is unchanged. Development/public sets are small and have been exposed
through repeated experiments; these figures are not an unbiased estimate on new questions. No reference
passage is injected into candidates, source filters and the 50%-overlap matching rule remain fixed, and
the pretrained cross-encoder is not represented as a locally trained legal model.

**Semantic Hybrid** is the app default only while its compatible development-selected profile and local
weights exist. It uses CPU inference in the app and may take longer than the existing methods, which remain
selectable. Diagnostics shows its frozen public report. `development.json` retains candidate scores and
all trials, `profile.json` records the frozen choice, and `evaluation.json` records public rankings and
timings (the CLI run's device is recorded; GPU timings should not be compared with the older CPU benchmark).
Fresh source checkouts need the one-time model setup. Existing submission ZIPs are older builds until rebuilt.

## Your own cases and transcripts

Use **Manage matters** in the sidebar to create a named case. Select it under Evidence scope, upload
PDFs, then use **Choose any PDF pair** to compare any two versions and their selected physical pages.
New empty matters show upload prompts. Custom matters can be renamed, archived, and restored; archiving
keeps their evidence and saved results. The supplied Client A/B examples remain fixed.

In **Meeting review** or **Meeting minutes**, expand **Import meeting transcript**. Upload a UTF-8 `.txt`
file (2 MB maximum) or paste text, optionally provide a title/date, and import. Select the saved meeting,
then click **Generate meeting minutes**. Speaker lines use `Alice: text` or `[M01] Alice: text`.
Unmarked text keeps speaker `Not stated`; no speakers or dates are invented. Basic sentence/line parsing
and bounded text spans preserve exact Unicode offsets. This is an English-model workflow, and imported
span boundaries and predicted roles require review. Long sentences are split into smaller source spans.
Imported transcripts, corrections and minutes remain private to their matter and survive restart.
Changing transcript content creates a new source identity; existing citations and reviews stay attached
to their original source. Uploaded transcripts do not automatically enter the training/evaluation datasets.

The expanded retrieval experiment is reproducible with:

```powershell
.\.venv\Scripts\python.exe -m vaidh.improvements --task search --expanded
```

Development selection compares fusion, focused and document-diverse candidates, budgets 20/50/100,
and reranker weights 0.5/1.0. Only configurations preserving development Recall@5 and improving MRR
are eligible for promotion; candidate coverage then ranks eligible choices. The selected focused pool
of 50 with weight 0.5 achieved development pool recall 0.96, Recall@5 0.68 and MRR@5 0.408.
Frozen public Recall@5 is 0.55 and MRR@5 0.403. **Improved Hybrid** becomes the default when this
compatible profile is available; original Hybrid and fixed-20 reranker benchmarks remain unchanged.
Detailed trials are in `.vaidh/improvements/search-next-evaluation.json`.

The SQLite v2 migration backs up the previous database before adding matter and transcript tables.
Live workspace data remains excluded from submission packages. Older ZIPs are historical builds; this
app update does not rebuild the large submission archive automatically.

## Persistent client workspace

The default **Client workspace** dashboard combines Documents & comparison, Research, Claim checks,
Meeting review and History. Completed research and claim checks save automatically; reviewed minutes
have an explicit save action. Source inspector retains the exact cited version. Uploaded PDFs, aliases,
current reply and review history survive restarts in `.vaidh/workspace/` (SQLite plus immutable scoped blobs).
Only a local single-user installation is supported; do not expose it as an authenticated multi-user server.

Use **Import corrected version** to attach a new immutable copy to an existing document, optionally making
it the current reply. Old citations continue to open their original bytes. **Reset view** clears navigation
and transient results without deleting saved work. Set `VAIDH_DEMO=1` before launching Streamlit to use
the separate `.vaidh/demo-workspace/`; its **Reset demo** action clears only demo records. Tests use
`VAIDH_WORKSPACE_DIR` to keep their temporary databases separate from real work.

Meeting review supports role corrections, optional notes, restore-original events, conflict detection,
Model minutes / Reviewed minutes, JSON audit export and Markdown minute export. Neither transcript text
nor original model predictions are edited. Reviews are bound to matter, meeting, source hash and model hash;
reviews from a different source/model remain stored but are not silently carried forward.

Offline experiments retain the original model and benchmark files:

```powershell
.\.venv\Scripts\python.exe -m vaidh.improvements --task search
.\.venv\Scripts\python.exe -m vaidh.improvements --task meeting
.\.venv\Scripts\python.exe -m vaidh.export_reviews
```

Results and isolated checkpoints live under `.vaidh/improvements/`. Search compares fused sparse, dense
and short-window candidates with budgets 20/50/100 and reranker weights 0.5/1.0. Selection is development-only;
public Q02/Q06 results never drive query-specific rules. A profile is offered as Improved Hybrid only when
development MRR improves without reducing Recall@5. The observed candidate recall rose to 0.96, but final
development Recall@5 fell to 0.64 from 0.68, so this profile was not promoted.

Meeting experiments compare neighboring spans against neighboring speaker turns with the fixed training
settings and token budget. A new checkpoint is activated only for strictly better development macro-F1;
public evaluation follows frozen selection. Diagnostics shows the profile, and the original evaluation CLI
continues evaluating the original checkpoint. Review exports include only matching train-split sources;
Client A/public-evaluation corrections are excluded and nothing is automatically added to model training.

The measured speaker-turn run selected epoch 8 with development macro-F1 **0.8054**, versus **0.7884**
for neighboring spans. Frozen public macro-F1 was **0.8362**, versus the original **0.8113**. Selection
activated the new checkpoint based solely on development results. Original training/evaluation artifacts
are retained under `.vaidh/meetings/`; active experiment profiles and per-class/public predictions are
under `.vaidh/improvements/`.

Workspace databases, uploads and raw correction exports are excluded from submission bundles. Experiments
and immutable model checkpoints are included. Existing ZIPs/reports describe their original build; rerun the
submission builder and fresh-copy checker when a new archive is needed.

Vaidh is a local applied AI project for legal document review and research. It is designed to help a user compare what parties say, find relevant material in a supplied legal corpus, and open the source behind each result.

**Project status** — Phases 1–6 engineering is implemented: PDF/OCR intake, research, reranking, meeting intelligence, claim checking, measured optimization and regression verification. Submission tooling builds the report and code ZIP. The genuine demo recording, handwritten-answer scan, uploads and final form submission remain manual steps.

## Development setup

From the repository root on Windows, use Python 3.10 to create and verify the virtual environment. Python 3.10.11 was used for the initial setup.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open the local URL printed by Streamlit. Start in **Client A**, click a payment value to reveal its source, then select the corrected reply and use **Open original reply citation** to inspect the earlier version. **Shared PDFs** contains the four assigned public pages and a button to import the supplied Hindi duplicate.

### English and Hindi OCR

Run setup once from an internet-enabled terminal. It fetches the English and Hindi model files into `.vaidh/ocr/tessdata` and uses native Tesseract when available. With Node.js and npm available, it can also install Tesseract.js under `.vaidh/ocr/` without a system-wide Tesseract install. [Tesseract language data](https://tesseract-ocr.github.io/tessdoc/Data-Files.html) · [Tesseract.js local installation](https://github.com/naptha/tesseract.js/blob/master/docs/local-installation.md)

```powershell
.\.venv\Scripts\python.exe -m vaidh.setup_ocr
.\.venv\Scripts\python.exe -m vaidh.evaluate_intake --ocr
```

For a manual download, save [eng.traineddata](https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/eng.traineddata) and [hin.traineddata](https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/4.1.0/hin.traineddata) to `.vaidh/ocr/tessdata/` and rerun setup. To use a native executable outside `PATH`, set `VAIDH_TESSERACT` to its full path. OCR runs locally on the page image. In the source viewer, choose **Automatic** for fallback on blank or damaged native text, or choose **OCR** to read the rendered page directly.

With both local models installed, Vaidh uses Hindi first and English second on Hindi pages so it can read Latin invoice references. The two-page Tesseract.js benchmark recorded 0 edits in 318 reference characters for English (0% CER) and 2 edits in 307 for Hindi (0.65% CER). Both scans preserved the invoice reference, payment amounts, and negation. Character counts use Unicode NFC and collapsed whitespace.

The bundled PDFs keep their manifest IDs and versions. New uploads and their aliases are held in the active Streamlit session. The payment extractor covers explicit English assertions and leaves missing dates blank.

## Local data

If you have the supplied assessment pack, place its `data/` directory at the repository root and retain the directory structure. The assessment materials and data stay local and are ignored by Git.

| Path | Purpose |
| --- | --- |
| `data/clean_corpus/` | Shared search corpus with 244 records and case-family split metadata. |
| `data/raw_pdfs/` | Statute PDFs and English and Hindi scans for extraction checks. |
| `data/matters/` | Synthetic client documents, including original and corrected versions. |
| `data/meetings/` | Source transcripts and labeled train, development, and public evaluation splits. |
| `data/evaluation/` and `data/references/` | Search, OCR, and evidence-checking fixtures. |

`data/required_inputs.json` defines the required PDFs and physical page numbers. The separately supplied `DATA_FORMAT.md` describes the record schemas and source offsets.

## Legal research

Build the local dense index and run the benchmark from the repository root.

```powershell
.\.venv\Scripts\python.exe -m vaidh.search_index
.\.venv\Scripts\python.exe -m vaidh.evaluate_search
```

Add `--download` to the first command to fetch the pinned `sentence-transformers/all-MiniLM-L6-v2` snapshot. This also restores a missing model when the embeddings already exist. Indexing uses the CPU by default. Add `--device cuda` for index construction if your PyTorch installation and GPU support it. The app serves search on the CPU and offers Sparse search when the dense model or index is unavailable. Generated embeddings and evaluation output are stored in the ignored `.vaidh/` directory.

Open **Legal research** in Streamlit, then enter a question or select one of the supplied evaluation questions. In Client A, **Client A petition** derives a question from the PDF and searches the same public corpus. **Compare graph off and on** is available with Hybrid. Select an answer citation or passage to inspect its exact corpus text and the original physical PDF page where a source mapping exists.

Sparse uses BM25, Dense uses normalized MiniLM embeddings, and Hybrid combines their ranks using reciprocal rank fusion. Court, date, and document-type filters apply before ranking and to graph results. A court or date constraint excludes a record with unknown metadata for that constraint. The ten-case evaluation matches a retrieved passage by document ID and text hash, with at least half the reference span covered. It saves top-five results and computes Recall@5 and MRR@5. Graph evaluation uses Q01, Q08, and Q09 with one ten-record graph. The extractive answers show exact source excerpts and can leave a question unanswered when the retrieved passages provide too little evidence.

The full index covers 244 records and 1,000,000 words across 8,795 passages. The ten-case run produced these results.

| Method | Recall@5 | MRR@5 |
| --- | ---: | ---: |
| Sparse | 0.500 | 0.433 |
| Dense | 0.300 | 0.300 |
| Hybrid | 0.550 | 0.360 |

With the graph enabled, mean MRR@5 on the three graph cases rose from 0.400 to 0.500 and Recall@5 stayed at 0.667. The supporting passage for Q01 moved from fifth to second. In Q08, all methods ranked the expected judgment first, but none of their top five passages covered half the reference span. The per-case rankings and source offsets are saved to `.vaidh/search-evaluation.json`.

## Passage reranker

`annotations/relevance.json` contains 20 original questions and 60 reviewed source spans. Each question has a relevant passage, a hard negative with a plausible word or topic match, and another irrelevant passage. The label reasons document the contrast. Five case families supply 45 training pairs. Two separate families supply 15 validation pairs. The dataset check binds annotations to the source text hashes and rejects public case families, duplicate questions, and any reviewed passage that shares 12 consecutive normalized words with a supplied public reference.

```powershell
.\.venv\Scripts\python.exe -m vaidh.train_reranker --prepare-only
.\.venv\Scripts\python.exe -m vaidh.train_reranker
.\.venv\Scripts\python.exe -m vaidh.evaluate_reranker
```

Preparation materializes the exact passages into `.vaidh/reranker/relevance-pairs.jsonl`. Training fits L2-regularized logistic regression on BM25, IDF-weighted query coverage, and matching-term density. The second configuration adds MiniLM cosine similarity. Both use the same regularization setting, selected by mean validation MRR@5 across the two configurations. The preferred configuration is selected on the held-out families before evaluating the ten public cases. Training logs and both frozen models are saved in `.vaidh/reranker/`. [Logistic regression method](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html)

Evaluation reranks the same pool of up to 20 Hybrid passages for each question, with graph expansion off. The report saves every candidate order and Recall@5 and MRR@5 for the baseline and both models. When the dense index and frozen models are available, **Hybrid + reranker** shows the preferred model’s answers and scores. **Compare candidate order** and **Reranker evaluation** show the ablation alongside Hybrid.

Both configurations reached 1.000 MRR@5 on five held-out questions. Validation selected `C = 0.1` and the lexical model on the tie. The ten public cases produced these results with the two configurations frozen.

| Method | Recall@5 | MRR@5 |
| --- | ---: | ---: |
| Hybrid | 0.550 | 0.360 |
| Hybrid + lexical reranker | 0.500 | 0.450 |
| Hybrid + lexical + MiniLM reranker | 0.500 | 0.450 |

Both rerankers moved Q03’s matching passage from fifth to first. The one matching passage found by Hybrid for Q10 dropped out of the top five, which lowered mean recall. Q02 and Q06 had no matching reference passage in their candidate pools. Adding MiniLM similarity did not change the aggregate scores in this run. The full orders and metrics are in `.vaidh/reranker/evaluation.json`.

### Retrieval refinement

The refinement experiment adds 80-word evidence windows to test whether a short relevant span can help retrieve its parent passage. Sources, citations, filters, and the definition of a passage match use the existing corpus offsets. The experiment chooses a candidate policy and the weight of the frozen lexical reranker on 25 held-out questions across 12 case families, including ten paraphrases. It saves the choice before running the ten public cases. The original Phase 4 models and report remain available for comparison.

```powershell
.\.venv\Scripts\python.exe -m vaidh.short_windows --device cuda
.\.venv\Scripts\python.exe -m vaidh.evaluate_refinement
```

Omit `--device cuda` to build the window index on the CPU. **Refined Hybrid** is available in Legal research when the selected refinement and its indexes are ready. The **Retrieval refinement** panel shows the selected policy and the measured comparison. The profile, development trials, and public rankings are saved under `.vaidh/retrieval-refinement/`.

Development selected proximity-weighted Hybrid candidates with equal weight on the retrieval order and the learned reranker order. The short-window policies were evaluated during selection. The selected profile achieved 0.680 Recall@5 and 0.408 MRR@5 on the 25 held-out questions, compared with 0.680 and 0.335 for Hybrid.

| Method | Public Recall@5 | Public MRR@5 |
| --- | ---: | ---: |
| Hybrid | 0.550 | 0.360 |
| Frozen Phase 4 lexical reranker | 0.500 | 0.450 |
| Refined Hybrid | 0.550 | 0.403 |

Refined Hybrid kept the Q10 match that the frozen lexical reranker lost. Q01 moved from fifth to second and Q03 from fifth to third relative to Hybrid. Mean public candidate-pool recall stayed at 0.750, with no matching reference span in the pools for Q02 and Q06. The full comparison is in `.vaidh/retrieval-refinement/window-public.json`.

## Meeting intelligence (Phase 5)

The meeting model reuses the pinned `sentence-transformers/all-MiniLM-L6-v2` pretrained transformer with an initialized 12-label classification head. Fine-tuning updates all 22,717,836 parameters, including the pretrained encoder; it does not train only a classifier on frozen embeddings. The initial model has the same pretrained encoder and randomly initialized head. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Transformers sequence classification](https://huggingface.co/docs/transformers/tasks/sequence_classification)

```powershell
# Restore the pinned base model if this is a fresh machine.
.\.venv\Scripts\python.exe -m vaidh.search_index --download
.\.venv\Scripts\python.exe -m vaidh.train_meetings --device cuda
.\.venv\Scripts\python.exe -m vaidh.evaluate_meetings --device cuda
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Use `--device cpu` (the default) when CUDA is unavailable. The app always runs meeting inference on the CPU. Install a compatible CUDA-enabled PyTorch build to use GPU training; the standard requirements are sufficient for CPU use. The recorded run used Python 3.10, PyTorch 2.11.0+cu128, Transformers 4.57.6 and an RTX 4050 Laptop GPU. No new model download was needed with the existing MiniLM cache. A fresh machine needs the pinned model download from the search setup above. The eight-epoch GPU training run took 164 seconds, excluding imports and model download; CPU runtime will differ.

Training uses only the 80 training meetings / 3,893 spans, with development scoring on 10 meetings / 316 spans. Each input pairs the target span and its speaker with up to two preceding and two following spans (320 characters per side, at most 256 model tokens). IDs, split names, gold labels, annotation origins and reference outputs are never model features. Source checks verify transcript hashes, exact Unicode offsets, the supplied label mapping and disjoint scenario families.

The fixed settings are seed 42, batch size 24, eight epochs, AdamW at `3e-5`, weight decay `0.01`, 10% warmup with linear decay, and cross-entropy loss weighted by inverse square-root training class frequency. The maximum development macro-F1 selects the checkpoint; the earlier epoch wins ties. Epoch 7 was frozen with development macro-F1 **0.7884** before public evaluation. The log records a nonzero update to pretrained word embeddings.

| Model | Public macro-F1 | Meetings | Spans |
| --- | ---: | ---: | ---: |
| Initial pretrained encoder + initialized head | 0.0518 | 10 | 337 |
| Fine-tuned contextual model | 0.8113 | 10 | 337 |

Both evaluations use identical supplied span boundaries, context rules, architecture and label IDs. Macro-F1 always includes all 12 roles, with undefined scores set to zero. `.vaidh/meetings/evaluation.json` contains per-class precision, recall, F1, support and confusion matrices. The app's **Meeting model evaluation** panel shows both models and per-class scores.

Open **Client A → Meeting minutes**, or expand **Client meeting minutes** below the document review. The app loads saved predictions when their transcript and model hashes match. **Re-run meeting model** loads the fine-tuned checkpoint locally and recomputes predictions. Each minute links to exact transcript text, speaker, turn, character offsets and source hash. **Predicted semantic roles** shows raw model predictions without reference labels. Changing evidence scope clears the meeting results and citation; Client B and Shared PDFs cannot open Client A's transcript or outputs.

Minutes group exact excerpts by predicted role. Limited downstream rules recognize explicit `Decision:` statements and work explicitly recorded as an action in the same turn; raw model predictions and evaluation scores remain unchanged. Actions retain `Not stated` for missing owners/deadlines. Meera's bank-record work carries 10 April, Arjun's research note carries 11 April, the signed-certificate request has neither an assigned person nor a deadline, and the later table update has no deadline. The demand-letter suggestion remains a proposal beside the later decision withholding authorization. Explicit later cancellation/revision cues with shared subject words link both passages and preserve the original deadline when revised. Historical dates are shown as dates mentioned, not automatically assigned as action deadlines.

Limitations: this is a small synthetic dataset with recurring templates. FACT, DOCUMENT_STATUS and DECISION were weaker classes (public F1 0.529, 0.579 and 0.533 respectively). Client A's less templated meeting includes errors: S009/S010's historical payment dates were predicted as DEADLINE; S033's explicitly unassigned action was predicted as RECOMMENDATION. Downstream source rules recover the explicit action recording without changing those predictions. Cross-turn owners/deadlines are deliberately not inferred, so an acceptance can appear separately from its original assignment. Revision/cancellation matching is conservative and may miss paraphrases or ambiguous references. Softmax confidence is not calibrated. Source excerpts remain necessary for review, and fictional legal references are research leads rather than verified law.

Generated files remain in the ignored `.vaidh/meetings/` directory:

| Path | Content |
| --- | --- |
| `initial/`, `model/` | Initial and selected fine-tuned safetensors checkpoints, configuration and tokenizer; about 91 MB per checkpoint. |
| `training.json` | Seed, versions, input hashes, class mapping, settings, epoch losses, dev scores, selection and encoder-update evidence. |
| `evaluation.json` | Before/after aggregate and per-class metrics over the same 337 spans. |
| `predictions/assessment/` | Per-span initial/fine-tuned predictions and references for non-client evaluation meetings. |
| `predictions/matter-a/` | Private Client A evaluation output and a separate predictions-only payload for the app. |
| `minutes/assessment/`, `minutes/matter-a/` | Source-linked extractive minute exports, separated by scope. |

For a fresh checkout, retain the supplied `data/` directory, install requirements, then run the commands above to reproduce these artifacts. Do not copy `.venv/` into a submission.

## Claim support and final verification (Phase 6)

Open **Claim support** to check a supplied example or type a short statement and select a permitted PDF passage. **Compare original and corrected evidence** derives one fixed statement from the original reply, checks it against both versions, and opens the exact cited page. Supported means the passage backs an attributed assertion, not that a payment is proven. The checker validates source identity, version and scope before extraction. Supplied PDF quote offsets may be uniquely realigned against actual native text using compatibility normalization; the quote is never trusted as evidence independently of the source. Public citations also require the corpus text hash.

```powershell
.\.venv\Scripts\python.exe -m vaidh.evaluate_claims
.\.venv\Scripts\python.exe -m vaidh.benchmark --repeats 3
.\.venv\Scripts\python.exe -m vaidh.verify
```

All nine supplied claim cases passed: three supported, six unsupported, no undecided cases, accuracy 1.000 and false acceptance 0.000. C03/C04 keep the 28 March statement fixed and change only the reply evidence; C07 is denied before PDF extraction and returns no evidence text. This conservative rule-based checker covers explicit English payment amounts/dates, document attribution, polarity and missing information; ambiguous/conditional assertions and extra details can produce `needs review`. It is not a general legal-entailment model. Expected labels are used only after decisions for scoring. Results are in `.vaidh/claim-evaluation.json`.

**Checks & performance** shows before/after CPU Hybrid measurements over the full corpus and a deliberately unreadable PDF demonstration. Each failure has a request ID, step and local diagnostic receipt, without private document text. Switching clients clears document/preview caches and claim, meeting and research state. Shared model resources contain weights/indexes; private results stay in the active session and matter. **Reset demo** clears the session, restores the original reply, and removes session uploads; generated model files remain available.

The optimization batches BM25 posting arithmetic with NumPy. The paired benchmark uses separate before/after processes, one full ten-query warmup per worker, then three repeats of the same ten Hybrid queries with supplied filters and graph off. There is no new query/result cache. Index/model load time is excluded from request latency and reported separately. RSS is sampled every 10 ms during requests, and all top-five source orders are checked for equality. The baseline arithmetic remains in `vaidh.benchmark.reference_scores` for reproduction. Inspect `.vaidh/performance.json` for measured mean/p95 time, RSS, quality and environmental limitations; **do not assume tail latency or memory improved** merely because the mean decreased.

The recorded complete suite passed 32 tests with zero skipped. It checks duplicate identity, old citations after correction, original/corrected claim evidence, source integrity, client isolation, missing meeting fields, revision/cancellation handling, live CPU inference, unavailable model, deliberately unreadable PDF, and demo reset. `.vaidh/verification.json` and `.vaidh/verification.log` retain the results. Full-corpus vector scoring and sorting still grow with corpus size; approximate nearest-neighbor retrieval and bounded candidate selection would matter at larger scale. A GPU can help model inference but cannot eliminate index overhead or source checks.

## Submission package and fresh-copy startup

Build the report and self-contained local ZIP after running verification and benchmarks:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-submission.txt
.\.venv\Scripts\python.exe -m vaidh.prepare_submission
.\.venv\Scripts\python.exe -m vaidh.fresh_check
```

The tooling writes `output/pdf/technical-report.pdf` (at most two pages), `output/submission/vaidh-code.zip`, and preparation notes under `submission/`. The ZIP includes the supplied fictional assessment data, 60 reviewed relevance pairs, both rerankers, initial/fine-tuned meeting models, pinned base MiniLM model, embeddings, OCR language files and local JavaScript dependencies, report, logs and predictions. It excludes `.git/`, virtual environments, personal Hugging Face caches, secrets and unrelated runtime packages. File hashes are recorded in `PACKAGE_SHA256.json`. The bundled source-law text keeps its original attribution; no real client evidence is included.

On another computer, extract the ZIP, install Python 3.10 and Node.js (for the bundled Tesseract.js OCR engine), then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
.\.venv\Scripts\python.exe -m vaidh.verify
```

Bundled models/indexes load locally and do not need an account or inference API. Python/Node installations and the initial Python dependency installation require normal software setup; after that, bundled-model inference and OCR run offline. CPU inference is supported; CUDA is optional for retraining. Initial model downloads for a source-only checkout are documented above. The offline fresh-ZIP check redirects the Hugging Face cache and runs the test suite and actual OCR from the extracted directory using the existing pinned Python environment. It does not claim a separate clean dependency-install test. The resulting `output/submission/fresh-copy-check.json` records exactly what was tested.

`submission/demo-script.md` gives the 3-minute-40-second walkthrough. `submission/handwriting-notes.md` contains verified facts for all ten numbered answers; these typed notes are **not** the required handwritten submission. Write the answers yourself, scan them into one PDF, record the running-app demo, then follow `submission/submission-checklist.md` to upload the three deliverables, check permissions in a private browser and submit the official form. This tooling does not upload files, change sharing permissions or submit the form.

Libraries and AI assistance: the implementation uses Streamlit, pypdfium2, Tesseract/Tesseract.js, NumPy, scikit-learn, Sentence Transformers, Hugging Face Transformers, PyTorch, psutil and ReportLab. OpenAI Codex assisted implementation, testing, training orchestration and documentation. Model/data limitations and measured negative results are reported above.

## Intake checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m vaidh.evaluate_intake
.\.venv\Scripts\python.exe -m vaidh.evaluate_intake --ocr
```

The native entity check matched 13 of 17 annotated spans across two supplied pages (100% precision, 76.5% recall, 86.7% F1). The four misses were organization mentions in headings or outside the rule's subject position. This sample covers amounts, dates, and organizations. With Tesseract installed, `--ocr` also reports per-scan character error rates using Unicode NFC and collapsed whitespace.

## Project scope

- Extract text and key details from PDFs. Detect identical uploads and keep citations tied to the document version and source location, including after a correction.
- Compare sparse, dense, and hybrid retrieval. Answer typed and petition-derived questions with sources, and measure whether following links between legal sources improves retrieval.
- Train a passage relevance scorer from checked question–passage pairs. Hold out whole case families for validation and compare both model configurations on the same public candidate pools.
- Compare payment assertions against their cited passages and preserve missing values. Fine-tune a contextual meeting-role classifier and use predicted roles to produce source-linked minutes.
- Apply matter scope to documents, transcripts, minutes, and cached results. Check version changes and failure handling, and measure retrieval quality, latency, and memory.
