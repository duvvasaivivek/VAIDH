# Vaidh

Vaidh is a local applied AI project for legal document review and research. It is designed to help a user compare what parties say, find relevant material in a supplied legal corpus, and open the source behind each result.

**Project status** — PDF intake, payment comparison, legal research, and the passage reranker workflow are implemented. Meeting model training is pending.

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
