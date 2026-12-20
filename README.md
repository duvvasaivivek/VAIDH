# Vaidh

Vaidh is a local applied AI project for legal document review and research. It is designed to help a user compare what parties say, find relevant material in a supplied legal corpus, and open the source behind each result.

**Project status** — PDF intake, payment comparison, and legal research are implemented. Passage reranker and meeting model training are pending.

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

Install Tesseract separately for OCR. Make `tesseract` available on `PATH` or set `VAIDH_TESSERACT` to the full executable path before launching Streamlit. `tesseract --list-langs` should list `eng` and `hin`. In the source viewer, **Automatic** uses native text when it is readable and attempts OCR on blank or visibly damaged text. **Native** and **OCR** let you check the two methods manually.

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

On a fresh machine, add `--download` to the first command to fetch the pinned `sentence-transformers/all-MiniLM-L6-v2` snapshot. Indexing uses the CPU by default. Add `--device cuda` for index construction if your PyTorch installation and GPU support it. The app serves search on the CPU and can run Sparse search before the dense index is ready. Generated embeddings and evaluation output are stored in the ignored `.vaidh/` directory.

Open **Legal research** in Streamlit, then enter a question or select one of the supplied evaluation questions. In Client A, **Client A petition** derives a question from the PDF and searches the same public corpus. **Compare graph off and on** is available with Hybrid. Select an answer citation or passage to inspect its exact corpus text and the original physical PDF page where a source mapping exists.

Sparse uses BM25, Dense uses normalized MiniLM embeddings, and Hybrid combines their ranks using reciprocal rank fusion. Court, date, and document-type filters apply before ranking and to graph results. A court or date constraint excludes a record with unknown metadata for that constraint. The ten-case evaluation matches a retrieved passage by document ID and text hash, with at least half the reference span covered. It saves top-five results and computes Recall@5 and MRR@5. Graph evaluation uses Q01, Q08, and Q09 with one ten-record graph. The extractive answers show exact source excerpts and can leave a question unanswered when the retrieved passages provide too little evidence.

The full index covers 244 records and 1,000,000 words across 8,795 passages. The ten-case run produced these results.

| Method | Recall@5 | MRR@5 |
| --- | ---: | ---: |
| Sparse | 0.500 | 0.433 |
| Dense | 0.300 | 0.300 |
| Hybrid | 0.550 | 0.360 |

With the graph enabled, mean MRR@5 on the three graph cases rose from 0.400 to 0.500 and Recall@5 stayed at 0.667. The supporting passage for Q01 moved from fifth to second. In Q08, all methods ranked the expected judgment first, but none of their top five passages covered half the reference span. The per-case rankings and source offsets are saved to `.vaidh/search-evaluation.json`.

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
