# Handwriting reference notes

These are typed factual notes, not the required handwritten submission. Verify the facts, write 2–4 lines per numbered answer in your own handwriting, then scan all ten into one PDF.

1. Original reply, physical page 1: source and native extract both say “It states that INR 480,000 was paid on
28 March 2026.”. vaidh.pdf.extract_page(mode="Native") retains the amount/date and SourceSpan binds the source offsets; see tests/test_intake.py::test_payment_citations_target_the_selected_version.

2. The two supplied Hindi filenames have the same full SHA-256: 99f550c80981edcd063bc82d2a4fcb434e3257a435ed76bdda7ca1115752b74e. Catalog.import_upload registers an alias, not another source. DocumentKey(matter-a, matter-a-response, v1), page 1 still opens the original reply after v2 is selected; tests/test_intake.py records this check.

3. Q09 first IDs: {'Sparse': 'statute-contract-extract', 'Dense': 'statute-contract-extract', 'Hybrid': 'statute-contract-extract'}. All agree on the Section 74 statute passage. Corpus coverage is 244 records, 1,000,000 words and 8,795 passages; see vaidh.search.SearchIndex.rank and .vaidh/search-evaluation.json cases/Q09.

4. The examined Section 74 link points to sc-796c056cd27c4167; its exact supporting text is at offsets 23000–23364, with ranked passage 22782–23640. vaidh.legal_graph.LegalGraph uses source-backed mention links. Across Q01/Q08/Q09, graph-off/on Recall@5 is 0.667/0.667 and MRR@5 is 0.400/0.500; .vaidh/search-evaluation.json graph/cases stores the paths. This run promotes existing ranked passages.

5. Hard-negative JSONL row 2, question R01, document sc-04aa1bcb8d622040, offsets 7262–8327, label 0: Discusses qualifying employment status and the power to constitute tribunals, without deciding the arrears forum. vaidh.relevance.read_pairs rejects public families/questions and 12-word public-reference quotations.

6. The lexical versus lexical+MiniLM runs change only cosine similarity as an input feature; shared C=0.1. Both yield Recall@5 0.500 and MRR@5 0.450, versus Hybrid 0.550/0.360. In Q03, document sc-2438a5933b0f5db1 is first in both rerankers (the matching passage is at 85112); vaidh.evaluate_reranker and .vaidh/reranker/evaluation.json retain all candidate orders.

7. The fixed 28 March claim is supported against original evidence (C03), unsupported against corrected 30 March evidence (C04). vaidh.claims.check_claim validates source identity/content. The petition payment date is Field(value=None), not a borrowed invoice or reply date; .vaidh/claim-evaluation.json records both decisions.

8. Fine-tuning changes public macro-F1 from 0.0518 to 0.8113; see vaidh.train_meetings and .vaidh/meetings/evaluation.json. Client A S033 needs S034’s “recording this as an action” context. meeting_minutes.generate_minutes leaves the certificate owner/deadline unset and keeps later decision/revision citations. Raw role errors remain documented.

9. A current reply states 30 March; its old v1 citation still opens 28 March. After selecting B, its note states INR 160,000, 7 April 2026. Catalog.get checks matter ownership; app.clear_matter_context clears private sources, minutes, claims and page/preview caches. See tests/test_intake.py and tests/test_claims.py scope-switch checks.

10. NumPy BM25 arithmetic replaces per-posting Python loops in SparseIndex.scores. CPU Hybrid mean latency 69.65 → 58.62 ms; sampled peak RSS 804.6 → 802.7 MiB. Each version uses ten warmups then 3×10 measured queries, no result cache. All top-five orders and 0.550/0.360 quality match; vaidh.benchmark and .vaidh/performance.json include tail latency and limitations.
