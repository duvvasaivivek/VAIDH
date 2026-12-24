"""Score the nine supplied checks after making independent claim/evidence decisions."""

import json
from collections import Counter
from pathlib import Path

from vaidh.claims import Citation, check_claim
from vaidh.documents import Catalog
from vaidh.meetings import write_json
from vaidh.search_index import load_corpus


REPORT_PATH = Path('.vaidh/claim-evaluation.json')


def evaluate(root: Path) -> dict:
    catalog, corpus = Catalog(root), load_corpus(root)
    cases = []
    rows = [json.loads(line) for line in catalog.read_input('data/references/claim_checks.jsonl').splitlines()]
    for row in rows:
        # Only the statement, selected matter and citation are passed to the checker.
        result = check_claim(row['claim'], catalog, corpus, row['matter_id'], Citation.from_dict(row['cited_evidence']))
        expected = 'supported' if row['reference_status'] == 'supported_as_party_assertion' else 'unsupported'
        cases.append({'claim_id': row['claim_id'], 'matter_id': row['matter_id'], 'claim': row['claim'],
                      'decision': result.status, 'reason': result.reason, 'code': result.code,
                      'expected': expected, 'correct': result.status == expected,
                      'evidence_returned': result.source is not None})
    negatives = [row for row in cases if row['expected'] == 'unsupported']
    report = {'cases': cases, 'count': len(cases), 'counts': dict(Counter(row['decision'] for row in cases)),
              'accuracy': sum(row['correct'] for row in cases) / len(cases),
              'false_acceptance_rate': sum(row['decision'] == 'supported' for row in negatives) / len(negatives),
              'undecided_count': sum(row['decision'] == 'needs review' for row in cases),
              'limitation': 'Conservative English payment-assertion rules; these nine public examples do not establish general entailment accuracy.'}
    return report


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    report = evaluate(root)
    write_json(root / REPORT_PATH, report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
