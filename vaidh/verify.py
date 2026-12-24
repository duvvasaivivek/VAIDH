"""Run the complete regression suite and retain a reviewable local verification record."""

import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from vaidh.evaluate_claims import evaluate
from vaidh.meetings import write_json


def verify(root: Path) -> dict:
    output = root / '.vaidh'
    output.mkdir(exist_ok=True)
    completed = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                               cwd=root, capture_output=True, text=True, encoding='utf-8')
    log = completed.stdout + completed.stderr
    (output / 'verification.log').write_text(log, encoding='utf-8')
    match = re.search(r'Ran (\d+) tests? in ([\d.]+)s', log)
    claims = evaluate(root)
    write_json(output / 'claim-evaluation.json', claims)
    report = {'timestamp': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
              'tests_passed': completed.returncode == 0, 'test_count': int(match[1]) if match else None,
              'test_seconds': float(match[2]) if match else None, 'skipped_tests': len(re.findall(r'\.\.\. skipped ', log)),
              'claims_accuracy': claims['accuracy'], 'wrong_matter_evidence_returned':
              next(row['evidence_returned'] for row in claims['cases'] if row['claim_id'] == 'C07'),
              'scenario_coverage': ['identical Hindi upload', 'corrected reply with original citation',
                                    'A/B document and research isolation', 'meeting and claim state isolation',
                                    'unreadable PDF and unavailable meeting model', 'demo reset'],
              'limitations': 'Regression tests are controlled checks, not a proof of general model correctness.'}
    write_json(output / 'verification.json', report)
    print(json.dumps(report, indent=2))
    if completed.returncode or report['skipped_tests']:
        raise RuntimeError('Verification failed or skipped checks; inspect .vaidh/verification.log.')
    return report


if __name__ == '__main__':
    verify(Path(__file__).resolve().parents[1])
