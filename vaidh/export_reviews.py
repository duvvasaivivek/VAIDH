"""Export eligible training corrections for manual review; never auto-update weights."""
import json
from pathlib import Path
from vaidh.workspace import Workspace
from vaidh.meetings import write_json

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    rows = Workspace(root / '.vaidh/workspace').export_training_reviews(root)
    output = root / '.vaidh/improvements/training-review-candidates.json'
    write_json(output, {'requires_manual_review': True, 'corrections': rows,
                        'excluded': 'Development/public-evaluation meetings, changed sources and restored predictions'})
    print(json.dumps({'eligible_corrections': len(rows), 'output': str(output)}))
