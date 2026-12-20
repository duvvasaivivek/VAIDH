"""Score a checked entity sample and, optionally, the two controlled OCR scans."""

import argparse
import json
import unicodedata
from pathlib import Path

from vaidh.documents import Catalog, DocumentKey
from vaidh.evidence import entities
from vaidh.pdf import OcrError, extract_page


# Reviewed character offsets in the PDFium native page representation.
# They cover amounts, dates, and organization mentions, including page headers.
ENTITY_SAMPLE = {
    'matter-a-petition': {
        'Name / organization': [(0, 16), (121, 137), (158, 176)],
        'Amount': [(238, 249), (377, 387), (397, 408), (469, 479)],
        'Date': [(277, 293), (317, 330), (545, 558)],
    },
    'matter-a-response': {
        'Name / organization': [(0, 18), (126, 144), (157, 173)],
        'Amount': [(240, 251), (323, 334)],
        'Date': [(347, 360), (469, 482)],
    },
}


def evaluate_entities(catalog: Catalog) -> dict:
    correct = predicted_count = reference_count = 0
    for document_id, annotated in ENTITY_SAMPLE.items():
        document = catalog.get(DocumentKey('matter-a', document_id, 'v1'), 'matter-a')
        page = extract_page(document, 1, 'Native')
        expected = {(label, start, end) for label, spans in annotated.items() for start, end in spans}
        predicted = {(item.label, item.source.start, item.source.end) for item in entities(page)}
        correct += len(expected & predicted)
        predicted_count += len(predicted)
        reference_count += len(expected)
    return {
        'pages': len(ENTITY_SAMPLE),
        'reference_spans': reference_count,
        'predicted_spans': predicted_count,
        'correct_spans': correct,
        'precision': correct / predicted_count if predicted_count else 0,
        'recall': correct / reference_count,
        'f1': 2 * correct / (predicted_count + reference_count),
    }


def _normalized(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFC', text).split())


def edit_distance(reference: str, predicted: str) -> int:
    previous = list(range(len(predicted) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, observed in enumerate(predicted, 1):
            current.append(min(previous[column] + 1, current[column - 1] + 1,
                               previous[column - 1] + (expected != observed)))
        previous = current
    return previous[-1]


def evaluate_ocr(catalog: Catalog) -> list[dict]:
    results = []
    for line in catalog.read_input('data/references/ocr_ground_truth.jsonl').decode('utf-8').splitlines():
        row = json.loads(line)
        document = catalog.get(DocumentKey(None, row['document_id'], 'v1'), None)
        result = {'document_id': row['document_id'], 'page': row['page']}
        try:
            prediction = extract_page(document, row['page'], 'OCR').text
        except OcrError as error:
            result['error'] = str(error)
        else:
            reference = _normalized(row['reference_text'])
            errors = edit_distance(reference, _normalized(prediction))
            result.update(reference_characters=len(reference), edits=errors, cer=errors / len(reference))
        results.append(result)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ocr', action='store_true', help='Also measure OCR character error rate.')
    args = parser.parse_args()
    catalog = Catalog(Path(__file__).resolve().parents[1])
    results = {'entities': evaluate_entities(catalog)}
    if args.ocr:
        results['ocr_normalization'] = 'Unicode NFC with whitespace collapsed and trimmed'
        results['ocr'] = evaluate_ocr(catalog)
    print(json.dumps(results, indent=2))
    return int(any('error' in row for row in results.get('ocr', [])))


if __name__ == '__main__':
    raise SystemExit(main())
