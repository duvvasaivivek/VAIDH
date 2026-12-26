"""Verify an extracted submission copy with bundled models and a redirected offline cache."""

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from hashlib import sha256
from pathlib import Path

from vaidh.meetings import write_json


def fresh_check(root: Path) -> dict:
    package = root / 'output/submission/vaidh-code.zip'
    destination = Path(tempfile.mkdtemp(prefix='fresh-copy-', dir=root / 'output/submission'))
    with zipfile.ZipFile(package) as archive:
        for name in archive.namelist():
            if not (destination / name).resolve().is_relative_to(destination.resolve()):
                raise ValueError('The submission archive contains an unsafe path.')
        if archive.testzip() is not None:
            raise ValueError('The archive failed its CRC check.')
        archive.extractall(destination)
    checksums = json.loads((destination / 'PACKAGE_SHA256.json').read_text())
    if any(sha256((destination / name).read_bytes()).hexdigest() != digest for name, digest in checksums.items()):
        raise ValueError('An extracted payload hash differs from its manifest.')
    environment = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       VAIDH_DEMO='0',
                       VAIDH_WORKSPACE_DIR=str(destination / '.vaidh/workspace'),
                       HF_HOME=str(destination / '.vaidh/empty-huggingface-cache'), PYTHONUNBUFFERED='1')
    for key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'OPENAI_API_KEY', 'PYTHONPATH'):
        environment.pop(key, None)
    commands = [
        ('empty-workspace', [sys.executable, '-X', 'utf8', '-c',
            'from pathlib import Path; from vaidh.workspace import Workspace; '
            'p=Path(".vaidh/workspace"); assert not p.exists(); w=Workspace(p); '
            'assert not w.history("matter-a") and not w.documents("matter-a"); '
            'print("Live workspace excluded; empty workspace initialized.")']),
        ('bundled-model', [sys.executable, '-X', 'utf8', '-c',
                           'from pathlib import Path; import vaidh.search_index as m; '
                           'assert Path(m.__file__).resolve().is_relative_to(Path.cwd()); '
                           'assert m.model_snapshot().resolve() == (Path.cwd()/".vaidh/base-model").resolve(); '
                           'print("Fresh source imports and bundled pinned model verified.")']),
        ('regression', [sys.executable, '-X', 'utf8', '-m', 'vaidh.verify']),
        ('ocr', [sys.executable, '-X', 'utf8', '-m', 'vaidh.evaluate_intake', '--ocr']),
    ]
    results = []
    for name, command in commands:
        completed = subprocess.run(command, cwd=destination, env=environment, capture_output=True,
                                   text=True, encoding='utf-8')
        text = completed.stdout + completed.stderr
        (root / 'output/submission' / f'fresh-{name}.log').write_text(text, encoding='utf-8')
        results.append({'check': name, 'exit_code': completed.returncode})
        print(f'Fresh copy {name}: exit {completed.returncode}', flush=True)
        if completed.returncode:
            break
    report = {'archive_sha256': sha256(package.read_bytes()).hexdigest(), 'payload_files_verified': len(checksums),
              'extracted_directory': destination.name, 'offline_model_loading': True,
              'personal_huggingface_cache_redirected': True, 'checks': results,
              'passed': len(results) == len(commands) and all(row['exit_code'] == 0 for row in results),
              'dependency_installation': 'Existing pinned Python environment reused; separate clean installation not tested.'}
    write_json(root / 'output/submission/fresh-copy-check.json', report)
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise RuntimeError('Fresh-copy verification failed; inspect output/submission/fresh-*.log.')
    return report


if __name__ == '__main__':
    fresh_check(Path(__file__).resolve().parents[1])
