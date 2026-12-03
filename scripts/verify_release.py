#!/usr/bin/env python3
"""Check every file in this repository against MANIFEST.json, without models or network.

Each manifest entry records a file's size and SHA-256, and, where the file comes
from the supplement reviewed with the paper, its path and hash there. Files that
are unchanged since review are also checked against that supplement's own manifest
(evidence/provenance/reviewed_supplement_manifest.json). Files taken from the arXiv
edition's ancillary files record their origin there, checked against
evidence/provenance/arxiv_ancillary_manifest.json.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {'.git', '.venv', '__pycache__', '.pytest_cache', '.cache', '_build',
             'outputs', 'data', 'external', 'dist', 'build', 'downloads', 'full_archive'}
SKIP_FILES = {'MANIFEST.json', '.DS_Store'}


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def distributed_files():
    for path in sorted(ROOT.rglob('*')):
        rel = path.relative_to(ROOT)
        if rel.parts[0] == 'checkpoints' and len(rel.parts) > 2:  # downloaded weight groups
            continue
        if path.is_file() and not SKIP_DIRS.intersection(rel.parts[:-1]) and rel.name not in SKIP_FILES \
                and not any(part.endswith('.egg-info') for part in rel.parts):
            yield rel.as_posix()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--strict', action='store_true', help='also fail on files missing from the manifest')
    args = ap.parse_args(argv)
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
    entries = manifest['files']
    reviewed = json.loads((ROOT / 'evidence/provenance/reviewed_supplement_manifest.json').read_text())['files']
    ancillary = json.loads((ROOT / 'evidence/provenance/arxiv_ancillary_manifest.json').read_text())['files']
    failures, counts = [], dict(unchanged=0, edited=0, added=0, arxiv=0)
    for name, entry in entries.items():
        part = PurePosixPath(name)
        if part.is_absolute() or '..' in part.parts or '\\' in name:
            raise ValueError(f'Unsafe manifest path: {name}')
        path = ROOT.joinpath(*part.parts)
        if path.is_symlink() or not path.is_file():
            failures.append(f'{name}: missing')
            continue
        if path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
            failures.append(f'{name}: changed')
            continue
        arxiv = entry.get('arxiv')
        if arxiv is not None:
            listed = ancillary.get(arxiv['path'])
            if listed is None or listed['sha256'] != arxiv['sha256']:
                failures.append(f'{name}: recorded origin does not match the arXiv ancillary manifest')
            counts['arxiv'] += 1
        origin = entry.get('reviewed')
        if origin is None:
            counts['added'] += 1
            continue
        listed = reviewed.get(origin['path'])
        if listed is not None and listed['sha256'] != origin['sha256']:
            failures.append(f'{name}: recorded origin does not match the reviewed manifest')
        counts['unchanged' if origin['sha256'] == entry['sha256'] else 'edited'] += 1
    extra = sorted(set(distributed_files()) - set(entries))
    if extra and args.strict:
        failures += [f'{name}: not in MANIFEST.json' for name in extra]
    if failures:
        raise SystemExit('Verification failed:\n' + '\n'.join(failures))
    for name in extra:
        print(f'note: {name} is not part of the release')
    print(f"PASS: {len(entries)} files verified ({counts['unchanged']} unchanged since review, "
          f"{counts['edited']} edited, {counts['added']} added; {counts['arxiv']} from the arXiv "
          f"edition's ancillary files).")


if __name__ == '__main__':
    main()
