#!/usr/bin/env python3
"""Regenerate MANIFEST.json for the files in this repository (maintainer tool).

Origins in the reviewed supplement come from evidence/provenance/reviewed_paths.json
(current path -> path in the supplement) and the supplement's own manifest. Origins in the
arXiv edition's ancillary files come from evidence/provenance/arxiv_paths.json and
evidence/provenance/arxiv_ancillary_manifest.json.
"""
import hashlib
import json
from pathlib import Path

import verify_release

ROOT = verify_release.ROOT
PROV = ROOT / 'evidence/provenance'
SUPPLEMENT = dict(file='supplementary_code.zip', bytes=99406950, members=961,
                  sha256='62c784e5f8b77661cff8bdd9af65f8b13957d0dcc94a4b176f17c8bb11358852')


def main():
    reviewed = json.loads((PROV / 'reviewed_supplement_manifest.json').read_text())['files']
    renamed = json.loads((PROV / 'reviewed_paths.json').read_text())['paths']
    ancillary = json.loads((PROV / 'arxiv_ancillary_manifest.json').read_text())['files']
    from_arxiv = json.loads((PROV / 'arxiv_paths.json').read_text())['paths']
    files = {}
    for name in verify_release.distributed_files():
        path = ROOT / name
        entry = dict(bytes=path.stat().st_size, sha256=verify_release.sha256(path))
        origin = renamed.get(name, name)
        if origin in reviewed:
            entry['reviewed'] = dict(path=origin, sha256=reviewed[origin]['sha256'])
        elif origin == 'MANIFEST_REBUTTAL.json':  # the reviewed manifest does not list itself
            entry['reviewed'] = dict(path=origin, sha256=entry['sha256'])
        else:
            entry['reviewed'] = None
        if name in from_arxiv:
            origin = from_arxiv[name]
            entry['arxiv'] = dict(path=origin, sha256=ancillary[origin]['sha256'])
        files[name] = entry
    manifest = dict(format=2, description=(
        'Size and SHA-256 of every file in this repository except this manifest. '
        "'reviewed' gives the file's path and hash in the code supplement reviewed with "
        "the paper (null for files added since); 'arxiv', where present, gives its origin and hash "
        "among the arXiv edition's ancillary files. Check with: python scripts/verify_release.py"),
        reviewed_supplement=SUPPLEMENT, files=files)
    (ROOT / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(f'MANIFEST.json: {len(files)} files')


if __name__ == '__main__':
    main()
