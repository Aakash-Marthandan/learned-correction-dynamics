#!/usr/bin/env python3
"""Download, verify and extract the release assets.

    python scripts/download_artifacts.py --list
    python scripts/download_artifacts.py weights                   # all additional weights -> checkpoints/<group>/
    python scripts/download_artifacts.py weights-trm.zip           # one asset by name
    python scripts/download_artifacts.py full-archive              # the full September archive -> full_archive/

Every asset is checked against its SHA-256 in scripts/release_assets.json before extraction, and
every extracted file against its own recorded SHA-256. --from DIR uses local copies of the assets
instead of downloading them. --dest DIR extracts somewhere other than the repository root.
"""
import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
RECORD = json.loads((ROOT / 'scripts/release_assets.json').read_text())
ALIASES = {'weights': [n for n, a in RECORD['assets'].items() if a['kind'] == 'weights'],
           'full-archive': ['full-archive.zip']}


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def fetch(name, asset, cache, source):
    dst = cache / name
    if dst.exists() and sha256(dst) == asset['sha256']:
        return dst
    if source is not None:
        shutil.copyfile(Path(source) / name, dst)
    else:
        url = f"{RECORD['base_url']}/{name}"
        print(f'downloading {url} ({asset["bytes"] / 1e6:.0f} MB)', flush=True)
        with urllib.request.urlopen(url) as response, open(dst, 'wb') as out:
            shutil.copyfileobj(response, out, length=1 << 20)
    if dst.stat().st_size != asset['bytes'] or sha256(dst) != asset['sha256']:
        dst.unlink()
        raise SystemExit(f'{name}: size or SHA-256 differs from scripts/release_assets.json')
    return dst


def extract(path, asset, dest):
    target = (dest / asset['extract_to']).resolve()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if sorted(names) != sorted(asset['files']):
            raise SystemExit(f'{path.name}: members differ from the record')
        for name in names:
            part = PurePosixPath(name)
            if part.is_absolute() or '..' in part.parts:
                raise SystemExit(f'{path.name}: unsafe member {name}')
            out = target.joinpath(*part.parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, open(out, 'wb') as f:
                shutil.copyfileobj(src, f, length=1 << 20)
            if sha256(out) != asset['files'][name]:
                raise SystemExit(f'{name}: SHA-256 differs after extraction')
    return target, len(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('assets', nargs='*', help='asset names, or: weights, full-archive')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--from', dest='source', help='directory holding local copies of the assets')
    ap.add_argument('--dest', type=Path, default=ROOT, help='where to extract (default: the repository root)')
    ap.add_argument('--cache', type=Path, default=ROOT / 'downloads')
    a = ap.parse_args()
    if a.list or not a.assets:
        for name, asset in RECORD['assets'].items():
            print(f"{name:40s} {asset['bytes'] / 1e6:8.1f} MB  -> {asset['extract_to']}/  {asset['description']}")
        print(f"\nrelease {RECORD['version']}: {RECORD['base_url']}")
        return
    names = [n for x in a.assets for n in ALIASES.get(x, [x])]
    unknown = [n for n in names if n not in RECORD['assets']]
    if unknown:
        ap.error('unknown asset: ' + ', '.join(unknown))
    a.cache.mkdir(parents=True, exist_ok=True)
    for name in names:
        asset = RECORD['assets'][name]
        path = fetch(name, asset, a.cache, a.source)
        target, n = extract(path, asset, a.dest)
        print(f'{name}: verified and extracted {n} files to {target}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
