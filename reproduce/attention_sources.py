"""Read-only verification and relocation of the original attention study sources."""
from pathlib import Path
import hashlib
import json
ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "evidence/attention"

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def source_path(name):
    mapping = json.loads((STUDY / "source_path_map.json").read_text())
    path = (ROOT / mapping[name]).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Source path escapes release")
    return path

def unpinned_report():
    """Pinned sources that do not resolve to a file with the recorded hash (for runs with --unpinned)."""
    sources = json.loads((STUDY / "source_manifest.json").read_text())["sha256"]
    report = {}
    for name, digest in sources.items():
        try:
            if sha(source_path(name)) != digest:
                report[name] = "changed"
        except (OSError, ValueError, KeyError):
            report[name] = "missing"
    return report

def verify_sources():
    sources = json.loads((STUDY / "source_manifest.json").read_text())["sha256"]
    for name, digest in sources.items():
        if sha(source_path(name)) != digest:
            raise ValueError(f"Pinned source changed: {name}")
    return sha(STUDY / "source_manifest.json")
