"""Hygiene checks: no local machine paths, private IP addresses, or non-standard punctuation."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "dist", "build", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__"}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yml", ".yaml", ".json", ".txt", ".cfg", ".in", ""}

LOCAL_PATH_PAT = re.compile(r"(?:/home/|/Users/|/media/)[A-Za-z0-9_.-]+")
PRIVATE_IP_PAT = re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")
EM_DASH = chr(0x2014)


def _text_files():
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or any(part in SKIP_DIRS or part.endswith(".egg-info") for part in p.relative_to(ROOT).parts):
            continue
        if p.suffix in TEXT_SUFFIXES:
            yield p


def test_there_are_files_to_scan():
    assert len(list(_text_files())) >= 20


def test_no_local_paths():
    hits = [
        (str(p.relative_to(ROOT)), m.group(0))
        for p in _text_files()
        if p.name != "test_sanitization.py"
        for m in LOCAL_PATH_PAT.finditer(p.read_text(errors="ignore"))
    ]
    assert not hits, hits


def test_no_private_ip_addresses():
    hits = [
        (str(p.relative_to(ROOT)), m.group(0))
        for p in _text_files()
        for m in PRIVATE_IP_PAT.finditer(p.read_text(errors="ignore"))
    ]
    assert not hits, hits


def test_no_em_dash():
    hits = [str(p.relative_to(ROOT)) for p in _text_files() if EM_DASH in p.read_text(errors="ignore")]
    assert not hits, hits


def test_no_double_hyphen_in_prose():
    """Spaced double hyphens are banned; command line flags such as --output are fine."""
    pat = re.compile(r"(?<=\w)\s--\s(?=\w)")
    hits = [str(p.relative_to(ROOT)) for p in _text_files() if p.suffix in {".md", ".py"} and pat.search(p.read_text(errors="ignore"))]
    assert not hits, hits


def test_text_is_ascii_or_common_punctuation():
    allowed = set("µ±×≤≥→éüöäè")
    bad = {}
    for p in _text_files():
        chars = {c for c in p.read_text(errors="ignore") if ord(c) > 127 and c not in allowed}
        if chars:
            bad[str(p.relative_to(ROOT))] = sorted(chars)
    assert not bad, bad


def test_seed_default_is_a_plain_integer():
    from purbt_audit.params import DEFAULT_SEED
    assert DEFAULT_SEED == 123456


def test_toy_provenance_is_clean():
    import anndata as ad

    from purbt_audit import get_toy_path, list_toy_datasets
    for name in list_toy_datasets():
        a = ad.read_h5ad(get_toy_path(name), backed="r")
        blob = json.dumps({k: str(v) for k, v in a.uns["purbt_toy_provenance"].items()}) + " ".join(map(str, a.obs_names[:50]))
        a.file.close()
        assert not LOCAL_PATH_PAT.search(blob), name
        assert not PRIVATE_IP_PAT.search(blob), name
    manifest = (ROOT / "src" / "purbt_audit" / "data" / "toy_manifest.json").read_text()
    assert not LOCAL_PATH_PAT.search(manifest)
    assert not PRIVATE_IP_PAT.search(manifest)
