# Author: Claude Code, 2026-10-27; revised 2026-12-03; reviewed-by: unreviewed; see ATTRIBUTION.md
"""ATTRIBUTION.md contract (directive §5.1, §15.1): every .py / .sh file of this folder carries a header matching its row;
authors from the allowed set; the tool's name appears in the text files only as the two words that name it.

Revised 2026-12-03 for the hand-in layout: the files are listed by walking this folder, not with `git ls-files`, and the
two text searches are done in Python, not with `git grep`, so the test does not need a git checkout whose root is this
folder. It now covers every file present (not only tracked ones) and no longer leaves docs/ out of the tool-name check."""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
# A fallback header carries its date inside the author string and no date after it (directive §5.8), so the author
# group takes the whole fallback form first; every other header is "<author>, <date><rest>" as before (fixed 2026-11-09).
HEADER = re.compile(r"^# Author: (?P<author>Claude Code \(fallback, \d{4}-\d{2}-\d{2}\)(?: for T[1-4], not committed by [^;]+)?|.+?)(?:, (?P<date>\d{4}-\d{2}-\d{2}))?(?P<rest>;.*|)$")
ALLOWED = re.compile(r"^(Charlie Tucker|Claude Code|Claude Code \(fallback, \d{4}-\d{2}-\d{2}\)( for T[1-4], not committed by [^;]+)?|inherited)$")
ROW = re.compile(r"^\| `?(?P<path>[^`|]+?)`? \| (?P<author>[^|]+?) \| (?P<date>[^|]+?) \| (?P<reviewed>[^|]*?) \| (?P<explained>[^|]*?) \|$")


SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".hypothesis", "external", ".venv", ".venv-lobbench"}
REBUILT = {"raw", "lobster", "segments", "bench"}        # under data/: rebuilt from the raw files, never part of the repository


def _files():
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if not p.is_file() or SKIP_DIRS & set(rel.parts[:-1]) or (rel.parts[0] == "data" and len(rel.parts) > 1 and rel.parts[1] in REBUILT):
            continue
        yield rel


def _tracked(ext):
    return [p.as_posix() for p in _files() if p.suffix == ext]


def _grep(pattern, exclude=()):
    """Lines of the text files of this folder that match, as path:line:text (binary files are skipped, as git grep does)."""
    rx, hits = re.compile(pattern), []
    for rel in _files():
        if rel.as_posix() in exclude:
            continue
        raw = (ROOT / rel).read_bytes()
        if b"\0" in raw[:8000]:
            continue
        for n, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
            if rx.search(line):
                hits.append(f"{rel.as_posix()}:{n}:{line[:200]}")
    return hits


def _rows():
    rows = {}
    for line in (ROOT / "ATTRIBUTION.md").read_text(encoding="utf-8").splitlines():
        m = ROW.match(line.strip())
        if m and m["path"] not in ("path",):
            rows[m["path"]] = m.groupdict()
    return rows


def _header(path):
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines()[:3]:
        m = HEADER.match(line)
        if m:
            return m
    return None


def test_every_tracked_source_has_a_header_matching_its_row():
    rows = _rows()
    missing, mismatched = [], []
    for p in _tracked(".py") + _tracked(".sh"):
        h = _header(p)
        if h is None:
            missing.append(p)
            continue
        assert ALLOWED.match(h["author"].split(" for T")[0]) or ALLOWED.match(h["author"]), (p, h["author"])
        row = rows.get(p)
        if row is None:
            missing.append(p + " (no ATTRIBUTION row)")
            continue
        row_author = row["author"].strip()
        if not h["author"].startswith(row_author.split(" (fallback")[0]) or (("fallback" in row_author) != ("fallback" in h["author"])):
            mismatched.append((p, h["author"], row_author))
    assert missing == [], missing
    assert mismatched == [], mismatched


def test_tool_named_only_as_the_two_words():
    pattern = "Cla" "ude(?! Code)"
    hits = _grep(pattern, exclude=("tests/test_attribution.py",))
    assert hits == [], hits


def test_no_graduation_date_anywhere_tracked():
    """The rule itself may be stated; a graduation word on the same line as a year or a month name may not."""
    pat = r"[Gg]raduat\w*.*((19|20)\d\d|January|February|March|April|May|June|July|August|September|October|November|December)|((19|20)\d\d|January|February|March|April|May|June|July|August|September|October|November|December).*[Gg]raduat"
    hits = _grep(pat, exclude=("tests/test_attribution.py",))
    assert hits == [], hits
