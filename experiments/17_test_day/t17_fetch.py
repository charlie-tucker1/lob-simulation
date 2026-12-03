# Author: Claude Code, 2026-12-01
"""One raw Nasdaq day file from Nasdaq's server to local disk and into this experiment's own bucket folder.

    python t17_fetch.py --date 2020-01-30 --dest /work/raw --bucket-raw /mnt/b/test17/raw --checksums raw_checksums.json

A copy of `job.py fetch` of experiments/08_scale_up (download with continuation, size, SHA-256,
MD5) for ONE day, without that script's guard against the test day and without its shared raw/
folder: the file goes to the folder given by --bucket-raw and nowhere else. The file must have
the size and the SHA-256 that raw_checksums.json records for the day (measured on the laptop's
copy on 2026-11-19); a file that differs is not copied to the bucket and the job fails.
If the bucket folder already holds the file with the recorded size, it is copied from there
(and its SHA-256 checked) instead of being downloaded again.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

NASDAQ = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)


def http(url, method="GET", headers=None):
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "lobzip-job/1", **(headers or {})})
    return urllib.request.urlopen(req, timeout=120)


def download(url, dest):
    """job.py's download: continue a partial file; returns the size the server announced."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with http(url, "HEAD") as r:
        total = int(r.headers.get("Content-Length", "0"))
    for attempt in range(1, 9):
        have = part.stat().st_size if part.exists() else 0
        if total and have > total:
            part.unlink()
            have = 0
        if total and have == total:
            break
        try:
            with http(url, headers={"Range": f"bytes={have}-"} if have else None) as r:
                if have and r.status != 206:
                    have = 0
                last = time.time()
                with open(part, "ab" if have else "wb") as f:
                    while chunk := r.read(8 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 15:
                            say(f"  {dest.name}: {have / 1e9:.2f} of {total / 1e9:.2f} GB")
                            last = time.time()
            if not total or have == total:
                break
        except (urllib.error.URLError, OSError) as exc:
            say(f"  attempt {attempt} failed ({exc}); continuing from {part.stat().st_size if part.exists() else 0:,} bytes")
            time.sleep(5 * attempt)
    else:
        raise SystemExit(f"{url}: could not be downloaded completely")
    if total and part.stat().st_size != total:
        raise SystemExit(f"{url}: got {part.stat().st_size:,} bytes, the server announced {total:,}")
    os.replace(part, dest)
    return total


def file_hashes(path):
    sha, md5, n = hashlib.sha256(), hashlib.md5(), 0
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            sha.update(chunk)
            md5.update(chunk)
            n += len(chunk)
    return n, sha.hexdigest(), md5.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--bucket-raw", required=True)
    ap.add_argument("--checksums", required=True)
    a = ap.parse_args()
    y, m, d = a.date.split("-")
    name = f"{m}{d}{y}.NASDAQ_ITCH50.gz"
    known = {v["date"]: v for v in json.loads(Path(a.checksums).read_text())["files"].values()}.get(a.date)
    local, bucket = Path(a.dest) / name, Path(a.bucket_raw) / name
    local.parent.mkdir(parents=True, exist_ok=True)
    url = NASDAQ + name
    source = "Nasdaq"
    if bucket.exists() and known and bucket.stat().st_size == known["bytes"]:
        say(f"{name} is in {bucket.parent}; copying it from there")
        shutil.copyfile(bucket, local)
        source = "bucket"
    else:
        say(f"downloading {url}")
        download(url, local)
    size, sha, md5 = file_hashes(local)
    entry = {"name": name, "date": a.date, "bytes": size, "sha256": sha, "md5": md5, "url": url, "checks": [],
             "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    if known:
        if (known["bytes"], known["sha256"], known["md5"]) != (size, sha, md5):
            raise SystemExit(f"{name}: {size:,} bytes, sha256 {sha}, md5 {md5}; raw_checksums.json has {known['bytes']:,} bytes, "
                             f"sha256 {known['sha256']}, md5 {known['md5']}. Not copied to the bucket.")
        entry["checks"].append("size, sha256 and md5 equal the laptop's copy as recorded in raw_checksums.json")
    else:
        entry["checks"].append("the day is not in raw_checksums.json: size and checksums recorded on first download")
    if source == "Nasdaq":
        bucket.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, bucket)                    # data only; the size is checked, and a later call re-checks the hash
        if bucket.stat().st_size != size:
            raise SystemExit(f"the copy in {bucket.parent} has {bucket.stat().st_size:,} bytes, not {size:,}")
        (bucket.parent / "raw_index.json").write_text(json.dumps({a.date: entry}, indent=1))
    say(f"{a.date}: {name}  {size:,} bytes  sha256 {sha}  md5 {md5}  ({source})")
    for c in entry["checks"]:
        say(f"    {c}")
    print(str(local))


if __name__ == "__main__":
    main()
