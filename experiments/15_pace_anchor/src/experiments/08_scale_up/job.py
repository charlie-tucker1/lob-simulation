"""One entry point for the scale-up jobs. Runs the same on the laptop and on a remote machine.

THIS IS THE COPY OF experiments/15_pace_anchor (2026-12-01). Added, all off by default (without them a run is
what experiments/08_scale_up/job.py makes): train/pool/score know `--anchor` (the pace anchor: one more pool
file, pace.npy, and the model's one clock feature) and train knows `--pace-noise K [--pace-lo L --pace-hi H]
[--pace-int]` (pace noise on the inputs of training batches). See experiments/15_pace_anchor/README.md.

    job.py fetch  --bucket B --days D [D ...]            raw day files from Nasdaq into B/raw, checked
    job.py prep   --bucket B --universe N                raw -> counts -> universe -> packed streams in B/prep
    job.py pool   --bucket B --universe N                (also done by the next three) packs -> token pools on local disk
    job.py bench  --bucket B --universe N                training speed and memory of S, M, L, XL -> B/bench/*.json
    job.py train  --bucket B --universe N --name RUN --size S --message-steps M --batch 32 --lr 1e-3
    job.py score  --bucket B --universe N --run RUN      frozen codelengths on the validation day -> B/scores/*.json

Every subcommand does one thing and can be run again: what is already there and intact is
skipped, a training run continues from its last saved state (exit code 3 means "stopped at the
time limit, run the same command again"; 0 means finished).

Two places:
  the BUCKET folder (--bucket)  everything that must outlive a job: raw files, packed streams,
                                run states, results. On Hugging Face Jobs this is the mounted
                                storage bucket; on the laptop any folder.
  the WORK folder (--work)      fast local disk: copies of raw files and packs, the token pools.
                                Thrown away with the machine. It sets LOBZIP_DATA_DIR and
                                LOBZIP_RAW_DIR unless they are set already.
Nothing is memory-mapped from the bucket: files are copied to the work folder first.

Day roles: the universe and all training use TRAIN days, the
validation day is 2019-12-30, and the test day 2020-01-30 is refused by every subcommand
unless --i-am-the-final-test is given.

Token schema and positions (pool, bench, train):
  --schema v1               the 19 slots of lobzip/nn/tokens.py (the default: everything as before)
  --schema v2 --variant pcl the 23 slots of lobzip/nn/tokens2.py with the switches the variant names
                            (experiment 09; pcl = pmove + pcache + lcache, the default variant of v2)
  --pos index|count         the model's positions: the learned table of the place in the window
                            (default), or rotary positions driven by the message count
The packs do not depend on any of this: `prep` is the same for both schemas. A pool holds the
tokens of one schema and says which in its meta.json; a v2 pool has its own name, so both can
lie side by side. A run's config.json and its checkpoint record schema, variant and positions,
and `score` reads them from there (it builds the validation pool the checkpoint needs).

Window length (train, bench; added 2026-12-01):
  --n-ctx N                 messages in a window (default 128: everything as before). Another
                            length needs --pos count: rotary positions have no table of n_ctx
                            places. --batch stays "windows per step", so a step holds
                            batch x N messages (16,384 = 128 x 128 = 32 x 512 = 8 x 2048), and
                            steps = message-steps // (batch x N).
A pool does not depend on the window length. A symbol-day with fewer than N messages holds no
window and is never drawn; `train` prints how many those are, and `pool --n-ctx N` prints it
without training. The run's config.json and its checkpoint record N (the key `n_ctx`, which
they always had), and `score` reads it from the checkpoint.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))                 # the lobzip package lies next to experiments/
T_START = time.time()

NASDAQ = "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/"
EXIT_AGAIN = 3
SIZES = {  # S and M are the presets of the first small models; L and XL were sized on the laptop before the remote runs
    "S": dict(d_model=128, n_layer=4, n_head=4, d_head=128, d_feat=4),
    "M": dict(d_model=256, n_layer=6, n_head=8, d_head=256, d_feat=8),
    "L": dict(d_model=512, n_layer=8, n_head=8, d_head=512, d_feat=8),
    "XL": dict(d_model=768, n_layer=12, n_head=12, d_head=768, d_feat=8),
    # added 2026-12-01 for the whole-market run; never trained before it (parameters with schema v2, count positions:
    # L 31.2 M, XL 94.8 M, XXL 215.8 M, H 412.9 M)
    "XXL": dict(d_model=1024, n_layer=16, n_head=16, d_head=1024, d_feat=8),
    "H": dict(d_model=1280, n_layer=20, n_head=20, d_head=1280, d_feat=8),
}
N_CTX = 128
CHECK_SPANS = ((65536, 81920), (327680, 344064), (589824, 606208))     # INTC validation spans, as in exp. 03 and 06


def say(*a):
    print(f"[{time.time() - T_START:7.0f}s]", *a, flush=True)


def write_json(path, obj):
    """Write a small file so that a reader sees the old one or the new one, also on a disk
    without atomic rename (the file is small enough to be written in one go)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    finish(tmp, path)


def finish(part, dst):
    """Give a completely written file its final name. A mounted bucket may not be able to
    rename; then the file is copied under the final name instead."""
    try:
        os.replace(part, dst)
    except OSError:
        shutil.copyfile(part, dst)
        Path(part).unlink()


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def file_hashes(path):
    """(bytes, sha256, md5) of a file, one pass."""
    sha, md5, n = hashlib.sha256(), hashlib.md5(), 0
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            sha.update(chunk)
            md5.update(chunk)
            n += len(chunk)
    return n, sha.hexdigest(), md5.hexdigest()


def copy_checked(src, dst, sha256=None):
    """Copy a file and return its SHA-256; raise if it is not `sha256` (when given). The copy
    appears under its final name only when complete."""
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    sha = hashlib.sha256()
    with open(src, "rb") as f, open(part, "wb") as g:
        while chunk := f.read(8 << 20):
            sha.update(chunk)
            g.write(chunk)
    if sha256 is not None and sha.hexdigest() != sha256:
        part.unlink()
        raise RuntimeError(f"{src}: SHA-256 {sha.hexdigest()} is not the recorded {sha256}")
    finish(part, dst)
    return sha.hexdigest()


def need_disk(folder, gb, what):
    """Stop before a long step if the disk of `folder` cannot hold what it is about to write."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free / 1e9
    say(f"disk: {what} needs about {gb:.0f} GB, {folder} has {free:.0f} GB free")
    if free < gb:
        raise SystemExit(f"not enough local disk for {what}: about {gb:.0f} GB needed, {free:.0f} GB free in {folder}. "
                         "Use a machine with more disk, fewer --workers, or a smaller --universe.")


def refuse_test_day(dates, args):
    from lobzip import data
    if data.TEST_DATE in dates and not args.i_am_the_final_test:
        raise SystemExit(f"{data.TEST_DATE} is the TEST day. It is read once, for the final number, "
                         "and only with --i-am-the-final-test.")
    if data.TEST_DATE in dates:
        say(f"WARNING: reading the TEST day {data.TEST_DATE} (--i-am-the-final-test was given)")


def writable_raw_dir():
    """Where raw files may be WRITTEN: only a folder named by --work or $LOBZIP_RAW_DIR, never
    the default one (on the laptop that is the read-only folder of another project)."""
    if "LOBZIP_RAW_DIR" not in os.environ:
        raise SystemExit("this step writes raw day files to local disk: give --work DIR (or set LOBZIP_RAW_DIR)")
    return Path(os.environ["LOBZIP_RAW_DIR"])


def raw_name(date):
    y, m, d = date.split("-")
    return f"{m}{d}{y}.NASDAQ_ITCH50.gz"


def mpid_vocab():
    import numpy as np
    return np.array(read_json(HERE / "assets" / "mpid_vocab.json")["codes"], np.int64)


def install_mpid_vocab():
    """lobzip.nn.tokens looks for the vocabulary at ROOT/data/nn_tokens/mpid_vocab.npy, a file
    that exists only on the laptop. Put the shipped copy there when it is missing."""
    import numpy as np
    path = ROOT / "data" / "nn_tokens" / "mpid_vocab.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, mpid_vocab())
    elif not np.array_equal(np.load(path), mpid_vocab()):
        raise SystemExit(f"{path} differs from assets/mpid_vocab.json")


# ============================================================================= fetch

def http(url, method="GET", headers=None):
    import urllib.request
    req = urllib.request.Request(url, method=method, headers={"User-Agent": "lobzip-job/1", **(headers or {})})
    return urllib.request.urlopen(req, timeout=120)


def download(url, dest):
    """Download `url` to `dest`, continuing a partial file. Returns the size the server announced."""
    import urllib.error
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
                if have and r.status != 206:              # the server ignored the range: start over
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
        raise SystemExit(f"{url}: could not be downloaded completely; run fetch again to continue")
    if total and part.stat().st_size != total:
        raise SystemExit(f"{url}: got {part.stat().st_size:,} bytes, the server announced {total:,}")
    os.replace(part, dest)
    return total


def cmd_fetch(a):
    """Raw day files from Nasdaq -> work/raw -> bucket/raw, with sizes and checksums."""
    import re
    refuse_test_day(a.days, a)
    names = dict(x.split("=", 1) for x in a.file)                       # DATE=NAME for odd file names
    known = {v["date"]: {**v, "name": k} for k, v in read_json(HERE / "raw_checksums.json")["files"].items()}
    bucket_raw = Path(a.bucket) / "raw"
    index = read_json(bucket_raw / "raw_index.json", {})
    for date in a.days:
        name = names.get(date, raw_name(date))
        entry = index.get(date)
        if entry and (bucket_raw / name).exists() and (bucket_raw / name).stat().st_size == entry["bytes"] and not a.recheck:
            say(f"{date}: {name} is in the bucket ({entry['bytes']:,} bytes, sha256 {entry['sha256']}); skipped")
            continue
        url = a.base_url + name
        local = writable_raw_dir() / name
        if not local.exists():
            say(f"{date}: downloading {url}")
            download(url, local)
        size, sha, md5 = file_hashes(local)
        entry = {"name": name, "bytes": size, "sha256": sha, "md5": md5, "url": url, "checks": []}
        try:                                                            # Nasdaq publishes NAME.md5sum next to a day file
            with http(url + ".md5sum") as r:
                published = re.search(r"[0-9a-fA-F]{32}", r.read().decode("latin-1"))
            if published is None:
                entry["checks"].append("md5sum file from the server holds no checksum")
            elif published.group(0).lower() == md5:
                entry["checks"].append("md5 equals the checksum published by the server")
            else:
                raise SystemExit(f"{name}: md5 {md5} is NOT the published {published.group(0).lower()}; "
                                 f"delete {local} and fetch again")
        except OSError as exc:
            entry["checks"].append(f"no published md5sum could be read ({type(exc).__name__})")
        if date in known:                                               # the five days the laptop has
            k = known[date]
            if (k["bytes"], k["sha256"]) != (size, sha):
                raise SystemExit(f"{name}: {size:,} bytes, sha256 {sha}; the laptop's copy has {k['bytes']:,} bytes, "
                                 f"sha256 {k['sha256']} (raw_checksums.json). Not copied to the bucket.")
            entry["checks"].append("size and sha256 equal the laptop's copy (raw_checksums.json)")
        else:
            entry["checks"].append("no local copy to compare with: checksum recorded on first download")
        if bucket_raw.resolve() != local.parent.resolve():
            copy_checked(local, bucket_raw / name, sha)
            if a.drop_local:
                local.unlink()
        index[date] = entry
        write_json(bucket_raw / "raw_index.json", index)
        say(f"{date}: {name}  {size:,} bytes  sha256 {sha}  md5 {md5}")
        for c in entry["checks"]:
            say(f"    {c}")
    say("fetch done:", ", ".join(f"{d} {index[d]['bytes'] / 1e9:.2f} GB" for d in a.days))


# ============================================================================= prep

def stage_raw(a, dates):
    """Bucket raw files -> the local raw directory (checked against the index's SHA-256)."""
    from lobzip import data
    bucket_raw = Path(a.bucket) / "raw"
    index = read_json(bucket_raw / "raw_index.json")
    if index is None:
        if all(data.raw_path(d).exists() for d in dates):              # the laptop: raw files are simply there
            return
        raise SystemExit(f"{bucket_raw}/raw_index.json is missing: run `job.py fetch` first")
    raw_dir = writable_raw_dir()
    if raw_dir.resolve() != data.RAW_DIR.resolve():
        raise SystemExit("LOBZIP_RAW_DIR changed after lobzip was imported")
    raw_dir.mkdir(parents=True, exist_ok=True)
    if raw_dir.resolve() != bucket_raw.resolve():
        shutil.copyfile(bucket_raw / "raw_index.json", raw_dir / "raw_index.json")
    for d in dates:
        if d not in index:
            raise SystemExit(f"{d} is not in the bucket's raw index: run `job.py fetch --days {d}` first")
        e = index[d]
        local = raw_dir / e["name"]
        if local.resolve() == (bucket_raw / e["name"]).resolve():
            continue
        if not (local.exists() and local.stat().st_size == e["bytes"]):
            t0 = time.time()
            copy_checked(bucket_raw / e["name"], local, e["sha256"])
            say(f"staged {e['name']} ({e['bytes'] / 1e9:.2f} GB) in {time.time() - t0:.0f} s")


def _count(job):
    from lobzip.scale import universe
    date, out = job
    return universe.count_day(date, out=out, log=lambda *x: None)["seconds"]


def _convert(job):
    from lobzip.scale import wide
    date, symbols, pack_dir = job
    index = wide.convert_day(date, symbols, pack_dir=pack_dir, log=lambda *x: None)
    return date, index["seconds"]


def packs_dir(a, local=False):
    from lobzip import data
    return (data.DATA_DIR / "wide" / "packs" if local else Path(a.bucket) / "prep") / f"u{a.universe}"


def pack_request(index):
    return sorted(list(index["symbols"]) + index["absent"] + list(index["failed"]))


def cmd_prep(a):
    """Counts of the train days -> the universe -> one pack per day in the bucket."""
    from concurrent.futures import ProcessPoolExecutor
    from lobzip import data
    from lobzip.scale import universe, wide
    days = list(a.train_days) + list(a.extra_train_days) + list(a.val_days)
    refuse_test_day(days, a)
    if set(a.train_days + a.extra_train_days) & {data.VAL_DATE, data.TEST_DATE}:
        raise SystemExit("the validation and the test day cannot be train days")
    if len(set(days)) != len(days):
        raise SystemExit("a day is listed twice")
    prep = Path(a.bucket) / "prep"
    timing = read_json(prep / f"u{a.universe}" / "prep.json", {"count_seconds": {}, "pack_seconds": {}})
    t0 = time.time()
    stage_raw(a, days)
    timing["stage_raw_seconds"] = round(time.time() - t0, 1)
    # 1. counts (train days only)
    todo = [d for d in a.train_days if not (prep / f"counts_{d}.json").exists()]
    if todo:
        say(f"counting {len(todo)} day(s) with {min(a.workers, len(todo))} process(es)")
        with ProcessPoolExecutor(min(a.workers, len(todo))) as ex:
            for d, sec in zip(todo, ex.map(_count, [(d, str(prep / f"counts_{d}.json")) for d in todo])):
                timing["count_seconds"][d] = sec
                say(f"counted {d} in {sec:.0f} s")
    counts = {d: read_json(prep / f"counts_{d}.json") for d in a.train_days}
    # 2. the universe
    u = universe.fix_universe(a.universe, train_dates=tuple(a.train_days), counts=counts)
    u_file = prep / f"u{a.universe}" / "universe.json"
    old = read_json(u_file)
    if old is not None and (old["symbols"] != u["symbols"] or old["train_dates"] != u["train_dates"]):
        raise SystemExit(f"{u_file} holds another universe (made from other train days?). Delete the folder "
                         f"{u_file.parent} to start over, or go back to the train days it was made from.")
    write_json(u_file, u)
    say(f"universe {a.universe}: {sum(u['messages'].values()):,} train messages on {len(a.train_days)} days, "
        f"smallest {u['smallest']}, {len(u['excluded'])} symbols excluded by rule")
    # 3. packs: the universe on train days (also the extra ones, which had no say in it), the panel on the others
    train_like = set(a.train_days) | set(a.extra_train_days)
    jobs = []
    for d in days:
        symbols = u["symbols"] if d in train_like else list(data.PANEL)
        index = read_json(packs_dir(a) / f"streams_{d}.json")
        if index is not None and pack_request(index) == sorted(symbols) and \
                (packs_dir(a) / f"streams_{d}.pack").exists() and \
                (packs_dir(a) / f"streams_{d}.pack").stat().st_size == index["pack_bytes"]:
            say(f"pack {d}: in the bucket ({index['n_symbols']:,} symbols, {index['pack_bytes'] / 1e9:.2f} GB); skipped")
            continue
        jobs.append((d, symbols, str(packs_dir(a, local=True))))
    if jobs:
        share = max(u["share_of_day"].values())
        need_disk(packs_dir(a, local=True), min(a.workers, len(jobs)) * 20 * share + len(jobs) * 3.5 * share + 1,
                  "the sorted chunks and the packs")
        say(f"packing {len(jobs)} day(s) with {min(a.workers, len(jobs))} process(es)")
        with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
            for d, sec in ex.map(_convert, jobs):
                timing["pack_seconds"][d] = sec
                pack_file, index_file = wide.pack_paths(d, packs_dir(a, local=True))
                index = read_json(index_file)
                if packs_dir(a).resolve() != packs_dir(a, local=True).resolve():
                    copy_checked(pack_file, packs_dir(a) / pack_file.name, index["pack_sha256"])
                    shutil.copyfile(index_file, packs_dir(a) / index_file.name)     # the index last
                say(f"pack {d}: {index['n_symbols']:,} symbols, {index['n_messages']:,} messages, "
                    f"{index['pack_bytes'] / 1e9:.2f} GB, parse {sec['parse']:.0f} s, total {sec['total']:.0f} s, "
                    f"absent {len(index['absent'])}, failed {len(index['failed'])}")
    summary = {}
    for d in days:
        index = read_json(packs_dir(a) / f"streams_{d}.json")
        summary[d] = {"role": "train" if d in a.train_days else "train (extra day)" if d in a.extra_train_days
                      else "validation" if d != data.TEST_DATE else "test",
                      "symbols": index["n_symbols"], "messages": index["n_messages"], "pack_bytes": index["pack_bytes"],
                      "absent": index["absent"], "failed": index["failed"], "feed_stats": index["feed_stats"]}
    timing["days"] = {**timing.get("days", {}), **summary}      # days packed by earlier calls stay listed
    summary = timing["days"]
    timing.update({"universe": a.universe, "train_days": list(a.train_days), "val_days": list(a.val_days),
                   "workers": a.workers, "wall_seconds_this_call": round(time.time() - T_START, 1),
                   "pack_bytes_total": sum(v["pack_bytes"] for v in summary.values()),
                   "messages_total": sum(v["messages"] for v in summary.values())})
    write_json(prep / f"u{a.universe}" / "prep.json", timing)
    say(f"prep done: {timing['messages_total']:,} messages in {timing['pack_bytes_total'] / 1e9:.2f} GB of packs")


# ============================================================================= pools (local disk)

def stage_packs(a, dates):
    """Bucket packs -> local disk, each checked against the SHA-256 in its index."""
    from lobzip.scale import wide
    src, dst = packs_dir(a), packs_dir(a, local=True)
    if src.resolve() == dst.resolve():
        return dst
    for d in dates:
        index = read_json(src / f"streams_{d}.json")
        if index is None:
            raise SystemExit(f"no pack for {d} in {src}: run `job.py prep` first")
        pack_file, index_file = wide.pack_paths(d, dst)
        if not (pack_file.exists() and pack_file.stat().st_size == index["pack_bytes"] and index_file.exists()
                and read_json(index_file)["pack_sha256"] == index["pack_sha256"]):
            t0 = time.time()
            copy_checked(src / pack_file.name, pack_file, index["pack_sha256"])
            shutil.copyfile(src / index_file.name, index_file)
            say(f"staged pack {d} ({index['pack_bytes'] / 1e9:.2f} GB) in {time.time() - t0:.0f} s")
    return dst


def universe_of(a):
    u = read_json(packs_dir(a) / "universe.json")
    if u is None:
        raise SystemExit(f"no universe in {packs_dir(a)}: run `job.py prep` first")
    return u


def pool_name(kind, a, dates, symbols):
    """The folder of a pool. A v1 pool has the name it always had; another schema is added
    to the name (train_u2000_3d_<tag>_v2pcl), so pools of two schemas do not replace each other."""
    tag = hashlib.sha256(json.dumps([list(dates), list(symbols)]).encode()).hexdigest()[:8]
    schema = "" if a.schema == "v1" else f"_{a.schema}{a.variant}"
    return f"{kind}_u{a.universe}_{len(dates)}d_{tag}{schema}" + {False: "", True: "_pace", "forward": "_pacef"}[anchor_of(a)]


def anchor_of(a):
    """Does this command want the pace anchor (experiments/15_pace_anchor)? False unless --anchor was given;
    then True (the trailing anchor) or "forward" (--anchor-kind forward: the goal, lobzip.nn.pace.goal_codes)."""
    on = getattr(a, "anchor", False)
    if on == "forward" or (on and getattr(a, "anchor_kind", "trailing") == "forward"):
        return "forward"
    return bool(on)


def train_days_of(a):
    """The days a run trains on: --train-days, else every train day that prep packed."""
    if getattr(a, "train_days", None):
        return list(a.train_days)
    prep = read_json(packs_dir(a) / "prep.json")
    return sorted(d for d, v in prep["days"].items() if v["role"].startswith("train"))


def train_pool(a):
    """The training pool: the universe on the train days, in the order (day, symbol). A symbol
    that has no stream on a day (possible on an extra train day) is simply not there."""
    from lobzip import data
    from lobzip.scale import widepool
    u = universe_of(a)
    days = train_days_of(a)
    if set(days) & {data.VAL_DATE, data.TEST_DATE}:
        raise SystemExit("the validation and the test day cannot be train days")
    local = stage_packs(a, days)
    have = {d: read_json(local / f"streams_{d}.json")["symbols"] for d in days}
    pairs = [(s, d) for d in days for s in u["symbols"] if s in have[d]]
    missing = len(days) * len(u["symbols"]) - len(pairs)
    if missing:
        say(f"{missing} symbol-day(s) of the universe have no stream and are not in the pool")
    name = pool_name("train", a, days, u["symbols"])
    from lobzip.scale import pool as P
    if not (P.POOLS / name / "meta.json").exists():
        rows = sum(have[d][s][2] + 1 for s, d in pairs)
        need_disk(P.POOLS, rows * widepool.bytes_per_message(schema=a.schema) / 1e9 * 1.02 + 1,
                  f"the token pool of {rows:,} rows")
    meta = widepool.build_pool(name, pairs, local, mpid_vocab(), workers=a.workers, symbols=u["symbols"], log=say,
                               schema=a.schema, variant=a.variant, **({"pace": anchor_of(a)} if anchor_of(a) else {}))
    return name, meta


def val_pool(a, date):
    """The scoring pool of one day: the 24 panel symbols, with the per-message extras."""
    from lobzip import data
    from lobzip.scale import widepool
    refuse_test_day([date], a)
    local = stage_packs(a, [date])
    pairs = [(s, date) for s in data.PANEL]
    name = pool_name("val", a, [date], data.PANEL)
    meta = widepool.build_pool(name, pairs, local, mpid_vocab(), workers=a.workers, extras=True,
                               symbols=list(data.PANEL), log=say, schema=a.schema, variant=a.variant,
                               **({"pace": anchor_of(a)} if anchor_of(a) else {}))
    return name, meta


def cmd_pool(a):
    from lobzip import data
    name, meta = train_pool(a)
    say(f"train pool {name} (schema {a.schema}{' ' + a.variant if a.variant else ''}): {meta['n_messages']:,} messages, "
        f"{meta['bytes'] / 1e9:.1f} GB, failed {meta['failed']}")
    if a.n_ctx is not None:                                # the pool is the same for every window length
        from lobzip.scale.pool import PoolData
        say(short_days_line(PoolData(name), a.n_ctx))
    name, meta = val_pool(a, data.VAL_DATE)
    say(f"validation pool {name}: {meta['n_messages']:,} messages, failed {meta['failed']}")


# ============================================================================= model helpers

def machine():
    """What this job runs on (for the JSON files)."""
    import platform
    import subprocess
    import numpy as np
    import torch
    out = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
           "cpus": os.cpu_count(), "cuda": torch.cuda.is_available()}
    try:
        with open("/proc/meminfo") as f:
            out["ram_gb"] = round(int(f.readline().split()[1]) / 2**20, 1)
    except OSError:
        pass
    if out["cuda"]:
        p = torch.cuda.get_device_properties(0)
        out.update(gpu=p.name, vram_gb=round(p.total_memory / 2**30, 1), cuda_runtime=torch.version.cuda)
        try:
            out["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            out["driver"] = "nvidia-smi not available"
    return out


def code_fingerprint():
    """One hash over the source text of every lobzip module this process has loaded. Other
    experiments edit the shared package; this says which text a result was made with."""
    h, n = hashlib.sha256(), 0
    for name, mod in sorted(sys.modules.items()):
        f = getattr(mod, "__file__", None) or ""
        if name.split(".")[0] == "lobzip" and f.endswith(".py"):
            h.update(name.encode() + b"\0" + Path(f).read_bytes() + b"\0")
            n += 1
    return {"sha256": h.hexdigest(), "modules": n}


def weights_fingerprint(model):
    """SHA-256 over the names and values of a model's weights (two runs that start from the
    same hash started from the same network)."""
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode() + b"\0" + v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


TOKENS_DEFAULT = {"schema": "v1", "variant": "", "pos": "index"}      # what a run or a pool is when it does not say


def tokens_of(source):
    """{"schema", "variant", "pos"} of the command line (an argparse namespace) or of a stored
    config (a dict; one written before these existed is v1 with index positions)."""
    get = source.get if isinstance(source, dict) else lambda k, d: getattr(source, k, d)
    return {k: get(k, d) for k, d in TOKENS_DEFAULT.items()}


def new_model(size, seed, schema="v1", variant="", pos="index", n_ctx=N_CTX, n_clock=0, censor=0):
    """An untrained model. With the defaults this is the Config it always was (the three
    fields are Config's own defaults), so the same seed gives the same weights as before.
    n_ctx: the window length. With rotary positions (pos="count") no weight depends on it, so
    one seed gives the same untrained weights for every window length."""
    import torch
    from lobzip.nn.model import Config, LobModel
    torch.manual_seed(seed)
    # n_clock = 1 (experiments/15_pace_anchor): the pace anchor as the one clock feature; 0 is the model as it was
    model = LobModel(Config(n_ctx=n_ctx, use_l2=True, use_l3=True, n_symbols=0, schema=schema, variant=variant,
                            pos=pos, n_clock=n_clock, censor=censor, **SIZES[size]))
    return model.cuda() if torch.cuda.is_available() or not os.environ.get("PACE_CPU_SMOKE") else model


def check_n_ctx(n_ctx, pos):
    """Stop unless a model can have a window of n_ctx messages with these positions."""
    if n_ctx < 2 or n_ctx % 2:
        raise SystemExit(f"--n-ctx {n_ctx}: a window holds an even number of messages (scoring moves it by half)")
    if n_ctx != N_CTX and pos != "count":
        raise SystemExit(f"--n-ctx {n_ctx} needs --pos count: learned positions (--pos index) are a table of n_ctx "
                         f"places and were only ever trained at {N_CTX}; rotary positions have no such table")


def short_days_line(td, n_ctx):
    """One line for the log: what windows of n_ctx messages can never draw from a pool."""
    s = td.too_short(n_ctx)
    return (f"windows of {n_ctx} messages: {s['segments']:,} of {s['of_segments']:,} symbol-days "
            f"({100 * s['segments'] / max(s['of_segments'], 1):.2f} %) have fewer than {n_ctx} messages and are never "
            f"drawn; they hold {s['messages']:,} of {s['of_messages']:,} messages "
            f"({100 * s['messages'] / max(s['of_messages'], 1):.4f} %)")


def other_settings(old, config):
    """None if the stored config.json of a run (`old`, or None for a new run) describes the run
    `config` asks for, else {setting: (stored, asked)}. A config.json written before schemas
    existed has no word about them: that run is v1 with index positions and can be continued."""
    if old is None:
        return None
    old = {**TOKENS_DEFAULT, **({"n_ctx": N_CTX} if "n_ctx" in config else {}), **old}     # no window length stored: 128
    if old == config:
        return None
    return {k: (old.get(k), v) for k, v in config.items() if old.get(k) != v}


def pool_can_feed(cfg):
    """Stop unless a pool of this pipeline holds everything a model with Config `cfg` reads."""
    if cfg.ref_exact or cfg.n_clock > 1 or cfg.pos not in ("index", "count"):     # n_clock = 1 is the pace anchor
        raise SystemExit(f"this model reads inputs the pools of job.py do not carry (ref_exact {cfg.ref_exact}, "
                         f"n_clock {cfg.n_clock}, pos {cfg.pos!r}): only schema, variant and pos index|count are supported")


def save_checkpoint(model, path, extra):
    """The format of lobzip.nn.model.save_model (so load_model reads it), with the vocabulary
    given explicitly instead of read from the laptop's data folder. "cfg" holds the model's
    schema, variant and position kind; "vocab" is the class count per slot of that schema."""
    from dataclasses import asdict
    import torch
    import io
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()                                     # one write from start to end, as the state files
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict(), "vocab": tuple(model.sch.vocab),
                "mpid_vocab": mpid_vocab(), "extra": extra}, buf)
    with open(path, "wb") as f:
        f.write(buf.getbuffer())


def setup_torch(a):
    import torch
    if not torch.cuda.is_available():
        if os.environ.get("PACE_CPU_SMOKE"):               # experiments/15_pace_anchor: a tiny run on the laptop's CPU
            return
        raise SystemExit("no CUDA device: this subcommand needs a GPU")
    torch.backends.cuda.matmul.allow_tf32 = True          # as gpu_train.py and gpu_score.py of experiment 06
    torch.backends.cudnn.allow_tf32 = True
    if a.vram_cap_gb:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_cap_gb / total))


def place(td, a, model_gb=0.0):
    """Put a pool on the GPU when asked to, or (auto) when it takes at most a third of the
    memory the cap allows; otherwise leave it memory-mapped. Returns (td, where)."""
    import torch
    if not torch.cuda.is_available():                      # PACE_CPU_SMOKE
        return td, "memory-mapped (CPU smoke)"
    total = a.vram_cap_gb or torch.cuda.get_device_properties(0).total_memory / 2**30
    size = sum(t.numel() * t.element_size() for t in (td.tok, td.feat, td.ctx)) / 2**30
    if a.data == "gpu" or (a.data == "auto" and size <= total / 3):
        return td.to("cuda"), f"gpu ({size:.1f} GB)"
    ram = machine().get("ram_gb", 0)
    if ram and size > 0.8 * ram:
        say(f"NOTE: the pool ({size:.0f} GB) does not fit in the page cache of this machine ({ram:.0f} GB of memory): "
            "most windows will come from the disk, not from memory. The 'cold' loader rate of `job.py bench` "
            "is the ceiling on messages per second in that case.")
    return td, f"memory-mapped ({size:.1f} GB)"


def panel_picks(td, date):
    """Three fixed spans of 2,048 messages in each panel symbol's day `date` of a pool."""
    from lobzip import data
    from lobzip.scale.score import fixed_spans
    where = {tuple(p): i for i, p in enumerate(td.pairs)}
    return [(where[(s, date)], fixed_spans(int(td.rows[where[(s, date)]]) - 1)) for s in data.PANEL
            if (s, date) in where]


# ============================================================================= train

def cmd_train(a):
    import numpy as np
    import torch
    from lobzip import data
    from lobzip.nn.evaluate import day_nll, group_bits, tables
    from lobzip.nn.train import subset_check
    from lobzip.scale.pool import PoolData
    from lobzip.scale.score import spans_check, windows_per_batch
    from lobzip.scale.trainer import train_resumable
    setup_torch(a)
    install_mpid_vocab()
    run_dir = Path(a.bucket) / "runs" / a.name
    result_file = run_dir / "result.json"
    if result_file.exists():
        say(f"already done: {a.name} ({result_file})")
        return 0
    n_ctx = a.n_ctx
    check_n_ctx(n_ctx, a.pos)
    steps = a.message_steps // (a.batch * n_ctx)
    if steps < 1:
        raise SystemExit(f"--message-steps {a.message_steps:,} is less than one step of {a.batch} x {n_ctx} messages")
    days = train_days_of(a)
    config = {"name": a.name, "size": a.size, "universe": a.universe, "train_days": days, "message_steps": a.message_steps,
              "steps": steps, "batch": a.batch, "n_ctx": n_ctx, "lr": a.lr, "warmup": a.warmup, "seed": a.seed,
              "keep": a.keep, "checks": a.checks, "amp": "bf16", **tokens_of(a)}
    pace_noise = None                                      # experiments/15_pace_anchor; a run without the options records nothing new
    if a.pace_noise:
        pace_noise = {"k_max": a.pace_noise, "lo": a.pace_lo, "hi": a.pace_hi, "integer": bool(a.pace_int)}
        config["pace_noise"] = pace_noise
    if a.anchor:
        config["anchor"] = anchor_of(a)                    # True, or "forward"
    if a.censor:
        config["censor"] = a.censor
    diff = other_settings(read_json(run_dir / "config.json"), config)
    if diff is not None:
        raise SystemExit(f"run {a.name} exists with other settings {diff}: use another --name")
    write_json(run_dir / "config.json", config)
    train_name, train_meta = train_pool(a)
    val_name, _ = val_pool(a, data.VAL_DATE)
    td, where = place(PoolData(train_name, pos=a.pos, pace=anchor_of(a)), a)
    vd = PoolData(val_name, pos=a.pos, pace=anchor_of(a))  # stays memory-mapped: only a few spans are read
    intc = vd.pairs.index(("INTC", data.VAL_DATE))
    model = new_model(a.size, a.seed, **tokens_of(a), n_ctx=n_ctx, n_clock=1 if a.anchor else 0, censor=a.censor)
    init = read_json(run_dir / "init.json")
    if init is None:
        init = {"init_sha256": weights_fingerprint(model)}
        write_json(run_dir / "init.json", init)
    elif init["init_sha256"] != weights_fingerprint(model):
        raise SystemExit(f"run {a.name}: the untrained model the code builds now is not the one this run started "
                         "from (lobzip/nn/model.py changed?). Continue with the code the run was started with.")
    fwd = torch.compile(model) if a.compile else None
    check = {"intc": subset_check(vd, intc, CHECK_SPANS), "panel": spans_check(vd, panel_picks(vd, data.VAL_DATE))}
    extra = {"val_panel_bpm": check["panel"], "val_intc_bpm": check["intc"],
             # the same spans rule on the panel symbols of the LAST TRAIN day: data the model has seen
             "trainday_panel_bpm": spans_check(td, panel_picks(td, days[-1]))}
    chosen = "intc" if a.keep == "best-intc" else "panel"
    extra.pop(f"val_{chosen}_bpm")
    say(f"=== {a.name}: {a.size} ({model.n_params():,} parameters), {td.n_messages:,} train messages ({where}), "
        f"{steps:,} steps of {a.batch} x {n_ctx} = {a.batch * n_ctx:,} messages per step, lr {a.lr}, seed {a.seed}, "
        f"keep {a.keep}"
        + ("" if tokens_of(a) == TOKENS_DEFAULT else f", schema {a.schema} {a.variant}, positions by {a.pos}")
        + (f", pace anchor ({anchor_of(a)})" if a.anchor else "") + (f", pace noise {pace_noise}" if pace_noise else "")
        + (f", slow gaps censored from time octave {a.censor}" if a.censor else ""))
    say(short_days_line(td, n_ctx))

    def on_save(st):
        write_json(run_dir / "progress.json", {"step": st["step"], "steps": steps, "train_sec": round(st["sec"], 1),
                                               "calls": st["calls"], "curve": st["curve"]})

    limit = None if a.time_limit_min is None else max(a.time_limit_min * 60 - (time.time() - T_START), 0.0)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    done, info = train_resumable(
        model, td, steps, a.batch, a.lr, run_dir / "state.pt", warmup=a.warmup, seed=a.seed,
        check=check[chosen], check_every=max(steps // a.checks, 1), keep_best=a.keep != "final",
        time_limit=limit, save_every_sec=a.save_every_min * 60, log=say, extra_checks=extra,
        prefetch=0 if td.tok.device.type == "cuda" else a.prefetch, forward=fwd, slots=2, on_save=on_save,
        loader_threads=a.loader_threads, **({"pace_noise": pace_noise} if pace_noise else {}))
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0
    if not done:
        say(f"stopped at step {info['steps_done']:,} of {steps:,}; the state is in {run_dir}. "
            f"Run the same command again to continue (exit code {EXIT_AGAIN}).")
        return EXIT_AGAIN
    # the finished model: INTC validation day, whole, bf16, as experiment 06 scored its runs
    t0 = time.time()
    nll = day_nll(model, vd, intc, windows_per_batch=windows_per_batch(model))     # 64 windows of 128, or as many messages
    ex = vd.extras(intc)
    tab = tables(group_bits(nll, ex["rawbits"]), ex["typ"], ex["chg"], np.asarray(ex["ts"]))
    save_checkpoint(model, run_dir / f"{a.name}.pt", {"run": a.name, "val_bpm": tab["all"]["total"], "config": config})
    write_json(result_file, {
        **config, "params": model.n_params(), "train_messages": td.n_messages, "train_symbol_days": len(td.pairs),
        "left_out_of_the_pool": train_meta["failed"], "data_on": where, "compiled": bool(a.compile),
        **({} if n_ctx == N_CTX else {"too_short_for_a_window": td.too_short(n_ctx)}),
        "passes_over_data": round(info["messages_seen"] / td.n_messages, 4), **info,
        "curve_columns": {"val_bpm": f"validation day, {'INTC three spans' if chosen == 'intc' else 'panel spans'} "
                                     "(model part only, bf16): decides which weights are kept",
                          "trainday_panel_bpm": f"the same spans rule on the panel symbols of train day {days[-1]}"},
        "peak_vram_gb": peak, "eval_sec": round(time.time() - t0, 1), "val": tab,
        "val_slot_bpm": dict(zip(model.sch.slot_names, [round(float(v), 4) for v in nll.mean(0)])),
        "accounting": f"ideal codelength, Track B, frozen weights, bf16, INTC {data.VAL_DATE} whole day",
        **init, "code": code_fingerprint(), "machine": machine()})
    say(f"{a.name}: INTC validation {tab['all']['total']:.3f} bpm; {info['train_sec']:.0f} s of training in "
        f"{info['calls']} call(s); checkpoint {run_dir / (a.name + '.pt')}")
    return 0


# ============================================================================= score

def load_run(a):
    """The model of a finished run (its checkpoint), or of an unfinished one (--from-state)."""
    import torch
    from lobzip.nn.model import load_model
    from lobzip.scale.trainer import load_state
    if a.ckpt:
        return load_model(a.ckpt, "cuda"), str(a.ckpt)
    run_dir = Path(a.bucket) / "runs" / a.run
    path = run_dir / f"{a.run}.pt"
    if path.exists() and not a.from_state:
        return load_model(path, "cuda"), str(path)
    config = read_json(run_dir / "config.json")
    ck = load_state(run_dir / "state.pt", 2, "cpu", say)
    if config is None or ck is None:
        raise SystemExit(f"{run_dir}: neither a checkpoint nor a readable state")
    model = new_model(config["size"], config["seed"], **tokens_of(config), n_ctx=config.get("n_ctx", N_CTX),
                      n_clock=1 if config.get("anchor") else 0, censor=config.get("censor", 0))
    state = ck["st"]["best_state"] if a.from_state == "best" and ck["st"]["best_state"] is not None else ck["model"]
    model.load_state_dict(state)
    model.mpid_vocab = mpid_vocab()
    return model.eval(), f"{run_dir}/state.pt ({a.from_state or 'last'} weights at step {ck['st']['step']})"


def cmd_score(a):
    import numpy as np
    import torch
    from lobzip import data
    from lobzip.nn.evaluate import day_nll, group_bits
    from lobzip.scale.pool import PoolData
    from lobzip.scale.score import frozen_bits, panel_total, summary, windows_per_batch
    refuse_test_day([a.date], a)
    setup_torch(a)
    install_mpid_vocab()
    tag = a.tag or (a.run or Path(a.ckpt).stem)
    bf16 = a.arithmetic == "bf16"
    out_file = Path(a.bucket) / "scores" / f"score_{tag}_{a.date}_every{a.every}{'_bf16' if bf16 else ''}.json"
    res = read_json(out_file, {"per_symbol": {}})
    symbols = a.symbols or list(data.PANEL)
    todo = [s for s in symbols if s not in res["per_symbol"]]
    if not todo and "panel" in res:
        say(f"nothing to do: {out_file}")
        return 0
    model, source = load_run(a)
    if not np.array_equal(np.asarray(model.mpid_vocab), mpid_vocab()):
        raise SystemExit("the checkpoint was trained with another MPID vocabulary than the pool's tokens use")
    # the validation pool has to hold the tokens the MODEL was trained on: its schema decides
    pool_can_feed(model.cfg)
    stored = {k: getattr(model.cfg, k) for k in TOKENS_DEFAULT}
    asked = {k: v for k, v in tokens_of(a).items() if v is not None}
    if any(stored[k] != v for k, v in asked.items()):
        raise SystemExit(f"the checkpoint is {stored}, the command line asks for {asked}: leave --schema, --variant "
                         "and --pos away (score reads them from the checkpoint) or give the checkpoint's")
    a.schema, a.variant, a.pos = stored["schema"], stored["variant"], stored["pos"]
    n_ctx = model.cfg.n_ctx                                 # the window length is the checkpoint's, like the schema
    if a.n_ctx is not None and a.n_ctx != n_ctx:
        raise SystemExit(f"the checkpoint's window is {n_ctx} messages, the command line asks for {a.n_ctx}: leave "
                         "--n-ctx away (score reads it from the checkpoint)")
    # the pace anchor, like the schema, is the checkpoint's (True, "forward", or none)
    a.anchor = (getattr(model, "extra", {}).get("config", {}).get("anchor") or True) if model.cfg.n_clock else False
    val_name, meta = val_pool(a, a.date)
    vd = PoolData(val_name, pos=a.pos, pace=anchor_of(a))
    res.update({"checkpoint": source, "tag": tag, "date": a.date, "mode": "frozen", "every": a.every, **stored,
                **({} if n_ctx == N_CTX else {"n_ctx": n_ctx}),
                "accounting": "ideal codelength, Track B, frozen weights, "
                              + ("bf16 autocast with TF32 matrix products (the arithmetic of "
                                 "experiments/09_tokenization/gpu_score.py); " if bf16 else
                                 "float32 with TF32 matrix products "
                                 "(the arithmetic of experiments/06_universality_scaling/gpu_score.py); ")
                              + ("whole days" if a.every == 1 else f"one block of 16,384 messages in {a.every}"),
                "groups_note": "groups = bits per message by reporting group (model bits of the schema's slots plus "
                               "raw bits); raw_groups = the raw part alone, the bits the tokenizer sends unmodelled"})
    where = {tuple(p): i for i, p in enumerate(vd.pairs)}
    for sym in todo:
        day = where[(sym, a.date)]
        ex = vd.extras(day)
        t0 = time.time()
        bits = frozen_bits(model, vd, day, ex["rawbits"], a.every, amp=bf16)
        res["per_symbol"][sym] = {**summary(bits, np.asarray(ex["ts"]), ex["rawbits"]), "sec": round(time.time() - t0, 1)}
        if a.save_arrays:
            d = Path(a.bucket) / "scores" / "codelengths" / tag / sym
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{a.date}.npy", bits.astype(np.float32))
        write_json(out_file, res)
        say(f"{tag} {sym} {a.date}: {res['per_symbol'][sym]['total']:.4f} bpm over {res['per_symbol'][sym]['n']:,} "
            f"of {len(bits):,} messages, {res['per_symbol'][sym]['sec']:.0f} s")
    res["panel"] = panel_total({s: res["per_symbol"][s] for s in symbols})
    if "INTC" in symbols:                                   # the number experiment 06 quotes for a training run
        day = where[("INTC", a.date)]
        ex = vd.extras(day)
        bits = group_bits(day_nll(model, vd, day, windows_per_batch=windows_per_batch(model)), ex["rawbits"])
        res["intc_whole_day_bf16"] = {"n": int(len(bits)), "total": round(float(bits.sum(dtype=np.float64) / len(bits)), 4),
                                      "accounting": "whole day, bf16 autocast, as gpu_train.py scores a finished run"}
    res["machine"] = machine()
    res["code"] = code_fingerprint()
    write_json(out_file, res)
    say(f"{tag} {a.date}: panel {res['panel']['total']:.4f} bpm over {res['panel']['n']:,} messages of "
        f"{res['panel']['symbols']} symbols" + (f"; INTC whole day bf16 {res['intc_whole_day_bf16']['total']:.3f}"
                                                 if "intc_whole_day_bf16" in res else ""))
    return 0


# ============================================================================= bench

def bench_one(size, batch, td, seconds, compiled=None, prefetch=0, lr=3e-4, threads=8, plain_step_sec=None,
              tokens=None, n_ctx=N_CTX):
    """Steps per second and peak memory of one setting. Returns a dict (or the error).
    tokens: {"schema", "variant", "pos"} of the model (default: v1, index positions).
    batch: windows per step; n_ctx: messages per window (a step holds batch x n_ctx messages).

    A compiled model is given time to settle before it is measured: torch.compile may compile
    again on later steps (new shapes inside the model), and those steps say nothing about the
    speed afterwards. It counts as settled after two steps in a row under three times the plain
    model's step time (`plain_step_sec`); if that has not happened after 24 steps or 150 s, the
    record says "settled": false and its rate is that of the last steps tried."""
    import numpy as np
    import torch
    from lobzip.nn.train import make_opt
    from lobzip.scale.trainer import Feeder, batch_loss
    dev = torch.device("cuda")
    rec = {"size": size, "batch": batch, "data": "gpu" if td.tok.device.type == "cuda" else "memory-mapped",
           "prefetch": prefetch, "compiled": compiled is not None}
    feeder = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = new_model(size, 0, **(tokens or TOKENS_DEFAULT), n_ctx=n_ctx)
        fwd = model
        if compiled is not None:
            t0 = time.time()
            fwd = torch.compile(model, **compiled)
        opt = make_opt(model, lr)
        feeder = Feeder(td, batch, n_ctx, np.random.default_rng(0), dev, prefetch, threads)

        def step():
            tok, ctx, feat, sym, extra = feeder.next()
            loss = batch_loss(fwd, model.cfg, tok, ctx, feat, sym, dev, True, extra)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            return loss.item()

        step()                                             # the first step pays for compilation and warm-up
        if compiled is not None:
            rec["compile_sec"] = round(time.time() - t0, 1)
            fast, n_warm, t_warm = 0, 0, time.time()
            while fast < 2 and n_warm < 24 and time.time() - t_warm < 150:
                t1 = time.time()
                step()
                torch.cuda.synchronize()
                n_warm += 1
                fast = fast + 1 if plain_step_sec and time.time() - t1 < 3 * plain_step_sec else 0
            rec.update(settled=fast >= 2, steps_before_measuring=n_warm + 1,
                       settle_sec=round(time.time() - t_warm, 1))
        else:
            for _ in range(4):
                step()
        torch.cuda.synchronize()
        t0, n = time.time(), 0
        while n < 3 or time.time() - t0 < seconds:
            step()
            n += 1
        torch.cuda.synchronize()
        dt = time.time() - t0
        rec.update(params=model.n_params(), steps=n, steps_per_sec=round(n / dt, 2),
                   messages_per_sec=round(n * batch * n_ctx / dt),
                   peak_allocated_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   peak_reserved_gb=round(torch.cuda.max_memory_reserved() / 2**30, 2))
    except torch.OutOfMemoryError:
        rec["error"] = "out of GPU memory (or over --vram-cap-gb)"
    except Exception as exc:                               # noqa: BLE001  (e.g. torch.compile without a C compiler)
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    finally:
        if feeder is not None:
            feeder.close()
    return rec


def drop_from_page_cache(pool_dir):
    """Ask the kernel to forget the cached pages of a pool's files (they must not be mapped by
    this process at that moment). Needs no privilege; works on clean pages, hence the fsync."""
    for k in ("tok", "feat", "ctx"):
        fd = os.open(Path(pool_dir) / f"{k}.npy", os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def gather_rate(td, idxs, gatherer):
    """Messages per second of fetching the windows `idxs` (a list of index matrices) from a
    memory-mapped pool, without a GPU: numpy indexing in this thread, or a Gatherer."""
    import numpy as np
    t0 = time.time()
    for idx in idxs:
        for arr in (td.tok, td.ctx, td.feat):
            gatherer(arr.numpy(), idx) if gatherer else arr.numpy()[np.ascontiguousarray(idx)]
    return round(sum(i.shape[0] * (i.shape[1] - 1) for i in idxs) / (time.time() - t0))


def loader_rates(name, threads=8, batch=128, n_ctx=N_CTX):
    """How fast can training windows be read from the pool on this machine's disk?

    cold:         the pool's pages were dropped from the page cache first, so every page comes
                  from the disk. This is what a pool larger than main memory looks like for most
                  of its windows.
    first_touch:  the pages are in the page cache (true right after a pool was built, while
                  main memory is larger than the pool) but this process has not used them yet.
    mapped:       the same windows a second time.
    Each with numpy indexing in one thread (the loader before experiment 08) and with
    lobzip.scale.fastgather.Gatherer (`threads` threads)."""
    import gc
    import numpy as np
    from lobzip.scale.fastgather import Gatherer
    from lobzip.scale.pool import PoolData
    out = {"batch": batch, "threads": threads, "pool": name}
    g = Gatherer(threads)
    rng = np.random.default_rng(1)
    for key, gatherer, n_cold in (("one_thread_numpy", None, 12), (f"gatherer_{threads}_threads", g, 40)):
        drop_from_page_cache(PoolData(name).dir)
        gc.collect()
        td = PoolData(name)
        g(td.tok.numpy(), td.sample(4, n_ctx, rng)[0])            # compile (touches four windows)
        cold = [td.sample(batch, n_ctx, rng)[0] for _ in range(n_cold)]
        row = {"cold": gather_rate(td, cold, gatherer)}
        del td
        gc.collect()
        with open(PoolData(name).dir / "feat.npy", "rb") as f:    # bring the pool back into the page cache
            t0, n = time.time(), 0
            while chunk := f.read(64 << 20):
                n += len(chunk)
        out["sequential_read_mb_per_sec"] = round(n / 1e6 / (time.time() - t0))
        for k in ("tok", "ctx"):
            (PoolData(name).dir / f"{k}.npy").read_bytes()
        td = PoolData(name)
        warm = [td.sample(batch, n_ctx, rng)[0] for _ in range(40)]
        row["first_touch"] = gather_rate(td, warm, gatherer)
        row["mapped"] = gather_rate(td, warm, gatherer)
        out[key] = row
        del td
        gc.collect()
    g.close()
    return out


def cmd_bench(a):
    """The calibration job: run first on each candidate machine. Stays inside --budget-sec."""
    import torch
    from lobzip import data
    from lobzip.scale import widepool
    from lobzip.scale.pool import PoolData
    setup_torch(a)
    install_mpid_vocab()
    n_ctx = a.n_ctx
    check_n_ctx(n_ctx, a.pos)
    ref_batch = max(1, 128 * N_CTX // n_ctx)               # "128 windows of 128" in windows of n_ctx
    u = universe_of(a)
    day = u["train_dates"][0]
    res = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": machine(), "code": code_fingerprint(), "vram_cap_gb": a.vram_cap_gb,
           "budget_sec": a.budget_sec, "window": n_ctx, "day": day, **tokens_of(a), "configs": [], "skipped": []}
    say("machine:", res["machine"])
    # data: the panel on one train day (memory-mapped), and four of its symbols for the GPU copy
    t0 = time.time()
    local = stage_packs(a, [day])
    big = widepool.build_pool(pool_name("bench", a, [day], data.PANEL), [(s, day) for s in data.PANEL], local,
                              mpid_vocab(), workers=a.workers, log=say, schema=a.schema, variant=a.variant)
    few = ("INTC", "SIRI")                                 # small: its bytes count in every "peak" below
    small = widepool.build_pool(pool_name("benchgpu", a, [day], few), [(s, day) for s in few], local,
                                mpid_vocab(), workers=a.workers, log=say, schema=a.schema, variant=a.variant)
    res["pool"] = {"messages": big["n_messages"], "bytes": big["bytes"], "build_sec": big["seconds"],
                   "tokenize_messages_per_cpu_sec": big["messages_per_cpu_second"], "workers": a.workers,
                   "stage_and_build_sec": round(time.time() - t0, 1)}
    td_map = PoolData(pool_name("bench", a, [day], data.PANEL), pos=a.pos)
    td_gpu = PoolData(pool_name("benchgpu", a, [day], few), pos=a.pos).to("cuda")
    res["gpu_data_gb"] = round(small["bytes"] / 2**30, 2)  # included in the peaks of the "gpu" settings
    out_file = Path(a.bucket) / "bench" / f"bench_{a.tag or 'local'}.json"
    sizes, batches = a.sizes, a.batches

    def left():
        return a.budget_sec - (time.time() - T_START)

    def run(size, batch, td, **kw):
        if left() < a.seconds + 15:
            res["skipped"].append({"size": size, "batch": batch, "why": "time budget", **{k: str(v) for k, v in kw.items()}})
            return None
        rec = bench_one(size, batch, td, a.seconds, tokens=tokens_of(a), n_ctx=n_ctx, **kw)
        res["configs"].append(rec)
        write_json(out_file, res)
        say(json.dumps(rec))
        return rec

    for size in sizes:                                     # 1. plain steps, data on the GPU and memory-mapped
        for batch in batches:
            run(size, batch, td_gpu)
            run(size, batch, td_map, prefetch=a.prefetch, threads=a.loader_threads)
    run(sizes[min(1, len(sizes) - 1)], ref_batch, td_map, prefetch=0) # 2. what the prefetch thread is worth
    del td_map                                             # 3. the loader alone, warm and cold (the pool must be unmapped)
    res["loader_messages_per_sec"] = loader_rates(pool_name("bench", a, [day], data.PANEL), a.loader_threads,
                                                  batch=ref_batch, n_ctx=n_ctx)
    write_json(out_file, res)
    say("loader:", json.dumps(res["loader_messages_per_sec"]))
    if not a.no_compile:                                   # 4. torch.compile, most useful settings first
        plain = {(r["size"], r["batch"]): r.get("messages_per_sec") for r in res["configs"]
                 if r["data"] == "gpu" and not r["compiled"]}
        worst, stop = 0.0, None
        for batch in sorted(batches, key=lambda b: (b != ref_batch, -b)):
            for size in sizes:
                base = plain.get((size, batch))
                if stop or not base or left() < worst + a.seconds + 20:
                    res["skipped"].append({"size": size, "batch": batch, "compiled": True,
                                           "why": stop or ("time budget" if base else "the plain model did not run")})
                    continue
                rec = run(size, batch, td_gpu, compiled={}, plain_step_sec=batch * n_ctx / base)
                if rec is None:
                    continue
                worst = max(worst, rec.get("compile_sec", 0.0) + rec.get("settle_sec", 0.0))
                if "error" in rec and "memory" not in rec["error"]:
                    stop = f"torch.compile failed for {size} at batch {batch}"
                elif rec.get("settled") is False:                           # no point in paying for the others
                    stop = (f"torch.compile had not settled for {size} at batch {batch} after "
                            f"{rec['steps_before_measuring']} steps and {rec['compile_sec'] + rec['settle_sec']:.0f} s")
                elif rec.get("messages_per_sec", base) < base:
                    stop = (f"torch.compile was slower than the plain model for {size} at batch {batch}: "
                            f"{rec['messages_per_sec']:,} against {base:,} messages per second")
        if stop:
            say(stop + "; the other compiled settings were skipped")
    res["wall_sec"] = round(time.time() - T_START, 1)
    write_json(out_file, res)
    say(f"bench done in {res['wall_sec']:.0f} s: {len(res['configs'])} settings, {len(res['skipped'])} skipped -> {out_file}")
    return 0


# ============================================================================= command line

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q, universe=True):
        q.add_argument("--bucket", required=True, help="the folder that outlives the job (the mounted bucket)")
        q.add_argument("--work", help="fast local disk; sets LOBZIP_DATA_DIR=<work>/data and LOBZIP_RAW_DIR=<work>/raw "
                                      "unless they are set")
        q.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8), help="CPU processes at a time")
        q.add_argument("--i-am-the-final-test", action="store_true", help="allow the TEST day 2020-01-30")
        if universe:
            q.add_argument("--universe", type=int, required=True, help="number of symbols (the 24 panel symbols included)")

    def tokens(q, model=True, default="v1"):
        q.add_argument("--schema", choices=["v1", "v2"], default=default,
                       help="token schema: v1 = lobzip/nn/tokens.py (19 slots), v2 = lobzip/nn/tokens2.py (23 slots)")
        q.add_argument("--variant", default=None, help="the switches of schema v2, letters of p c l (default for v2: pcl)")
        if model:
            q.add_argument("--pos", choices=["index", "count"], default=None if default is None else "index",
                           help="positions of the model: the learned table of the place in the window, or rotary "
                                "positions driven by the message count")

    def window(q, default=N_CTX, what="messages in a window (default 128, as every run before 2026-12-01); another "
                                      "length needs --pos count"):
        q.add_argument("--n-ctx", type=int, default=default, metavar="N", help=what)

    def gpu(q):
        q.add_argument("--vram-cap-gb", type=float, default=None, help="refuse to use more GPU memory than this")
        q.add_argument("--prefetch", type=int, default=4, help="batches a thread gathers ahead from a memory-mapped pool")
        q.add_argument("--loader-threads", type=int, default=8, help="threads that copy the windows of a batch out of the pool")

    q = sub.add_parser("fetch", help="download raw day files into the bucket")
    common(q, universe=False)
    q.add_argument("--days", nargs="+", required=True, metavar="YYYY-MM-DD")
    q.add_argument("--file", action="append", default=[], metavar="DATE=NAME", help="file name of a day that is not MMDDYYYY.NASDAQ_ITCH50.gz")
    q.add_argument("--base-url", default=NASDAQ)
    q.add_argument("--recheck", action="store_true", help="hash again even if the bucket already lists the file")
    q.add_argument("--drop-local", action="store_true", help="delete the local copy once the file is in the bucket")
    q.set_defaults(func=cmd_fetch)

    q = sub.add_parser("prep", help="raw files -> counts -> universe -> packs")
    common(q)
    q.add_argument("--train-days", nargs="+", default=["2019-07-30", "2019-08-30", "2019-10-30"],
                   help="the days the universe is fixed from (and trained on)")
    q.add_argument("--extra-train-days", nargs="+", default=[], metavar="YYYY-MM-DD",
                   help="more days to train on, packed with the same universe; they have no say in it")
    q.add_argument("--val-days", nargs="+", default=["2019-12-30"], help="days packed for the 24 panel symbols only")
    q.set_defaults(func=cmd_prep)

    q = sub.add_parser("pool", help="packs -> token pools on local disk (train, bench and score do this themselves)")
    common(q)
    tokens(q, model=False)
    window(q, None, "also print how many symbol-days are too short for a window of N messages (the pool itself "
                    "does not depend on the window length)")
    q.add_argument("--train-days", nargs="+", default=None, help="default: every train day that prep packed")
    q.add_argument("--anchor", action="store_true", help="experiments/15_pace_anchor: build the pools with pace.npy")
    q.add_argument("--anchor-kind", choices=["trailing", "forward"], default="trailing")
    q.set_defaults(func=cmd_pool)

    q = sub.add_parser("bench", help="training speed and peak memory by model size and batch")
    common(q)
    tokens(q)
    window(q)
    gpu(q)
    q.add_argument("--tag", help="name of the output file, e.g. the machine flavor")
    q.add_argument("--sizes", nargs="+", default=list(SIZES), choices=list(SIZES))
    q.add_argument("--batches", nargs="+", type=int, default=[32, 128, 512], help="windows per step")
    q.add_argument("--seconds", type=float, default=4.0, help="measured seconds per setting")
    q.add_argument("--budget-sec", type=float, default=540.0, help="stop starting new settings after this")
    q.add_argument("--no-compile", action="store_true")
    q.set_defaults(func=cmd_bench)

    q = sub.add_parser("train", help="train one model, resumably")
    common(q)
    tokens(q)
    window(q)
    gpu(q)
    q.add_argument("--name", required=True)
    q.add_argument("--size", required=True, choices=list(SIZES))
    q.add_argument("--train-days", nargs="+", default=None, help="default: every train day that prep packed")
    q.add_argument("--message-steps", type=int, required=True,
                   help="total training messages seen (steps x batch x n_ctx; n_ctx is 128 unless --n-ctx says otherwise)")
    q.add_argument("--batch", type=int, default=32,
                   help="windows per step (recipe so far: 32 windows of 128 messages); a step holds batch x n_ctx messages")
    q.add_argument("--lr", type=float, required=True, help="peak learning rate (recipe so far: 1e-3 for S, 6e-4 for M)")
    q.add_argument("--warmup", type=int, default=100, help="warm-up steps (recipe so far: 100)")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--keep", default="best-intc", choices=["best-intc", "best-panel", "final"],
                   help="which weights the run ends with: the best check on the three INTC validation spans (the "
                        "recipe so far), the best check on the panel validation spans, or the last")
    q.add_argument("--checks", type=int, default=12, help="validation checks over the run (recipe so far: 12)")
    q.add_argument("--save-every-min", type=float, default=10.0, help="interval of state files in the bucket")
    q.add_argument("--time-limit-min", type=float, default=None,
                   help="minutes after the start of this process at which to save and stop (set it well below the job timeout)")
    q.add_argument("--data", default="auto", choices=["auto", "gpu", "mmap"])
    q.add_argument("--compile", action="store_true", help="torch.compile the model")
    q.add_argument("--anchor", action="store_true",
                   help="experiments/15_pace_anchor: the pace anchor as a model input (lobzip.nn.pace.anchor_codes)")
    q.add_argument("--anchor-kind", choices=["trailing", "forward"], default="trailing",
                   help="with --anchor: trailing = the rate of the last 30 minutes (default); forward = the rate of the NEXT "
                        "2,048 messages (lobzip.nn.pace.goal_codes: it reads the future, so the run's bits are not a codelength)")
    q.add_argument("--censor", type=int, default=0, metavar="C",
                   help="experiments/15_pace_anchor: hide from the trunk how long a gap (or an order's age) of time-octave class "
                        "C or more was, in training, scoring and simulation alike (21: 1.05 ms or more; 0 = off)")
    q.add_argument("--pace-noise", type=float, default=0.0, metavar="K",
                   help="experiments/15_pace_anchor: pace noise on the inputs of every training batch, one shift per "
                        "window uniform in [-K, K] octaves (0 = off)")
    q.add_argument("--pace-lo", type=float, default=20.0, help="gaps under 2^LO ns are not shifted (default 20: 1 ms)")
    q.add_argument("--pace-hi", type=float, default=23.0,
                   help="gaps over 2^HI ns get the whole shift (default 23: 8 ms), a ramp between; LO = HI = 0: every gap")
    q.add_argument("--pace-int", action="store_true", help="the shift is an integer of -K .. K")
    q.set_defaults(func=cmd_train)

    q = sub.add_parser("score", help="frozen codelengths of a run on the validation day")
    common(q)
    tokens(q, default=None)                                 # read from the checkpoint; given, they must agree with it
    window(q, None, "read from the checkpoint; given, it must agree with it")
    gpu(q)
    q.add_argument("--run", help="name of a run in the bucket")
    q.add_argument("--ckpt", help="or: a checkpoint file")
    q.add_argument("--from-state", choices=["best", "last"], default=None, help="score an unfinished run from its state file")
    q.add_argument("--date", default="2019-12-30")
    q.add_argument("--every", type=int, default=1, help="1 = whole days; k = one block of 16,384 messages in k")
    q.add_argument("--symbols", nargs="+", default=None, help="default: the 24 panel symbols")
    q.add_argument("--tag", help="name in the output file (default: the run)")
    q.add_argument("--save-arrays", action="store_true", help="also store bits per message and group (.npy)")
    q.add_argument("--arithmetic", choices=["float32", "bf16"], default="float32",
                   help="float32 (as experiment 06 scored, the default) or bf16 autocast (as experiment 09 scored its "
                        "arms: faster, a fourth-decimal difference); a bf16 result goes to its own file (..._bf16.json)")
    q.set_defaults(func=cmd_score)

    a = p.parse_args(argv)
    if a.work:
        os.environ.setdefault("LOBZIP_DATA_DIR", str(Path(a.work) / "data"))
        os.environ.setdefault("LOBZIP_RAW_DIR", str(Path(a.work) / "raw"))
    if a.cmd == "score" and not (a.run or a.ckpt):
        p.error("score needs --run or --ckpt")
    if getattr(a, "schema", None) is not None:              # v2 without a variant is pcl; v1 has none
        a.variant = a.variant if a.variant is not None else ("pcl" if a.schema == "v2" else "")
        if (a.schema == "v1" and a.variant) or (a.schema == "v2" and (not a.variant or set(a.variant) - set("pcl"))):
            p.error(f"--schema {a.schema} --variant {a.variant!r}: v1 has no variant, v2 takes letters of p, c, l")
    elif getattr(a, "variant", None) is not None:
        p.error("--variant needs --schema")
    return a.func(a) or 0


if __name__ == "__main__":
    sys.exit(main())
