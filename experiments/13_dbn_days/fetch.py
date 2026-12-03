# Author: Claude Code, 2026-12-01
"""Buy days of order-by-order Nasdaq records (dataset XNAS.ITCH, schema MBO) from the vendor.

    fetch.py --date 2019-12-30 --symbols INTC --out data/dbn          prints the quote and stops
    fetch.py --date 2019-12-30 --symbols INTC --out data/dbn --yes    buys it

This buys data from the vendor when --yes is given, and only then. Without --yes the only
calls are the vendor's metadata calls: its quote, the billable bytes and the record count of
exactly the request that --yes would make.

The key is read from the environment variable DATABENTO_API_KEY and from nowhere else. It is
never printed and never written to a file; error messages of the vendor's client are scrubbed
of it before they are shown.

What is requested: one Eastern calendar day per --date, 00:00 to 00:00 US/Eastern, given to
the vendor in UTC. NOT the UTC date: a Nasdaq day runs 04:00 to 20:00 Eastern, and in winter
its last hour (after 19:00) lies on the next UTC date. The vendor filters on its receive time,
so the window is wider than the session on both sides.

--symbols  A,B,C | a universe.json | a text file, one symbol per line (at most 2,000: the
           vendor's limit per request) | ALL (every symbol; the vendor's ALL_SYMBOLS)
--mode     stream: one request, the file arrives as it is produced. Simple, but a broken
                   connection means asking, and paying, again. For small requests.
           batch:  the vendor prepares files, they are downloaded afterwards. Paid once at
                   submission; the job's id is saved in OUT/job_<date>_<what>.json first, and
                   a second run with the same arguments continues the download of THAT job
                   instead of buying again. For whole days.
           auto (default): batch for ALL or for more than 2 GB, else stream.
--max-usd  with --yes: stop if the quote for everything is above this many dollars.
--symbology-only  only save OUT/symbology_<date>.json (which instrument id is which symbol
           that day; a free call) for --symbols. A download of ALL symbols has no mapping in
           its header, so convert.py needs this file; it can be made for the universe's
           symbols at any time.

Written to OUT: the data as xnas-itch-<date>-<what>.mbo.dbn.zst (a batch job that delivers
more than one data file leaves them in the folder named by the job id, which convert.py also
takes), symbology_<date>.json, and fetch_<date>_<what>.json (the request, the quote, the time;
no key). The test day is refused.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

DATASET, SCHEMA = "XNAS.ITCH", "mbo"
KEY_VAR = "DATABENTO_API_KEY"
SYMBOL_LIMIT = 2000
BATCH_ABOVE_BYTES = 2 * 10**9
JOB_FIELDS = ("id", "state", "cost_usd", "billed_size", "record_count", "actual_size", "package_size", "dataset",
              "schema", "start", "end", "encoding", "compression", "split_duration", "stype_in", "stype_out",
              "ts_received", "ts_expiration")             # what is kept of a job's description: no key, no user id


def utc_iso(ns: int) -> str:
    return dt.datetime.fromtimestamp(ns // 10**9, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def call(secret: str, what: str, fn, **kw):
    """Run one call of the vendor's client. If it fails, stop with its message, without the key."""
    try:
        return fn(**kw)
    except Exception as exc:                              # noqa: BLE001  (shown, scrubbed, and the run stops)
        text = f"{type(exc).__name__}: {exc}".replace(secret, "***")
        raise SystemExit(f"the vendor's client failed in {what}: {text}") from None


def what_label(symbols) -> str:
    if symbols == "ALL":
        return "ALL"
    return "_".join(symbols) if len(symbols) <= 3 else f"{len(symbols)}symbols"


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    os.replace(tmp, path)


def resolve(client, key, date, symbols, out: Path, required: bool) -> None:
    """Save which instrument id is which symbol on `date` (free)."""
    nxt = (dt.date.fromisoformat(date) + dt.timedelta(days=1)).isoformat()
    groups = ["ALL_SYMBOLS"] if symbols == "ALL" else \
        [symbols[i:i + SYMBOL_LIMIT] for i in range(0, len(symbols), SYMBOL_LIMIT)]
    merged = {"result": {}, "not_found": [], "partial": [], "start_date": date, "end_date": nxt,
              "stype_in": "raw_symbol", "stype_out": "instrument_id", "dataset": DATASET}
    try:
        for group in groups:
            r = call(key, "symbology.resolve", client.symbology.resolve, dataset=DATASET, symbols=group,
                     stype_in="raw_symbol", stype_out="instrument_id", start_date=date, end_date=nxt)
            merged["result"].update(r.get("result", {}))
            merged["not_found"] += list(r.get("not_found", []))
            merged["partial"] += list(r.get("partial", []))
    except SystemExit as exc:
        if required:
            raise
        print(f"WARNING: no symbology file for {date} ({exc}). convert.py needs one for a download of all symbols: "
              f"run  fetch.py --date {date} --symbols <universe.json> --out {out} --symbology-only  (free).")
        return
    write_json(out / f"symbology_{date}.json", merged)
    print(f"{date}: symbology saved, {len(merged['result']):,} symbols with an instrument id, "
          f"{len(merged['not_found'])} not found" + (f" (first: {merged['not_found'][:8]})" if merged["not_found"] else ""))


def buy_stream(client, key, request, final: Path) -> list:
    part = final.with_name(final.name + ".part")
    call(key, "timeseries.get_range", client.timeseries.get_range, path=str(part), stype_out="instrument_id", **request)
    os.replace(part, final)
    return [final]


def buy_batch(client, key, request, job_file: Path, out: Path, wait_min: float, final: Path) -> list:
    """Submit the job (unless OUT already has one for this request), wait, download. A single
    data file is moved to `final`; several stay in the folder named by the job id."""
    if job_file.exists():
        job = json.loads(job_file.read_text())
        print(f"continuing job {job['id']} from {job_file.name}: nothing is bought again")
    else:
        job = call(key, "batch.submit_job", client.batch.submit_job, encoding="dbn", compression="zstd",
                   split_duration="none", delivery="download", stype_out="instrument_id", **request)
        job = {k: job[k] for k in JOB_FIELDS if k in job}
        write_json(job_file, job)                         # before anything else: the purchase must not be lost
        print(f"job {job['id']} submitted (saved in {job_file.name})")
    deadline = time.time() + wait_min * 60
    while True:
        state = call(key, "batch.get_job_details", client.batch.get_job_details, job_id=job["id"]).get("state")
        if state == "done":
            break
        if state == "expired":
            raise SystemExit(f"job {job['id']} has expired at the vendor; delete {job_file} to buy again")
        if time.time() > deadline:
            raise SystemExit(f"job {job['id']} is still '{state}' after {wait_min:.0f} minutes. Run the same command "
                             "again later: it continues with this job and buys nothing.")
        time.sleep(30)
    files = [Path(f) for f in call(key, "batch.download", client.batch.download, job_id=job["id"], output_dir=str(out))]
    records = [f for f in files if f.name.endswith((".dbn.zst", ".dbn"))]
    if len(records) == 1:                                 # one data file: give it the name a streamed file has
        os.replace(records[0], final)
        files = [final if f == records[0] else f for f in files]
    return files


def main(argv=None, client_class=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--date", nargs="+", required=True, metavar="YYYY-MM-DD", help="Eastern trading day(s)")
    p.add_argument("--symbols", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--yes", action="store_true", help="buy; without it only the quote is printed")
    p.add_argument("--max-usd", type=float, default=None)
    p.add_argument("--mode", choices=["auto", "stream", "batch"], default="auto")
    p.add_argument("--wait-min", type=float, default=180.0, help="how long to wait for a batch job")
    p.add_argument("--symbology-only", action="store_true")
    a = p.parse_args(argv)

    import importlib.util
    from lobzip import data
    from lobzip.scale import dbn
    spec = importlib.util.spec_from_file_location("dbn13_convert", HERE / "convert.py")   # its --symbols reader
    convert = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(convert)
    read_symbols = convert.read_symbols

    if data.TEST_DATE in a.date:
        raise SystemExit(f"{data.TEST_DATE} is the TEST day. A second copy of it is not bought.")
    for d in a.date:
        dt.date.fromisoformat(d)
    symbols = read_symbols(a.symbols)
    if symbols != "ALL":
        symbols = [s.upper() for s in symbols]
        if len(symbols) > SYMBOL_LIMIT and not a.symbology_only:
            raise SystemExit(f"{len(symbols):,} symbols: the vendor takes at most {SYMBOL_LIMIT:,} per request. "
                             "Use --symbols ALL, or a smaller list.")
    key = os.environ.get(KEY_VAR, "")
    if len(key.strip()) < 8:
        raise SystemExit(f"set the environment variable {KEY_VAR} to your key first (it is read from there only)")
    if client_class is None:
        import databento
        client_class = databento.Historical
    client = call(key, "the client's start", client_class, key=key)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    label = what_label(symbols)

    if a.symbology_only:
        for d in a.date:
            resolve(client, key, d, symbols, out, required=True)
        return 0

    plans = []
    for d in a.date:
        lo, hi = dbn.day_window(d)
        request = {"dataset": DATASET, "start": utc_iso(lo), "end": utc_iso(hi), "schema": SCHEMA,
                   "symbols": "ALL_SYMBOLS" if symbols == "ALL" else symbols, "stype_in": "raw_symbol"}
        final = out / f"xnas-itch-{d}-{label}.mbo.dbn.zst"
        job_file = out / f"job_{d}_{label}.json"
        if final.exists():
            raise SystemExit(f"{final} is already there: not buying {d} again. Move it away if you mean to.")
        plans.append({"date": d, "request": request, "final": final, "job_file": job_file})

    try:                                                  # free, best effort: what can be asked for, and whether the
        rng = client.metadata.get_dataset_range(dataset=DATASET)             # vendor marks a day as degraded
        print(f"available range of {DATASET}: {rng.get('start')} to {rng.get('end')}")
        for d in a.date:
            cond = client.metadata.get_dataset_condition(dataset=DATASET, start_date=d, end_date=d)
            print(f"condition of {d} according to the vendor: {[c.get('condition') for c in cond]}")
    except Exception:                                     # noqa: BLE001
        pass
    total = 0.0
    for plan in plans:                                    # the quote: free calls
        request = plan["request"]
        plan["usd"] = float(call(key, "metadata.get_cost", client.metadata.get_cost, **request))
        try:
            plan["bytes"] = int(client.metadata.get_billable_size(**request))
            plan["records"] = int(client.metadata.get_record_count(**request))
        except Exception:                                 # noqa: BLE001  (the dollar figure is the quote)
            plan["bytes"] = plan["records"] = None
        size = "size unknown" if plan["bytes"] is None else f"{plan['bytes'] / 1e9:.3f} GB billable, {plan['records']:,} records"
        resumed = " [a job for it is already saved: continuing costs nothing more]" if plan["job_file"].exists() else ""
        print(f"QUOTE {plan['date']} {label} {request['start']} to {request['end']} UTC: ${plan['usd']:.2f} ({size}){resumed}")
        total += 0.0 if plan["job_file"].exists() else plan["usd"]
    print(f"QUOTE total for {len(plans)} day(s): ${total:.2f} (the vendor's own figure, in US dollars)")
    if not a.yes:
        print("nothing was bought. Run the same command with --yes to buy.")
        return 2
    if a.max_usd is not None and total > a.max_usd:
        print(f"nothing was bought: the quote ${total:.2f} is above --max-usd {a.max_usd:.2f}")
        return 3

    for plan in plans:
        d, request = plan["date"], plan["request"]
        resolve(client, key, d, symbols, out, required=symbols != "ALL")
        batch = a.mode == "batch" or (a.mode == "auto" and (symbols == "ALL" or (plan["bytes"] or 0) > BATCH_ABOVE_BYTES))
        t0 = time.time()
        if batch:
            files = buy_batch(client, key, request, plan["job_file"], out, a.wait_min, plan["final"])
        else:
            files = buy_stream(client, key, request, plan["final"])
        write_json(out / f"fetch_{d}_{label}.json", {
            "date": d, "request": request, "mode": "batch" if batch else "stream", "quote_usd": plan["usd"],
            "quote_billable_bytes": plan["bytes"], "quote_records": plan["records"],
            "files": [{"name": str(f.relative_to(out)) if f.is_relative_to(out) else str(f),
                       "bytes": f.stat().st_size if f.exists() else None} for f in files],
            "seconds": round(time.time() - t0, 1), "fetched_at_utc": utc_iso(int(time.time()) * 10**9)})
        print(f"{d}: {len(files)} file(s) in {time.time() - t0:.0f} s: " + ", ".join(str(f) for f in files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
