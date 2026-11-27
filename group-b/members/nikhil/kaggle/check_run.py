"""Check the output of a finished Kaggle notebook run. READ-ONLY: downloads output, never pushes or submits.

    uv run --with rdkit --with pyarrow python -I members/nikhil/kaggle/check_run.py khanejanikhil/casmi26-nk03-infer <outdir> data/raw/test.parquet
    ... check_run.py --local <dir with submission.csv, nk03_mode.txt, nk03_status.json, *.log> data/raw/test.parquet   (no download)

Steps: (1) `kaggle kernels output <slug> -p <outdir>` (the CLI reads its own token; this script never touches it);
(2) nk03_mode.txt must be 'full' (anything else: loud FAIL); (3) aggregates from nk03_status.json (no SMILES, no ids);
(4) validate_strict.py --full on submission.csv against the test.parquet given; (5) per-stage times from the run log.
Exit code 0 only if the mode is 'full' (for NK-05: library status 'ok' too; 'library_failed' and 'train_only_pool' FAIL) and validate_strict reports 0 problems. <outdir> must be a new or empty folder.
"""
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
if args and args[0] == "--local":
    out, test = os.path.abspath(args[1]), args[2]
else:
    slug, out, test = args[0], os.path.abspath(args[1]), args[2]
    os.makedirs(out, exist_ok=True)
    r = subprocess.run(["kaggle", "kernels", "output", slug, "-p", out], capture_output=True, text=True)
    print("kaggle kernels output exit code", r.returncode)
    if r.returncode:
        print(r.stderr[-500:].replace("\n", " | "))
        sys.exit(2)
ok = True


def fail(msg):
    global ok
    ok = False
    print("FAIL:", msg)


def find(pat):
    h = sorted(glob.glob(os.path.join(out, "**", pat), recursive=True))
    return h[0] if h else None


mp = find("nk03_mode.txt")
mode = open(mp).read().strip() if mp else None
print("mode marker:", mode)
if mode == "library_failed":
    fail("mode is 'library_failed': the NK-05 library step failed, this is the NK-04b-only result: NOT a valid NK-05 submission run")
elif mode == "train_only_pool":
    fail("mode is 'train_only_pool': the COCONUT pool was not used: NOT a valid submission run")
elif mode != "full":
    fail("mode is %r, only 'full' is a complete result (marker values: full | library_failed | train_only_pool | error)" % mode)

sp = find("nk03_status.json")
if sp:
    st = json.load(open(sp))
    keys = ["mode", "model_kind", "rdkit_installed", "python", "models", "train_pool", "external_n", "external_keys_rdkit", "external_keys_used",
            "key_check_n", "key_check_differ", "key_check_match_rate", "merge_rule", "coconut_kept", "coconut_dropped", "pool_total", "w",
            "window_median", "window_max", "top25_share_external", "submission", "total_seconds",
            "library", "library_spectra", "library_molecules", "library_build_s", "library_search_s", "lib_B"]
    for k in keys:
        if k in st:
            print("  %-22s %s" % (k, st[k]))
    if "library" in st and st["library"] != "ok":  # NK-05 status only (NK-03 status has no 'library' key)
        fail("library status is %r (must be 'ok' for an NK-05 submission run)" % st["library"])
    if st.get("external_keys_used") != "stored":
        fail("external keys were not the stored ones: %s" % st.get("external_keys_used"))
else:
    fail("nk03_status.json missing")

sub = find("submission.csv")
if not sub:
    fail("submission.csv missing")
else:
    raw = open(sub, "rb").read()
    print("submission.csv: %d bytes, CR present: %s" % (len(raw), b"\r" in raw))
    v = subprocess.run([sys.executable, "-I", os.path.join(HERE, "validate_strict.py"), sub, test, "--full"], capture_output=True, text=True)
    print(v.stdout.strip() or v.stderr.strip()[-400:])
    if v.returncode or "problems: 0" not in v.stdout:
        fail("validate_strict --full did not report 0 problems (needs rdkit and pyarrow: use uv run --with rdkit --with pyarrow)")

lg = find("*.log")
if lg:
    print("per-stage times from", os.path.basename(lg))
    txt = open(lg, errors="replace").read()
    rows = []
    for m in re.finditer(r"\[\s*(\d+)s, peak RSS ([\d.]+) GB\] (stage: [^\n]{0,90}|KEY CHECK[^\n]{0,140}|MODE MARKER[^\n]*|WARNING[^\n]{0,140}|FATAL[^\n]{0,140})", txt):
        rows.append((int(m.group(1)), m.group(2), m.group(3)))
    prev = 0
    for t, rss, name in rows:
        print("  %6ds (+%5ds)  %4s GB  %s" % (t, t - prev, rss, name))
        prev = t
    if not rows:
        print("  no timed log lines found")
else:
    print("no .log file in the output (kaggle kernels output normally includes it); times only in nk03_status.json: total_seconds")
print("RESULT:", "OK" if ok else "FAIL")
sys.exit(0 if ok else 1)
