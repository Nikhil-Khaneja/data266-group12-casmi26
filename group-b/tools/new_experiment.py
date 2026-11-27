"""Start a new experiment in your folder: creates configs/<ID>.json and reports/<ID>.md from the templates.

    python3 tools/new_experiment.py <name> <EXP-ID> "<one-line idea>"
    python3 tools/new_experiment.py shibin SB-01 "rule-based fragmentation score"

Never overwrites an existing file. Then fill section 1 of the report (pre-registration) BEFORE you run anything.
"""
import datetime
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIX = {"nikhil": "NK", "shibin": "SB", "saket": "SK", "manjot": "MK"}

if len(sys.argv) < 3:
    sys.exit(__doc__)
name, exp = sys.argv[1].lower(), sys.argv[2].upper()
idea = sys.argv[3] if len(sys.argv) > 3 else ""
if name not in PREFIX:
    sys.exit(f"unknown member {name!r}; one of {', '.join(PREFIX)}")
if not re.fullmatch(PREFIX[name] + r"-\d{2}[a-z0-9-]*", exp, flags=re.I):
    sys.exit(f"experiment ID for {name} must look like {PREFIX[name]}-01 (got {exp})")

member = os.path.join(ROOT, "members", name)
today = datetime.date.today().isoformat()
cfg_p = os.path.join(member, "configs", exp + ".json")
rep_p = os.path.join(member, "reports", exp + ".md")
for p in (cfg_p, rep_p):
    if os.path.exists(p):
        sys.exit(f"{os.path.relpath(p, ROOT)} already exists; not overwriting")

cfg = json.load(open(os.path.join(ROOT, "members", "_template", "configs", "_EXAMPLE.json")))
cfg.update({"experiment_id": exp, "owner": name, "created": today, "idea": idea})
os.makedirs(os.path.dirname(cfg_p), exist_ok=True)
json.dump(cfg, open(cfg_p, "w"), indent=2)
open(cfg_p, "a").write("\n")

rep = open(os.path.join(ROOT, "members", "_template", "reports", "_TEMPLATE.md")).read()
rep = rep.replace("<EXP-ID>", exp).replace("<name>", name.capitalize()).replace("<YYYY-MM-DD>", today).replace("<idea>", idea or "<idea>")
os.makedirs(os.path.dirname(rep_p), exist_ok=True)
open(rep_p, "w").write(rep)

print("created", os.path.relpath(cfg_p, ROOT))
print("created", os.path.relpath(rep_p, ROOT))
print("next: fill section 1 (pre-registration) of the report, then add a row to docs/experiment_log.md")
