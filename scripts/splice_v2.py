"""Build the v2 SDN-test hypotheses and per-clip counts (paper v2).

    python scripts/splice_v2.py [--redecode results/v2_redecode] [--systems zs_small ...]

For every system with re-decoded anti-phase clips (scripts/redecode_antiphase.py):
  1. archives the v1 files once, to results/v1/hyps_sdn_test/ and results/v1/per_clip/;
  2. replaces the hypotheses of the anti-phase clips in results/hyps_sdn_test/<system>.jsonl,
     keeping the other clips and the clip order exactly as in v1 (the bootstrap depends on order);
  3. rewrites results/per_clip/<system>__sdn_test.tsv with scripts/export_per_clip.py.
Then run `python scripts/reproduce_paper.py` (v2) and `python scripts/reproduce_paper.py --v1 --check`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
import export_per_clip as epc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--redecode", default=os.path.join(ROOT, "results", "v2_redecode"))
    ap.add_argument("--systems", nargs="*")
    a = ap.parse_args()
    hyp_dir = os.path.join(ROOT, "results", "hyps_sdn_test")
    pc_dir = os.path.join(ROOT, "results", "per_clip")
    v1_h = os.path.join(ROOT, "results", "v1", "hyps_sdn_test")
    v1_p = os.path.join(ROOT, "results", "v1", "per_clip")
    os.makedirs(v1_h, exist_ok=True)
    os.makedirs(v1_p, exist_ok=True)
    systems = a.systems or sorted(os.path.basename(p).split("__")[0]
                                  for p in glob.glob(os.path.join(a.redecode, "*__antiphase.jsonl")))
    for s in systems:
        new = {x["id"]: x for x in map(json.loads, open(os.path.join(a.redecode, f"{s}__antiphase.jsonl"), encoding="utf-8"))}
        hp, pp = os.path.join(hyp_dir, f"{s}.jsonl"), os.path.join(pc_dir, f"{s}__sdn_test.tsv")
        if not os.path.exists(os.path.join(v1_h, f"{s}.jsonl")):
            shutil.copy2(hp, os.path.join(v1_h, f"{s}.jsonl"))
        if os.path.exists(pp) and not os.path.exists(os.path.join(v1_p, f"{s}__sdn_test.tsv")):
            shutil.copy2(pp, os.path.join(v1_p, f"{s}__sdn_test.tsv"))
        old = [json.loads(l) for l in open(os.path.join(v1_h, f"{s}.jsonl"), encoding="utf-8")]
        ids = {x["id"] for x in old}
        assert set(new) <= ids, f"{s}: re-decoded ids not in v1 file"
        out, changed = [], 0
        for x in old:
            if x["id"] in new:
                assert new[x["id"]]["ref"] == x["ref"], f"{s} {x['id']}: reference differs"
                changed += new[x["id"]]["hyp"] != x["hyp"]
                x = dict(id=x["id"], ref=x["ref"], hyp=new[x["id"]]["hyp"])
            out.append(x)
        with open(hp, "w", encoding="utf-8", newline="\n") as f:
            for x in out:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        tmp = tempfile.mkdtemp()
        run = next((k for k, v in epc.SYSTEMS.items() if v == s), s)
        epc.SYSTEMS.setdefault(run, s)
        shutil.copy2(hp, os.path.join(tmp, f"hyps__{run}__sdn_test.jsonl"))
        epc.export(os.path.join(tmp, f"hyps__{run}__sdn_test.jsonl"), pc_dir)
        print(f"{s}: {len(new)} clips re-decoded, {changed} hypotheses changed, {len(out) - len(new)} kept")


if __name__ == "__main__":
    main()
