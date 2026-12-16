"""Replay: score stored model samples with the release pipeline.

For each row of a gens file ({"pool", "stem", "path", "samples"}) and each sample: parse the atoms,
run Houdini over the L3 pool plus those atoms, verify with the checker. Output rows have the shape of
the stored score files:
    {"pool", "stem", "status": "ok", "closes": [...], "bad_lines": [...], "n_atoms": [...]}
plus "unfinished": [...] (samples where Houdini ran out of time or Z3 said unknown).
If the engine alone already closes the problem (or never finishes), status is "context-changed"
and there are no closes, as in the stored scores.

    python -m chc_proposer.harness.replay GENS.jsonl OUT.jsonl [--prefix-map OLD NEW] [--procs 4] [--limit N]
"""
import argparse
import json
import sys
from multiprocessing import Pool

from .. import atoms, solve


def map_path(path, old, new):
    """Replace the leading `old` of a stored absolute path by `new` (stored prompt rows hold the absolute paths of the machine that wrote them)."""
    return new + path[len(old):] if old and path.startswith(old) else path


def score_row(item):
    """Score one gens row (a tuple (row, src_path, budget)); returns the output row."""
    row, src_path, budget = item
    try:
        src = open(src_path).read()
        ctx = solve.engine_context(src, budget)
        if ctx.ok is not False:
            return {"pool": row["pool"], "stem": row["stem"], "status": "context-changed", "closes": []}
        closes, bad, natoms, unfinished = [], [], [], []
        for text in row["samples"]:
            extra, b = atoms.parse_atoms(text, ctx.system)
            bad.append(b)
            natoms.append(sum(len(v) for v in extra.values()))
            out = solve.close_with(src, ctx, extra, budget) if natoms[-1] else solve.Outcome(False, None, False)
            closes.append(out.closed)
            unfinished.append(out.unfinished)
        return {"pool": row["pool"], "stem": row["stem"], "status": "ok", "closes": closes,
                "bad_lines": bad, "n_atoms": natoms, "unfinished": unfinished}
    except Exception as ex:  # noqa: BLE001  one bad problem must not stop the replay
        return {"pool": row["pool"], "stem": row["stem"],
                "status": f"error {type(ex).__name__}: {str(ex)[:100]}", "closes": []}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gens")
    ap.add_argument("out")
    ap.add_argument("--prefix-map", nargs=2, metavar=("OLD", "NEW"), default=("", ""))
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--budget", type=float, default=solve.BUDGET)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.gens)]
    if a.limit:
        rows = rows[:a.limit]
    items = [(r, map_path(r["path"], *a.prefix_map), a.budget) for r in rows]
    with open(a.out, "w") as fh, Pool(a.procs) as p:
        for r in p.imap_unordered(score_row, items):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{r['stem'][-50:]:<50} closes {sum(r['closes'])}/{len(r['closes'])}", file=sys.stderr)


if __name__ == "__main__":
    main()
