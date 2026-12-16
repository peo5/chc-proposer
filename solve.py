"""The solving pipeline: CHC file in, `sat` + certificate (or `unknown`) out.

    1. engine:    L3 pool -> Houdini. If the surviving atoms prove safety, we are done (no proposer).
    2. otherwise: Z3 gives a counterexample to the engine's fixpoint, the proposer is asked for new
                  atoms (k samples of text), each sample is parsed.
    3. per sample: Houdini over (L3 pool + the sample's atoms) -> checker. The first verified
                  invariant is the certificate. Nothing the proposer says is trusted: only the checker.

    python -m chc_proposer.solve FILE [--proposer none|file:PATH|lm:ADAPTER] [--budget 120] [--seed 0]
"""
import argparse
import os
import sys
import time

import z3

from . import atoms, check, houdini, pool
from .chc import System

BUDGET = 120.0        # seconds of wall clock per Houdini run
QUERY_MS = 5000       # Z3 timeout per query, in ms


class Context:
    """What the engine learned about a problem.

    system:   the parsed System
    pools:    {pred: [Atom]}, the L3 pool
    live:     {pred: [Atom]}, the surviving atoms (the engine's fixpoint)
    ok:       True  = fixpoint proves safety, False = too weak, None = Z3 unknown / out of time
    counterexample: when ok is False, the checker's result for the fixpoint (violated clauses
              with witnesses), with every nullary predicate (the error location) set to false
    """

    def __init__(self, system, pools, live, ok, timed_out, counterexample):
        self.system, self.pools, self.live, self.ok = system, pools, live, ok
        self.timed_out, self.counterexample = timed_out, counterexample


def render_goal(system, live):
    """houdini.render with every NULLARY predicate (the error location, e.g. `fail`) set to false,
    its intended meaning. Houdini's fixpoint leaves it `true`, which makes the only violated clause
    the uninformative `fail -> false`; forcing it false surfaces the clause that matters, with real
    variable values."""
    false_atom = atoms.Atom(("goal-false",), z3.BoolVal(False), "goal", (0, 0, 0, 0, 0))
    live2 = {p: (list(live.get(p, [])) if system.arity(p) else [false_atom]) for p in system.predicates}
    return houdini.render(system, live2)


def engine_context(src, budget=BUDGET):
    """Run the engine on the CHC text `src`: build the L3 pool, run Houdini, and (if the result is
    too weak) ask the checker for the violated clauses of the fixpoint."""
    system = System(src)
    lits, coeffs = pool.problem_facts(src)
    l0 = pool.l0_atoms(system)
    pools = pool.pools_for(system, lits, coeffs, l0, cap=pool.MAX_ATOMS)
    ok, live, stat = houdini.houdini(system, pools, timeout_ms=QUERY_MS, deadline=time.time() + budget)
    cex = check.check(src, render_goal(system, live)) if ok is False else None
    return Context(system, pools, live, ok, bool(getattr(stat, "timed_out", False)), cex)


class Outcome:
    """Result of trying one set of proposed atoms: closed (verified), certificate text, and
    unfinished (Houdini ran out of time or Z3 said unknown, so `closed=False` is not a refutation)."""

    def __init__(self, closed, certificate, unfinished):
        self.closed, self.certificate, self.unfinished = closed, certificate, unfinished


def close_with(src, ctx, extra, budget=BUDGET):
    """Houdini over the L3 pool plus `extra` ({pred: [Atom]}); closed only if the checker verifies
    the rendered invariant."""
    system = ctx.system
    aug = {p: list(ctx.pools.get(p, [])) + list(extra.get(p, [])) for p in system.predicates}
    ok, live, _ = houdini.houdini(system, aug, timeout_ms=QUERY_MS, deadline=time.time() + budget)
    if not ok:
        return Outcome(False, None, ok is None)
    cert = houdini.render(system, live)
    verified = bool(check.check(src, cert).get("verified"))
    return Outcome(verified, cert if verified else None, False)


class NoProposer:
    """Proposer protocol: `propose(src, ctx, name)` returns a list of answer texts, one per sample,
    each with lines like `inv: (<= i n)`. `name` is the problem's file name (the file proposer
    looks its samples up by it). This one proposes nothing."""

    def propose(self, src, ctx, name=None):
        return []


def solve(src, proposer=None, budget=BUDGET, name=None):
    """Run the whole pipeline on CHC text. Returns (verdict, certificate, note); verdict is
    "sat" (certificate verified by the checker) or "unknown"."""
    ctx = engine_context(src, budget)
    if ctx.ok is True:
        verified = check.check(src, houdini.render(ctx.system, ctx.live)).get("verified")
        if verified:
            return "sat", houdini.render(ctx.system, ctx.live), "engine"
        return "unknown", None, "engine fixpoint failed the checker"
    if ctx.ok is None:
        return "unknown", None, "engine unfinished"
    for i, text in enumerate((proposer or NoProposer()).propose(src, ctx, name)):
        extra, _bad = atoms.parse_atoms(text, ctx.system)
        if not any(extra.values()):
            continue
        out = close_with(src, ctx, extra, budget)
        if out.closed:
            return "sat", out.certificate, f"proposer sample {i}"
    return "unknown", None, "engine too weak; no sample closed it"


def make_proposer(spec, seed=0):
    """'none' | 'file:PATH' | 'lm:ADAPTER' -> a proposer object (`seed` is used only by the lm proposer)."""
    if spec == "none":
        return NoProposer()
    kind, _, arg = spec.partition(":")
    if kind == "file":
        from .proposers.file import FileProposer
        return FileProposer(arg)
    if kind == "lm":
        from .proposers.lm import LMProposer
        return LMProposer(arg or None, seed=seed)
    raise SystemExit(f"unknown proposer {spec!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--proposer", default="none")
    ap.add_argument("--budget", type=float, default=BUDGET)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed for the lm proposer")
    a = ap.parse_args()
    src = open(a.file).read()
    verdict, cert, note = solve(src, make_proposer(a.proposer, a.seed), a.budget, os.path.basename(a.file))
    print(verdict)
    if cert:
        print(cert)
    print(f"; {note}", file=sys.stderr)


if __name__ == "__main__":
    main()
