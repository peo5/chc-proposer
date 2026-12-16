"""Houdini: the greatest inductive subset of an atom pool, then the safety check.

Every atom starts "live". For each INIT and CONSECUTION clause we ask Z3 for a state that satisfies
the clause body (with the live atoms of the body predicates) but violates the head's live atoms; every
live atom of the head that this state falsifies is deleted, and we ask again until Z3 says unsat.
Rounds repeat over all clauses until nothing is deleted. What is left is inductive by construction;
the safety clauses are then checked against it.
"""
import time

import z3

from .chc import CONSECUTION, INIT, SAFETY, formal_params


def conj(atoms, args):
    """The conjunction of `atoms` instantiated at the application arguments `args`."""
    if not atoms:
        return z3.BoolVal(True)
    return z3.And(*[a.at(args) for a in atoms])

class Run:
    """Counters for one Houdini run."""

    def __init__(self):
        self.rounds = 0
        self.queries = 0
        self.unknown = 0
        self.per_atom_fallbacks = 0
        self.timed_out = False



def _drop_falsified(clause, live, timeout_ms, stat):
    """Repeatedly ask one clause for a counterexample and delete every atom it falsifies.

    Returns the number of atoms deleted, or None if the clause could not be decided.
    """
    head = clause.head_pred
    hname = head.name
    deleted = 0
    while live[hname]:
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(clause.constraint)
        for b in clause.body_preds:
            s.add(conj(live[b.name], b.args))
        s.add(z3.Not(conj(live[hname], head.args)))
        r = s.check()
        stat.queries += 1
        if r == z3.unsat:
            return deleted
        if r == z3.unknown:
            stat.unknown += 1
            n = _per_atom(clause, live, timeout_ms, stat)
            if n is None:
                return None
            return deleted + n
        m = s.model()
        bad = []
        for a in live[hname]:
            try:
                if not z3.is_true(m.eval(a.at(head.args), model_completion=True)):
                    bad.append(a)
            except z3.Z3Exception:
                bad.append(a)
        if not bad:
            n = _per_atom(clause, live, timeout_ms, stat)
            if n is None:
                return None
            return deleted + n
        bset = {id(a) for a in bad}
        live[hname] = [a for a in live[hname] if id(a) not in bset]
        deleted += len(bad)
    return deleted


def _per_atom(clause, live, timeout_ms, stat):
    """Fallback: one query per head atom. Sound where the batched query returned unknown."""
    stat.per_atom_fallbacks += 1
    head = clause.head_pred
    hname = head.name
    ante = [clause.constraint] + [conj(live[b.name], b.args) for b in clause.body_preds]
    keep, deleted = [], 0
    for a in live[hname]:
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(*ante)
        s.add(z3.Not(a.at(head.args)))
        r = s.check()
        stat.queries += 1
        if r == z3.unsat:
            keep.append(a)
        elif r == z3.sat:
            deleted += 1
        else:
            return None
    live[hname] = keep
    return deleted


def houdini(system, pool, timeout_ms=5000, deadline=None, max_rounds=200):
    """Greatest inductive subset of `pool` ({pred: [Atom]}), then the safety check.

    Returns (ok, live, stat). ok is True when the surviving atoms also exclude every bad state,
    False when they do not (the engine's fixpoint is too weak), and None when Z3 answered unknown
    or the deadline / round limit was hit (`stat.timed_out` tells the last two apart from unknown).
    `live` is the surviving {pred: [Atom]}."""
    live = {p: list(pool.get(p, [])) for p in system.predicates}
    stat = Run()
    order = ([c for c in system.clauses if c.kind == INIT]
             + [c for c in system.clauses if c.kind == CONSECUTION])
    while stat.rounds < max_rounds:
        stat.rounds += 1
        removed = 0
        for cl in order:
            if not live.get(cl.head_pred.name):
                continue
            n = _drop_falsified(cl, live, timeout_ms, stat)
            if n is None:
                return None, live, stat
            removed += n
            if deadline and time.time() > deadline:
                stat.timed_out = True
                return None, live, stat
        if removed == 0:
            break
    else:
        stat.timed_out = True
        return None, live, stat

    for cl in system.clauses_of(SAFETY):
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(cl.constraint)
        for b in cl.body_preds:
            s.add(conj(live[b.name], b.args))
        r = s.check()
        stat.queries += 1
        if r == z3.unknown:
            return None, live, stat
        if r == z3.sat:
            return False, live, stat
    return True, live, stat


def render(system, live):
    """The live atoms as SMT-LIB define-funs over A, B, C, ... (what `check` consumes)."""
    parts = []
    for p in system.predicates:
        params = formal_params(system.arity(p))
        atoms = sorted(live.get(p, []), key=lambda a: a.prio)
        bodies = [a.smt(params) for a in atoms]
        body = ("true" if not bodies else bodies[0] if len(bodies) == 1
                else "(and " + " ".join(bodies) + ")")
        args = " ".join(f"({v} Int)" for v in params)
        parts.append(f"(define-fun |{p}| ({args}) Bool {body})")
    return "\n".join(parts)
