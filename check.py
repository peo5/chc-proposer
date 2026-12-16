"""Checker: is a candidate invariant really inductive and safe? (the project's single source of truth)

Every predicate must be given a define-fun, so each clause reduces to a ground LIA query that
Z3 answers in milliseconds:  body(candidate) /\ not head(candidate)  is unsat for every clause.
The system is parsed twice: once with (declare-fun) kept so the clause shape (INIT / CONSECUTION /
SAFETY) is readable, once with the candidate substituted so the clause is checkable.
Clause i corresponds across both parses. A violated clause comes back with a concrete witness.
"""
import time

import z3

from .chc import _peel, strip_directives

KIND_HELP = {
    "INIT": ("too strong", "it excludes a state the program can actually start in"),
    "CONSECUTION": ("not inductive", "one step of the loop leaves the invariant"),
    "SAFETY": ("too weak", "it admits a state that violates the property"),
}


def _predicates(expr, acc=None):
    """Uninterpreted Bool-sorted applications, i.e. the CHC predicates."""
    acc = set() if acc is None else acc
    if z3.is_app(expr):
        decl = expr.decl()
        if decl.kind() == z3.Z3_OP_UNINTERPRETED and decl.range() == z3.BoolSort():
            acc.add(decl.name())
        for child in expr.children():
            _predicates(child, acc)
    return acc


def declared_predicates(system_src):
    """Names of every predicate the system declares; a candidate must define all of them."""
    names = set()
    for line in system_src.split("\n"):
        s = line.strip()
        if s.startswith("(declare-fun"):
            tok = s[len("(declare-fun"):].strip().split()[0]
            names.add(tok.strip("|"))
    return names


def _witness_value(v):
    if z3.is_bool(v):
        return bool(z3.is_true(v))
    try:
        return v.as_long()
    except AttributeError:
        return str(v)


def check(system_src, candidate_defs, timeout_ms=5000):
    """Check a candidate clause by clause.

    Returns {"verified": bool, "clauses": [...], "elapsed_ms": float}, or
    {"error": str} if the candidate is unusable (bad syntax, missing definitions).
    """
    required = declared_predicates(system_src)
    # A model can emit a bare "(define-fun" with nothing after it. Splitting blindly raised
    # IndexError and took down the whole evaluation run; a malformed candidate must score
    # as unusable, never crash the harness.
    defined = set()
    for line in candidate_defs.split("\n"):
        stripped = line.strip()
        if not stripped.startswith("(define-fun"):
            continue
        rest = stripped[len("(define-fun"):].strip().split()
        if rest:
            defined.add(rest[0].strip("|"))
    missing = required - defined
    if missing:
        return {"error": f"candidate does not define: {', '.join(sorted(missing))}"}
    if "(declare-fun" in candidate_defs:
        # Would leave a predicate uninterpreted and hand the real work to Spacer.
        return {"error": "candidate must not contain (declare-fun)"}

    try:
        shape = z3.parse_smt2_string("(set-logic HORN)\n" + strip_directives(system_src, False))
        concrete = z3.parse_smt2_string(
            "(set-logic HORN)\n" + candidate_defs + "\n" + strip_directives(system_src, True)
        )
    except z3.Z3Exception as exc:
        return {"error": f"parse failure: {exc}"}

    if len(shape) != len(concrete):
        return {"error": "clause count mismatch between shape and concrete parse"}

    started = time.time()
    results = []
    for i in range(len(shape)):
        s_ante, s_cons, _ = _peel(shape[i])
        body_preds, head_preds = _predicates(s_ante), _predicates(s_cons)
        if z3.is_false(s_cons):
            kind = "SAFETY"
        elif not body_preds:
            kind = "INIT"
        else:
            kind = "CONSECUTION"

        c_ante, c_cons, consts = _peel(concrete[i])
        solver = z3.Solver()
        solver.set("timeout", timeout_ms)
        solver.add(c_ante, z3.Not(c_cons))
        verdict = solver.check()

        entry = {
            "index": i,
            "kind": kind,
            "predicates": sorted(head_preds or body_preds),
            "status": "violated" if verdict == z3.sat else "ok" if verdict == z3.unsat else "unknown",
        }
        if verdict == z3.sat:
            model = solver.model()
            # Bool-sorted clause variables (e.g. CHC_COMP_UNUSED) have no .as_long(); render them as
            # True/False instead of raising. This is the failure-reporting path only: the verdict
            # above is unaffected.
            entry["witness"] = {c.decl().name(): _witness_value(model.eval(c, model_completion=True))
                                for c in consts}
        results.append(entry)

    return {
        "verified": all(r["status"] == "ok" for r in results),
        "clauses": results,
        "elapsed_ms": (time.time() - started) * 1000,
    }


def render_feedback(result):
    """Turn a failed check into the natural-language block fed back to the model."""
    if "error" in result:
        return f"Your answer could not be checked: {result['error']}"
    if result["verified"]:
        return "Verified."

    lines = ["Z3 rejected this invariant. Concrete counterexamples:", ""]
    for r in result["clauses"]:
        if r["status"] != "violated":
            continue
        verdict, why = KIND_HELP[r["kind"]]
        witness = ", ".join(f"{k}={v}" for k, v in sorted(r["witness"].items()))
        lines.append(f"- {', '.join(r['predicates'])} is {verdict}: {why}.")
        lines.append(f"  Counterexample: {witness}")
    return "\n".join(lines)
