"""The engine's atom pool: what the L3 template ladder puts in front of Houdini.

For each predicate the pool holds, in this order (duplicates by key are dropped):
  * the negated bad condition ("L0": what the safety clauses say must not happen),
  * bounds  v_i (<=|>=|=) c  against the problem's own constants (and c+-1),
  * all pairs  v_i - v_j (<=|>=|=) 0,
  * octagons  v_i +- v_j (<=|>=|=) c,  scalings  v_i = k*v_j,  congruences  v_i mod k = r  (k = 2..5),
  * three-variable relations  a*v_i + b*v_j + c*v_k (<=|>=|=) d  with |a|,|b|,|c| <= 3, kept up to a cap.
"""
import itertools
import re

import z3

from .atoms import Atom, lin, modc, placeholders
from .chc import SAFETY

_UNINTERP = z3.Z3_OP_UNINTERPRETED

MOD_BASES_SPEC = (2, 3, 4, 5)
MAX_ATOMS = 3000          # total cap on the three-variable family, split evenly over the predicates


# ---------------------------------------------------------------------------
# reading facts out of the problem text
# ---------------------------------------------------------------------------

def problem_facts(src):
    lits = {0, 1}
    for tok in re.findall(r"(?<![\w.])-?\d+", src):
        v = int(tok)
        if abs(v) <= 10 ** 6:
            lits.add(v)
    coeffs = set()
    for tok in re.findall(r"\(\*\s+(?:\(-\s*(\d+)\s*\)|(-?\d+))", src):
        v = -int(tok[0]) if tok[0] else int(tok[1])
        coeffs.add(v)
    return sorted(lits), sorted(coeffs)


def _consts_free(expr, allowed):
    """True when every uninterpreted constant in `expr` is one of `allowed`."""
    stack = [expr]
    while stack:
        e = stack.pop()
        if not z3.is_app(e):
            return False
        d = e.decl()
        if d.kind() == _UNINTERP:
            if d.name() not in allowed:
                return False
        stack.extend(e.children())
    return True


def _eq_defs(constraint):
    """{var name: term} from top-level equalities, for eliminating clause-local temporaries."""
    out = {}
    work = [constraint]
    while work:
        e = work.pop()
        if z3.is_and(e):
            work.extend(e.children())
        elif z3.is_eq(e) and e.arg(0).sort() == z3.IntSort():
            for a, b in ((e.arg(0), e.arg(1)), (e.arg(1), e.arg(0))):
                if z3.is_const(a) and a.decl().kind() == _UNINTERP and a.decl().name() not in out:
                    out[a.decl().name()] = b
    return out


def _translate(expr, vmap, arity, eqdefs, rounds=4):
    """`expr` re-expressed over the placeholders of a predicate, or None if impossible.

    `vmap` maps clause variable name -> parameter position. Variables outside it are eliminated
    by substituting the clause's own equalities, which is what turns a guard written on a
    post-state temporary into a guard on the pre-state parameters.
    """
    ph = placeholders(arity)
    cur = expr
    for _ in range(rounds):
        if _consts_free(cur, set(vmap)):
            break
        subs = [(z3.Int(n), t) for n, t in eqdefs.items() if n not in vmap]
        if not subs:
            return None
        nxt = z3.substitute(cur, *subs)
        if nxt.eq(cur):
            return None
        cur = nxt
    if not _consts_free(cur, set(vmap)):
        return None
    return z3.substitute(cur, *[(z3.Int(n), ph[i]) for n, i in vmap.items()])


def _arg_map(app):
    """{var name: position} when a predicate application's arguments are distinct variables."""
    vmap = {}
    for i, a in enumerate(app.args):
        if not (z3.is_const(a) and a.decl().kind() == _UNINTERP):
            return None
        n = a.decl().name()
        if n in vmap:
            return None
        vmap[n] = i
    return vmap


def _split_and(expr):
    out, work = [], [expr]
    while work:
        e = work.pop()
        if z3.is_and(e):
            work.extend(reversed(e.children()))
        else:
            out.append(e)
    return out


def l0_atoms(system):
    """The negated bad condition, per predicate a safety clause mentions."""
    out = {p: [] for p in system.predicates}
    for cl in system.clauses_of(SAFETY):
        eqdefs = _eq_defs(cl.constraint)
        for app in cl.body_preds:
            vmap = _arg_map(app)
            if vmap is None:
                continue
            n = system.arity(app.name)
            neg = z3.simplify(z3.Not(cl.constraint))
            for part in _split_and(neg):
                t = _translate(part, vmap, n, eqdefs)
                if t is None or z3.is_true(t):
                    continue
                out[app.name].append(Atom(("l0", str(t)), t, "safety-neg", (0, 0, 0, 1, 0)))
    return out


# ---------------------------------------------------------------------------
# the pool
# ---------------------------------------------------------------------------

def _add(pool, seen, atom):
    if atom is None or atom.key in seen:
        return
    seen.add(atom.key)
    pool.append(atom)


def build_pool(system, pred, lits, coeffs, l0, cap=MAX_ATOMS):
    """The L3 atom pool of one predicate. Returns (kept, enumerated): `enumerated` counts the atoms
    before the cap on the three-variable family cut anything."""
    n = system.arity(pred)
    pool, seen = [], set()
    for a in l0.get(pred, []):
        _add(pool, seen, a)

    c1 = sorted({0} | {c + d for c in lits for d in (-1, 0, 1) if abs(c + d) <= 10 ** 6})

    # --- bounds against problem constants, and all variable-pair comparisons
    for i in range(n):
        for c in c1:
            for op in ("<=", ">=", "="):
                v = [0] * n
                v[i] = 1
                _add(pool, seen, lin(v, op, c, "bound"))
    for i, j in itertools.combinations(range(n), 2):
        for op in ("<=", ">=", "="):
            v = [0] * n
            v[i], v[j] = 1, -1
            _add(pool, seen, lin(v, op, 0, "pair"))

    # --- octagons, scalings, congruences
    c2 = sorted(set(c1) | {0, 1, -1})
    for i, j in itertools.combinations(range(n), 2):
        for sign in (1, -1):
            for c in c2:
                for op in ("<=", ">=", "="):
                    v = [0] * n
                    v[i], v[j] = 1, sign
                    _add(pool, seen, lin(v, op, c, "octagon"))
    kset = sorted({2, 3, 4, 5, -1, -2} | {c for c in coeffs if abs(c) <= 32}
                  | {c for c in lits if 2 <= abs(c) <= 32})
    small = (-2, -1, 0, 1, 2)
    for i, j in itertools.permutations(range(n), 2):
        for k in kset:
            v = [0] * n
            v[i], v[j] = 1, -k
            for c in small:
                _add(pool, seen, lin(v, "=", c, "scaling"))
            _add(pool, seen, lin(v, "<=", 0, "scaling-ineq"))
            _add(pool, seen, lin(v, ">=", 0, "scaling-ineq"))
    for i in range(n):
        for k in MOD_BASES_SPEC:
            for r in range(k):
                _add(pool, seen, modc(i, k, r, n))

    # --- three-variable relations.  Enumerate all of them, count them, then keep by a
    #     dedicated cap ordering: |const| in {0,1} first, then small coefficients, then
    #     equalities.  That ordering is what makes the cap safe -- the |coeff| <= 2,
    #     const in {0,+-1} sublattice, which is where every three-term conjunct of the 30
    #     reference invariants lives, is always kept in full, and the assertion below is what
    #     enforces it.  `cap` bounds only this family, and it is the L3 budget, not the total.
    enumerated = len(pool)
    tri, tri_seen = [], set()
    nz3 = [c for c in range(-3, 4) if c]
    for pos in itertools.combinations(range(n), 3):
        for vals in itertools.product(nz3, repeat=3):
            v = [0] * n
            for p_, val in zip(pos, vals):
                v[p_] = val
            for c in c2:
                for op in ("<=", ">=", "="):
                    a = lin(v, op, c, "linear3")
                    if a is None or a.key in seen or a.key in tri_seen:
                        continue
                    tri_seen.add(a.key)
                    tri.append(a)
    enumerated += len(tri)

    def is_core(a):
        _, cf, _op, cc = a.key
        return max(abs(x) for x in cf) <= 2 and cc in (0, 1, -1)

    def cap_key(a):
        _, cf, op, cc = a.key
        return (0 if cc in (0, 1, -1) else 1, max(abs(x) for x in cf),
                0 if op == "=" else 1, abs(cc))

    tri.sort(key=cap_key)
    core = sum(1 for a in tri if is_core(a))
    keep = tri[:max(cap, core)]
    kept = {a.key for a in keep}
    for a in tri:
        if is_core(a):
            assert a.key in kept, f"L3 cap dropped a core atom: {a.key}"
    for a in keep:
        _add(pool, seen, a)
    return pool, enumerated


def pools_for(system, lits, coeffs, l0, cap=MAX_ATOMS):
    """Per-predicate L3 pools {pred: [Atom]}. `cap` is a budget for the whole system, split evenly
    across predicates: a five-predicate chain must not cost five times the Z3 work of a loop."""
    cap = max(1, cap // max(1, len(system.predicates)))
    return {p: build_pool(system, p, lits, coeffs, l0, cap=cap)[0] for p in system.predicates}
