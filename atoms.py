"""Atoms: the candidate conjuncts the engine and the proposer put into the invariant.

An atom is a Z3 formula over *placeholders* `__v0, __v1, ...`, one per argument position of a
predicate. The same atom can then be instantiated at any application `inv(e1, e2, ...)` by
substituting the actual arguments for the placeholders.

This module also holds the per-problem argument names (what the language model sees and writes)
and the parser that turns model text ("inv: (<= i n)") back into atoms over placeholders.
"""
import hashlib
from math import gcd

import z3

MAX_ATOMS_OUT = 8        # at most this many atoms are asked for / shown as the answer

# ---------------------------------------------------------------------------
# placeholders: one Int const per predicate parameter position, named so that no
# clause variable (A, B, C, ...) can ever capture one.
# ---------------------------------------------------------------------------

_PH = {}


def placeholders(arity):
    """The list [__v0, ..., __v{arity-1}] of Z3 Int constants (cached)."""
    if arity not in _PH:
        _PH[arity] = [z3.Int(f"__v{i}") for i in range(arity)]
    return _PH[arity]


# ---------------------------------------------------------------------------
# atoms
# ---------------------------------------------------------------------------

class Atom:
    """One candidate conjunct, held as a z3 expression over the placeholders."""

    __slots__ = ("key", "expr", "family", "prio", "_smt")

    def __init__(self, key, expr, family, prio):
        self.key = key          # hashable identity: equal keys are the same atom
        self.expr = expr
        self.family = family    # where the atom came from (bound, pair, mod, proposed, ...)
        self.prio = prio        # sort key used when the invariant is printed
        self._smt = None

    def at(self, args):
        """The atom with the placeholders replaced by `args` (a list of Z3 terms)."""
        n = len(args)
        return z3.substitute(self.expr, *[(p, a) for p, a in zip(placeholders(n), args)])

    def smt(self, params):
        """SMT-LIB text of the atom written over the parameter names `params` (cached)."""
        if self._smt is None:
            sub = z3.substitute(
                self.expr, *[(p, z3.Int(v)) for p, v in zip(placeholders(len(params)), params)])
            self._smt = " ".join(sub.sexpr().split())
        return self._smt

    def __repr__(self):
        return f"<{self.family} {self.key}>"


def _norm(coeffs, op, const):
    """Divide by the gcd and make the first nonzero coefficient positive (flipping the operator)."""
    g = 0
    for c in coeffs:
        g = gcd(g, abs(c))
    if const:
        g = gcd(g, abs(const))
    if g > 1:
        coeffs = tuple(c // g for c in coeffs)
        const //= g
    first = next((c for c in coeffs if c), 0)
    if first < 0:
        coeffs = tuple(-c for c in coeffs)
        const = -const
        op = {"<=": ">=", ">=": "<=", "=": "="}[op]
    return coeffs, op, const


def lin(coeffs, op, const, family):
    """The linear atom  sum(coeffs[i] * v_i)  op  const,  op in {<=, >=, =}; None if all coeffs are 0."""
    coeffs, op, const = _norm(tuple(coeffs), op, const)
    ph = placeholders(len(coeffs))
    # a coefficient of +-1 is written as the bare variable, so the rendered SMT-LIB reads
    # `(<= (+ A (- B)) 0)` rather than `(<= (+ (* 1 A) (* (- 1) B)) 0)`
    terms = [ph[i] if c == 1 else -ph[i] if c == -1 else c * ph[i]
             for i, c in enumerate(coeffs) if c]
    if not terms:
        return None
    lhs = terms[0]
    for t in terms[1:]:
        lhs = lhs + t
    expr = lhs <= const if op == "<=" else lhs >= const if op == ">=" else lhs == const
    nz = sum(1 for c in coeffs if c)
    mx = max(abs(c) for c in coeffs)
    prio = (nz, 0 if op == "=" else 1, 0 if const in (0, 1, -1) else 1, mx, abs(const))
    return Atom(("lin", coeffs, op, const), expr, family, prio)


def modc(i, k, r, arity, family="mod"):
    """The congruence atom  v_i mod k = r."""
    ph = placeholders(arity)
    return Atom(("mod", i, k, r), ph[i] % k == r, family, (1, 0, 0, 1, k))


# ---------------------------------------------------------------------------
# argument names. The model sees each predicate's arguments under names derived from the problem
# text (e.g. `cnt`, `lo_a`), and writes atoms with them; the parser maps them back to positions.
# ---------------------------------------------------------------------------

_POOL = ([f"{w}{s}" for w in ["x", "y", "z", "i", "j", "k", "n", "m", "s", "t", "c", "a", "b", "cnt", "sum", "acc", "len",
                              "idx", "tmp", "lo", "hi", "u", "v", "w", "p", "q", "r", "d", "e", "f", "g", "h"]
          for s in ["", "1", "2", "3", "0", "_a", "_b"]])
_RESERVED = {"and", "or", "not", "ite", "mod", "div", "true", "false", "abs", "let", "distinct"}
_AN_CACHE = {}


def arg_names(system, p):
    """The argument names of predicate `p`: drawn from a fixed pool, seeded by problem text + predicate name."""
    n = system.arity(p)
    key = (hashlib.sha1(" ".join(system.source.split()).encode()).hexdigest(), p)
    if key not in _AN_CACHE:
        import random
        rng = random.Random(key[0] + "|" + p)          # deterministic: problem text + predicate name
        pool = [x for x in _POOL if x not in _RESERVED and x not in system.predicates]
        _AN_CACHE[key] = rng.sample(pool, n)
    return _AN_CACHE[key]


# ---------------------------------------------------------------------------
# parsing the proposer's text
# ---------------------------------------------------------------------------

def _split_line(line, preds_longest_first):
    """'<pred>: <atom>' -> (pred, atom). Predicate names may themselves contain ':' (e.g.
    `repeat$unknown:2`), so match the LONGEST known name, optionally |quoted|, then ':'."""
    s = line.strip()
    for p in preds_longest_first:
        for q in (f"|{p}|", p):
            if s.startswith(q):
                rest = s[len(q):].lstrip()
                if rest.startswith(":"):
                    return p, rest[1:].strip()
    return None, None


def parse_atoms(text, system):
    """Model text -> ({pred: [Atom]}, number of bad lines). Unparseable lines are counted, not fatal.

    Each line is parsed by asking Z3 to read `(assert <atom>)` with the argument names declared as
    Int constants; the names are then replaced by placeholders. At most 4 * MAX_ATOMS_OUT lines are read.
    """
    out, bad = {p: [] for p in system.predicates}, 0
    preds = sorted(system.predicates, key=len, reverse=True)
    for line in (text or "").split("\n")[:4 * MAX_ATOMS_OUT]:
        if not line.strip():
            continue
        p, t = _split_line(line, preds)
        if p is None or not t:
            bad += 1
            continue
        n = system.arity(p)
        formals = arg_names(system, p)
        ph = placeholders(n)
        decls = "".join(f"(declare-const {f} Int)\n" for f in formals)
        try:
            e = z3.parse_smt2_string(decls + f"(assert {t})")[0]
        except (z3.Z3Exception, IndexError):
            bad += 1
            continue
        expr = z3.substitute(e, *[(z3.Int(f), ph[i]) for i, f in enumerate(formals)])
        out[p].append(Atom(("prop", p, t), expr, "proposed", (0, 0, 0, 1, 0)))
    return out, bad
