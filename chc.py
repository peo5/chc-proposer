"""CHC intermediate representation: parse, classify, and render.

A CHC system is a set of clauses  forall X. body(X) => head(X)  where body is a
conjunction of predicate applications and arithmetic constraints, and head is either a
predicate application or false. Clauses classify into three kinds, which is the
distinction the whole pipeline is built on :

    INIT         no predicate in the body   -> constrains where execution starts
    CONSECUTION  predicates in body and head -> the transition
    SAFETY       head is false               -> the property to prove
"""
import z3

DROP_PREFIXES = ("(check-sat", "(exit", "(set-logic")

INIT, CONSECUTION, SAFETY = "INIT", "CONSECUTION", "SAFETY"


class PredApp:
    """An application of a CHC predicate, e.g. inv1(E, F, A, C, B, D)."""

    __slots__ = ("name", "args")

    def __init__(self, name, args):
        self.name = name
        self.args = list(args)

    def __repr__(self):
        return f"{self.name}({', '.join(str(a) for a in self.args)})"


class Clause:
    __slots__ = ("index", "kind", "body_preds", "constraint", "head_pred", "variables")

    def __init__(self, index, kind, body_preds, constraint, head_pred, variables):
        self.index = index
        self.kind = kind
        self.body_preds = body_preds        # list[PredApp]
        self.constraint = constraint        # z3 BoolRef (the non-predicate part of the body)
        self.head_pred = head_pred          # PredApp or None (None == head is false)
        self.variables = variables          # list[z3 Const] bound by the forall

    def __repr__(self):
        return f"<Clause {self.index} {self.kind}>"


class System:
    """A parsed CHC system. Keeps the source text: the argument names are derived from it."""

    def __init__(self, source, name="<system>"):
        self.source = source
        self.name = name
        self.signatures = _parse_signatures(source)   # pred name -> arity
        self.clauses = _parse_clauses(source)

    @property
    def predicates(self):
        return list(self.signatures.keys())

    def arity(self, pred):
        return self.signatures[pred]

    def clauses_of(self, kind):
        return [c for c in self.clauses if c.kind == kind]


def strip_directives(text, drop_decls=False):
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith(DROP_PREFIXES):
            continue
        if drop_decls and s.startswith("(declare-fun"):
            continue
        out.append(line)
    return "\n".join(out)


def _parse_signatures(source):
    """Map predicate name -> arity, in declaration order."""
    sigs = {}
    for line in source.split("\n"):
        s = line.strip()
        if not s.startswith("(declare-fun"):
            continue
        rest = s[len("(declare-fun"):].strip()
        name = rest.split()[0].strip("|")
        args = rest[rest.index("(") + 1:rest.index(")")]
        sigs[name] = len(args.split())
    return sigs


def _peel(clause):
    """Strip the leading forall, returning (antecedent, consequent, free consts)."""
    if z3.is_quantifier(clause) and clause.is_forall():
        consts = [
            z3.Const(clause.var_name(j), clause.var_sort(j))
            for j in range(clause.num_vars())
        ]
        # de Bruijn indices count from the innermost binder, hence the reverse
        body = z3.substitute_vars(clause.body(), *reversed(consts))
    else:
        body, consts = clause, []
    if z3.is_implies(body):
        return body.arg(0), body.arg(1), consts
    return z3.BoolVal(True), body, consts


def _is_pred_app(expr, names=None):
    # names: the declared predicates. 2026-11-02 §97: a clause variable of sort Bool used as a bare conjunct (`J` in
    # `(and ... J (not K))`, common in vmt/Lustre encodings) is also an uninterpreted Bool constant; without the name check it
    # was taken for a nullary predicate and Houdini raised KeyError. Only inputs that crashed before parse differently.
    return (
        z3.is_app(expr)
        and expr.decl().kind() == z3.Z3_OP_UNINTERPRETED
        and expr.decl().range() == z3.BoolSort()
        and (names is None or expr.decl().name() in names)
    )


def _split_body(expr, preds, constraints, names=None):
    """Flatten an `and`-tree into predicate applications and arithmetic constraints."""
    if z3.is_and(expr):
        for child in expr.children():
            _split_body(child, preds, constraints, names)
    elif _is_pred_app(expr, names):
        preds.append(PredApp(expr.decl().name(), expr.children()))
    elif z3.is_true(expr):
        pass
    else:
        constraints.append(expr)


def _parse_clauses(source):
    parsed = z3.parse_smt2_string("(set-logic HORN)\n" + strip_directives(source))
    names = set(_parse_signatures(source))
    clauses = []
    for i, raw in enumerate(parsed):
        ante, cons, variables = _peel(raw)

        body_preds, constraints = [], []
        _split_body(ante, body_preds, constraints, names)
        constraint = z3.And(*constraints) if constraints else z3.BoolVal(True)

        if z3.is_false(cons):
            head_pred, kind = None, SAFETY
        else:
            if not _is_pred_app(cons, names):
                raise ValueError(f"clause {i}: head is neither false nor a predicate application")
            head_pred = PredApp(cons.decl().name(), cons.children())
            kind = INIT if not body_preds else CONSECUTION

        clauses.append(Clause(i, kind, body_preds, constraint, head_pred, variables))
    return clauses


def formal_params(arity):
    """The canonical parameter names a define-fun is written against: A, B, C, ..."""
    return ["ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i] for i in range(arity)]
