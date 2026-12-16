"""The language-model proposer: builds the prompt the model was trained on, samples k answers.

The prompt shows the problem, the engine's fixpoint (its atoms per predicate, written with the
per-problem argument names), and the checker's counterexample to that fixpoint. The model answers
with at most 8 lines `pred: (smt-lib atom)`; `chc_proposer.atoms.parse_atoms` reads them.

torch / transformers / peft are imported only when a model is actually loaded.
Sampling: temperature 0.8, top-p 0.95, up to 400 new tokens, k = 8, thinking off, 4-bit nf4 base.
"""
import hashlib
import re

import z3

from ..atoms import arg_names, placeholders
from ..check import render_feedback

MAX_SHOWN_PER_PRED = 30     # the invariant listing in the prompt is cut after this many atoms per predicate
MAX_VIOLATED_SHOWN = 3      # and the counterexample after this many violated clauses

INSTRUCTIONS = """You help a symbolic verifier find an inductive invariant for a constrained Horn clause (CHC) problem.
The verifier's best invariant (a conjunction of atoms per predicate) is too weak to prove safety.
Propose NEW candidate atoms that the verifier should add to its search pool. An atom is any boolean
formula over one predicate's arguments, named as in the 'Arguments' block (comparisons, linear or nonlinear terms, mod, and
also and/or combinations when a case split is needed). Write one atom per line, prefixed by the
predicate name, for example:
inv: (<= i n)
inv: (= (* 2 s) (- (* i i) i))
Propose at most 8 atoms and nothing else."""


def smt_named(atom, names):
    """The atom's SMT-LIB text with its placeholders replaced by the argument `names`."""
    sub = z3.substitute(atom.expr, *[(ph, z3.Int(v)) for ph, v in zip(placeholders(len(names)), names)])
    return " ".join(sub.sexpr().split())


def arguments_block(system):
    """'Arguments:' followed by one line `pred: (name1 name2 ...)` per predicate with arguments."""
    return "Arguments:\n" + "\n".join(f"{p}: ({' '.join(arg_names(system, p))})"
                                      for p in system.predicates if system.arity(p) > 0)


def render_live(system, live):
    """The engine's current invariant as lines `pred: atom` (`pred: true` if it has no atoms).
    The nullary error predicate is skipped: its role is stated in the feedback."""
    out = []
    for p in system.predicates:
        if system.arity(p) == 0:
            continue
        atoms = [smt_named(a, arg_names(system, p)) for a in live.get(p, [])]
        shown = atoms[:MAX_SHOWN_PER_PRED]
        if not atoms:
            out.append(f"{p}: true")
        for s in shown:
            out.append(f"{p}: {s}")
        if len(atoms) > len(shown):
            out.append(f"{p}: ... ({len(atoms) - len(shown)} more atoms)")
    return "\n".join(out)


def feedback_text(system, cex):
    """The checker's counterexample as prompt text: header plus at most 3 violated clauses.
    A violated clause of a nullary predicate (`fail`) is reworded as 'the error state is reachable'."""
    if cex is None:
        return ""
    fb = render_feedback(cex)
    for q in system.predicates:
        if system.arity(q) == 0:
            fb = re.sub(rf"- \|?{re.escape(q)}\|? is not inductive: [^\n]*",
                        f"- the error state `{q}` is reachable: a state the current invariant allows "
                        f"steps into it.", fb)
    return "\n".join(fb.split("\n")[:1 + 2 * MAX_VIOLATED_SHOWN])


def user_message(src, ctx):
    """The prompt text for one problem: instructions, problem, argument names, fixpoint, counterexample."""
    return (f"{INSTRUCTIONS}\n\nProblem:\n{src.strip()}\n\n{arguments_block(ctx.system)}\n\n"
            f"Verifier's current invariant:\n{render_live(ctx.system, ctx.live)}\n\n"
            f"Why it fails:\n{feedback_text(ctx.system, ctx.counterexample) or '(no counterexample available)'}"
            f"\n\nNew atoms:")


def chat_prompt(tokenizer, text):
    """Wrap the user text in the model's chat template, thinking off."""
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def problem_seed(seed, src):
    """A 32-bit sampling seed from the user's seed and the problem text."""
    return int.from_bytes(hashlib.sha1(f"{seed}\n{src}".encode()).digest()[:4], "big")


class LMProposer:
    """Qwen3-4B (nf4) with an optional LoRA adapter; `propose` returns k sampled answer texts."""

    def __init__(self, adapter=None, model="Qwen/Qwen3-4B", k=8, temperature=0.8, top_p=0.95,
                 max_new_tokens=400, chunk=2, device="cuda:0", seed=0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.torch, self.k, self.temperature, self.top_p = torch, k, temperature, top_p
        self.max_new_tokens, self.chunk, self.device, self.seed = max_new_tokens, chunk, device, seed
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model, device_map=device,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_use_double_quant=True,
                                                   bnb_4bit_compute_dtype=torch.bfloat16))
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def propose(self, src, ctx, name=None):
        """k samples of the model's answer for this problem and engine context. Samples are drawn
        `chunk` at a time (all k at once can run out of GPU memory on long prompts); on an
        out-of-memory error it falls back to one at a time, and gives up on that problem if that fails too.

        Sampling is seeded per problem, from `seed` and the problem text, so the samples for a problem do not
        depend on which problems ran before it. The same seed gives the same samples on the same GPU, library
        versions and chunk size; the out-of-memory fallback changes the chunk size and therefore the samples.
        (The thesis generations were not seeded; this seed does not reproduce them.)"""
        torch = self.torch
        from transformers import set_seed
        set_seed(problem_seed(self.seed, src))
        prompt = chat_prompt(self.tok, user_message(src, ctx))
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        n_prompt = ids["input_ids"].shape[1]
        texts, chunk = [], self.chunk
        while len(texts) < self.k:
            n = min(chunk, self.k - len(texts))
            try:
                with torch.no_grad():
                    g = self.model.generate(**ids, do_sample=True, temperature=self.temperature,
                                            top_p=self.top_p, max_new_tokens=self.max_new_tokens,
                                            num_return_sequences=n, pad_token_id=self.tok.eos_token_id)
                texts += [self.tok.decode(x[n_prompt:], skip_special_tokens=True) for x in g]
                del g
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if chunk == 1:
                    break
                chunk = 1
            torch.cuda.empty_cache()
        return texts
