"""uai compare <A> <B> "<question>": both models answer at once, shown side by side."""

import shutil
import textwrap
import threading
import time

from uai import fit, ollama, ui
from uai import models as models_mod

QUANT_ORDER = ["Q4_K_M", "Q3_K_M", "IQ3_M", "Q2_K"]
MIN_COL = 30
SEP = " | "


def add_arguments(p):
    p.add_argument("a", help="first model: list id/name or installed Ollama name")
    p.add_argument("b", help="second model")
    p.add_argument("question", nargs="+", help="the question both models answer")


# ------------------------------------------------------------------ model resolution

def _strip_command(query):
    q = (query or "").strip().strip('"').strip("'")
    for prefix in ("ollama run ", "ollama pull "):
        if q.lower().startswith(prefix):
            q = q[len(prefix):].strip()
    return q


def _quant_rank(name):
    tag = name.rsplit(":", 1)[-1].upper()
    return QUANT_ORDER.index(tag) if tag in QUANT_ORDER else len(QUANT_ORDER)


def resolve(query, models, local=None):
    """(local Ollama name or None, list Model or None) for a list id/name or an installed name."""
    q = _strip_command(query)
    local = ollama.list_local() if local is None else local
    name = ollama.local_name(q, local)
    if name:
        return name, None
    found = None
    if models:
        try:
            found = models_mod.find(q, models)
        except Exception:
            found = None
    if found is not None:
        repo = ollama.mattr(found, "hf_repo")
        refs = sorted(ollama.local_refs_for_repo(repo, local), key=_quant_rank) if repo else []
        if refs:
            return refs[0], found
        return None, found
    return None, None


def ensure_local(query, models, hw, assume_yes, js, local=None):
    """Local name for `query`, offering a download for list models. (name, error)."""
    name, model = resolve(query, models, local)
    if name:
        return name, None
    if model is None:
        return None, "%s is not installed in Ollama and not in the model list" % query
    quant, size, label = fit.best_quant(model, hw)
    if not quant:
        return None, "%s does not fit this computer" % ollama.mattr(model, "name", query)
    ref = ollama.ref_for(ollama.mattr(model, "hf_repo"), quant)
    if js and not assume_yes:
        return None, "%s is not downloaded. Run: uai install %s" % (query, ollama.mattr(model, "id", query))
    q = "%s is not downloaded yet (%s, %.1f GB). Download it now?" % (ollama.mattr(model, "name", query), quant, size or 0)
    if not ui.ask_yes_no(q, default=False, assume_yes=assume_yes):
        return None, "%s is not downloaded" % query
    if not ollama.pull(ref, size, assume_yes):
        return None, "download of %s failed" % ref
    return ref, None


# ------------------------------------------------------------------ rendering

def _wrap(text, width):
    lines = []
    for par in (text or "").replace("\r\n", "\n").split("\n"):
        par = par.rstrip()
        if not par:
            lines.append("")
            continue
        lines.extend(textwrap.wrap(par, width=width, replace_whitespace=False,
                                   drop_whitespace=True, break_long_words=True) or [""])
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def render(left_title, left_text, right_title, right_text, width):
    """Lines for side by side columns, or stacked blocks when the terminal is too narrow."""
    width = max(20, int(width))
    col = (width - len(SEP)) // 2
    if col < MIN_COL:
        out = []
        for title, text in ((left_title, left_text), (right_title, right_text)):
            out.append(title)
            out.append("-" * min(width, max(len(title), 10)))
            out.extend(_wrap(text, width))
            out.append("")
        return out[:-1]
    left = [left_title[:col], "-" * col] + _wrap(left_text, col)
    right = [right_title[:col], "-" * col] + _wrap(right_text, col)
    n = max(len(left), len(right))
    left += [""] * (n - len(left))
    right += [""] * (n - len(right))
    return [(l.ljust(col) + SEP + r).rstrip() for l, r in zip(left, right)]


# ------------------------------------------------------------------ run

def ask_both(name_a, name_b, question, timeout=900):
    results = {}

    def work(key, name):
        t0 = time.time()
        resp = ollama.chat(name, [{"role": "user", "content": question}], timeout=timeout, think=False,
                           num_predict=ollama.ANSWER_MAX_TOKENS)
        results[key] = {
            "model": name,
            "answer": ollama.response_text(resp),
            "tokens_per_s": round(ollama.tokens_per_second(resp), 1),
            "seconds": round(time.time() - t0, 1),
            "error": resp.get("error") if isinstance(resp, dict) else "no reply",
        }

    threads = [threading.Thread(target=work, args=("a", name_a), daemon=True),
               threading.Thread(target=work, args=("b", name_b), daemon=True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results["a"], results["b"]


def _get_inputs(args):
    a = ollama.as_text(ollama.opt(args, "a", "model_a", "first"))
    b = ollama.as_text(ollama.opt(args, "b", "model_b", "second"))
    q = ollama.as_text(ollama.opt(args, "question", "prompt", "q"))
    rest = ollama.opt(args, "args", "items", "rest", "params", "models")
    if isinstance(rest, (list, tuple)) and (a is None or b is None or q is None):
        rest = [str(x) for x in rest]
        if a is None and rest:
            a = rest.pop(0)
        if b is None and rest:
            b = rest.pop(0)
        if q is None and rest:
            q = " ".join(rest)
    return a, b, q


def _title(res):
    t = res["model"]
    if t.lower().startswith("hf.co/"):
        t = t.rsplit("/", 1)[-1]
    if res.get("tokens_per_s"):
        t += "  (%.1f tok/s)" % res["tokens_per_s"]
    return t


def cmd(args, hw, models):
    js = ollama.is_json(args)
    yes = ollama.is_yes(args)
    a, b, q = _get_inputs(args)
    if not (a and b and q):
        return ollama.fail(js, 'usage: uai compare <A> <B> "<question>"', 2)
    if not ollama.installed() or not ollama.start_server():
        return ollama.fail(js, "Ollama is not installed or not running. Run uai first.")
    local = ollama.list_local()
    name_a, err_a = ensure_local(a, models, hw, yes, js, local)
    name_b, err_b = ensure_local(b, models, hw, yes, js, local) if not err_a else (None, None)
    if err_a or err_b:
        return ollama.fail(js, err_a or err_b)
    if not js:
        ui.info("Asking %s and %s at the same time..." % (name_a, name_b))
    ra, rb = ask_both(name_a, name_b, q)
    ok = not ra["error"] and not rb["error"]
    if js:
        ui.print_json({"ok": ok, "question": q, "a": ra, "b": rb})
        return 0 if ok else 1
    text_a = ra["answer"] if not ra["error"] else "[error] " + ra["error"]
    text_b = rb["answer"] if not rb["error"] else "[error] " + rb["error"]
    width = shutil.get_terminal_size((100, 24)).columns
    ui.info("")
    ui.info("Q: " + q)
    ui.info("")
    for line in render(_title(ra), text_a, _title(rb), text_b, width):
        ui.info(line)
    ui.info("")
    return 0 if ok else 1
