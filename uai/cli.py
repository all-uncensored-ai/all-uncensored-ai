"""uai command line: argparse subcommands, the interactive flow and the install pipeline.

Core commands (detect, list, pick, fit, install) live here. Feature commands are
imported lazily from their own modules (each has cmd(args, hw, models) -> int and
may have add_arguments(parser)), so a missing feature module never breaks the core.
"""

import argparse
import importlib
import sys

from uai import FOLLOW, SITE_URL, __version__, fit, state, ui
from uai import detect as detect_mod
from uai import models as models_mod

# command -> module in uai/
FEATURES = {
    "chat": "chat", "compare": "compare", "test": "refusal", "update": "update",
    "code": "code", "me": "me", "phone": "phone", "remove": "remove", "grokbot": "grokbot",
}
# commands that should say so when the list is only sample data
WARN_SAMPLE = {None, "list", "pick", "fit", "install", "phone", "compare", "test"}
LIST_LIMIT = 20
SLOW_TPS = 5.0

HELP = {
    "detect": "show this computer's specs and model budget",
    "list": "top models for this computer (fits / slow / no)",
    "pick": "the best uncensored model and the best original model that fit",
    "fit": 'check one model: name, id, "ollama run hf.co/...:Q4_K_M" or org/repo',
    "install": "download a model and set it up as my-ai",
    "chat": "chat with my-ai in the terminal (same as: ollama run my-ai)",
    "compare": 'two models answer the same question side by side',
    "test": "rough refusal check: 20 harmless questions others often refuse",
    "update": "get the newest model list and check for a stronger pick",
    "code": "use your local model with a coding agent (claude, codex, opencode)",
    "me": "facts my-ai should know about you (--show, --clear)",
    "phone": "the best model for a phone, with PocketPal AI steps",
    "remove": "remove only what uai installed",
    "grokbot": "let GrokBot ask my-ai through a private link with a key (start, stop, status, doctor, key, skill)",
}


# ====================================================================== parser

def _default_feature_args(name, p):
    """Arguments for a feature command when its module does not add its own."""
    if name in ("chat", "test"):
        p.add_argument("model", nargs="?", default=None, help="model name (default: my-ai)")
    elif name == "compare":
        p.add_argument("a", help="first model: list id/name or installed Ollama name")
        p.add_argument("b", help="second model")
        p.add_argument("question", nargs="+", help="the question both models answer")
    elif name == "code":
        p.add_argument("tool", nargs="?", default=None, choices=["claude", "codex", "opencode"],
                       help="which coding agent")
        p.add_argument("--model", dest="model", default=None, help="Ollama model (default: my-ai)")
    elif name == "me":
        p.add_argument("fact", nargs="*", help="a fact to remember, in quotes")
        p.add_argument("--show", action="store_true", help="show the saved facts")
        p.add_argument("--clear", action="store_true", help="delete all saved facts")
    elif name == "phone":
        p.add_argument("phone", nargs="*", help='phone model or RAM in GB, e.g. "iPhone 15" or 8')
        p.add_argument("--table", action="store_true",
                       help="best model for 4, 6, 8, 12 and 16 GB phones, iPhone and Android")


def _common(p, suppress):
    """Global flags. On subcommands they default to SUPPRESS so they do not overwrite the top level."""
    d = {"default": argparse.SUPPRESS} if suppress else {}
    p.add_argument("--json", action="store_true", help="machine output on stdout (no colors, no prompts)", **d)
    p.add_argument("--yes", "-y", action="store_true", help="answer yes to questions (not to downloads over 20 GB)", **d)
    p.add_argument("--profile", metavar="NAME", help="simulate hardware: " + ", ".join(detect_mod.PROFILES),
                   **({"default": argparse.SUPPRESS} if suppress else {"default": None}))


def build_parser(hook=None):
    """The argparse parser. `hook` = the feature command in use: its module may add its own arguments."""
    p = argparse.ArgumentParser(
        prog="uai",
        description="Get the strongest uncensored local AI your computer can run, through Ollama. "
                    "Run with no command for the guided setup.",
        epilog="%s  |  %s" % (FOLLOW, SITE_URL))
    _common(p, suppress=False)
    p.add_argument("--version", action="version", version="uai " + __version__)
    sub = p.add_subparsers(dest="command", metavar="<command>")

    def add(name):
        sp = sub.add_parser(name, help=HELP[name], description=HELP[name])
        _common(sp, suppress=True)
        return sp

    add("detect")
    sp = add("list")
    sp.add_argument("--all", action="store_true", help="show every model, also the ones that do not fit")
    sp.add_argument("--device", choices=["computer", "phone", "all"], default="computer", help=argparse.SUPPRESS)
    sp.add_argument("--kind", choices=["all", "uncensored", "original"], default="all",
                    help="uncensored models, original models from their makers, or all (default)")
    sp = add("pick")
    sp.add_argument("--kind", choices=["both", "uncensored", "original"], default="both",
                    help="best uncensored and best original side by side (default), or only one kind")
    sp = add("fit")
    sp.add_argument("query", nargs="+", help="model name, id, Copy command, hf.co/org/repo:QUANT or org/repo")
    sp = add("install")
    sp.add_argument("target", nargs="+", help="list id or name, Copy command, hf.co/org/repo:QUANT or org/repo")
    sp.add_argument("--force", action="store_true", help="install even if it does not fit")

    for name, modname in FEATURES.items():
        sp = add(name)
        added = False
        if name == hook:
            mod = _feature_module(modname, quiet=True)
            if mod is not None and hasattr(mod, "add_arguments"):
                mod.add_arguments(sp)
                added = True
        if not added:
            _default_feature_args(name, sp)
    return p


def _command_in(argv):
    """First word that is not an option (or the value of --profile)."""
    skip = False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok == "--profile":
            skip = True
            continue
        if tok.startswith("-"):
            continue
        return tok
    return None


def _feature_module(name, quiet=False):
    """Import uai.<name>. None if that module file is missing (other import errors still raise)."""
    try:
        return importlib.import_module("uai." + name)
    except ModuleNotFoundError as e:
        if e.name == "uai." + name:
            return None
        if quiet:
            return None
        raise


def parse_args(argv):
    hook = _command_in(argv)
    try:
        parser = build_parser(hook if hook in FEATURES else None)
    except Exception:
        parser = build_parser(None)  # a feature's add_arguments failed: use the defaults
    args = parser.parse_args(argv)
    # Aliases so feature modules can use the names they expect.
    args.assume_yes = args.yes
    for name in ("query", "target", "fact", "phone"):
        if isinstance(getattr(args, name, None), list):
            setattr(args, name + "_parts", getattr(args, name))
    return args


# ====================================================================== small helpers

def _n(x):
    return fit._n(x)


def _fail(args, msg, code=1, **extra):
    if getattr(args, "json", False):
        out = {"ok": False, "error": msg}
        out.update(extra)
        ui.print_json(out)
    else:
        ui.err(msg)
    return code


def _joined(value):
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value).strip()
    return (value or "").strip()


def _scores(m):
    parts = []
    if m.ugi is not None:
        parts.append("UGI %s" % _n(m.ugi))
    if m.natint is not None:
        parts.append("NatInt %s" % _n(m.natint))
    return ", ".join(parts) if parts else "no scores yet"


def _label_text(label):
    colors = {"fits": "green", "slow": "yellow", "no": "red"}
    return ui.style(label, colors.get(label, "dim"))


def _machine(hw):
    gpu = detect_mod.describe_gpu(hw) if hw.get("mode") != "cpu" else "no GPU used"
    return "%s, %s, %s GB RAM" % (detect_mod.os_label(hw), gpu, _n(hw.get("ram_gb")))


def _choice(model, quant, size, label, source="list"):
    return {"model": model, "quant": quant, "size_gb": size, "label": label,
            "ref": model.ref(quant) if quant else model.ref(), "source": source}


def _choice_from_entry(e):
    return _choice(e["model"], e["quant"], e["size_gb"], e["label"])


def _choice_from_fit(r):
    m = r.get("model")
    if m is None:  # size unknown (offline): a bare repo
        repo = r.get("repo") or ""
        m = models_mod.Model(id=repo, name=repo.split("/")[-1], hf_repo=repo)
    c = _choice(m, r.get("quant"), r.get("size_gb"), r.get("label"), r.get("source") or "huggingface")
    if r.get("ref"):
        c["ref"] = r["ref"]
    return c


# ====================================================================== core commands

def cmd_detect(args, hw):
    if args.json:
        ui.print_json(hw)
        return 0
    ui.box("Your computer", detect_mod.spec_lines(hw))
    for note in hw.get("notes") or []:
        ui.info(ui.dim(note))
    ui.info("Next: uai pick")
    return 0


def cmd_list(args, hw, models, source):
    device = getattr(args, "device", None) or "computer"
    kind = getattr(args, "kind", None) or "all"
    entries = fit.rank(models, hw, device, kind)
    if args.all:
        shown = entries
    else:
        shown = [e for e in entries if e["label"] in ("fits", "slow")][:LIST_LIMIT]
        if not shown:
            shown = entries[:10]
    if args.json:
        ui.print_json({"ok": True, "hardware": hw, "source": source, "sample_data": models_mod.is_sample(source),
                       "device": device, "kind": kind, "count": len(shown), "total": len(entries),
                       "models": [fit.entry_dict(e, hw) for e in shown]})
        return 0
    if not entries:
        ui.warn("The model list is empty.")
        return 1
    ui.info("%s models for this computer. Budget: %s" % ("All" if args.all else "Top",
                                                        detect_mod.describe_budget(hw)))
    rows = []
    weak_seen = False
    for i, e in enumerate(shown, 1):
        m = e["model"]
        name = m.name + (" (vision)" if m.vision else "")
        mark = ""
        if fit._weak(e) and e["label"] != "no":
            mark, weak_seen = "*", True
        rows.append([i, name, m.id, _kind_text(m), m.ugi, m.natint, _n(m.w10) if m.w10 is not None else "-",
                     e["quant"] or "-", e["size_gb"] if e["size_gb"] else "-", _label_text(e["label"]) + mark])
    ui.table(rows, ["#", "Model", "ID", "Kind", "UGI", "NatInt", "Ans/10", "Quant", "GB", "Fit"], keep=(2,))
    hidden = len(entries) - len(shown)
    if hidden > 0:
        ui.info(ui.dim("%d more not shown: uai list --all" % hidden))
    if weak_seen:
        ui.info(ui.dim("* weak at reasoning (bottom 25% NatInt): uai pick skips it."))
    if hw.get("mode") == "gpu":
        ui.info(ui.dim("slow = runs partly on the CPU."))
    ui.info(ui.dim("Kind: uncensored = refusals removed, original = the maker's own model. "
                   "UGI = answers freely, NatInt = knows and reasons, Ans/10 = hard questions answered."))
    ui.info("Install one: uai install <ID>   Check any model: uai fit \"<name>\"")
    return 0


def _kind_text(m):
    if m.original:
        return "original" + (" (%s)" % m.maker if m.maker else "")
    return "uncensored" + (" (%s)" % m.author if m.author else "")


def _side_lines(title, e):
    m = e["model"]
    w10 = (", answers %s/10" % _n(m.w10)) if m.w10 is not None else ""
    return ["%s %s%s" % (title, m.name, " (reads images)" if m.vision else ""),
            "  by %s. %s%s" % (m.author or m.maker or "unknown", _scores(m), w10),
            "  %s, %s GB download, %s. Install: uai install %s" % (e["quant"], _n(e["size_gb"]), e["label"], m.id)]


def _show_both(both, hw):
    u, o = both["uncensored"].get("pick"), both["original"].get("pick")
    lines = []
    if u:
        lines += _side_lines("Uncensored:", u)
    if o:
        lines += ([""] if lines else []) + _side_lines("Original:  ", o)
    if both.get("difference"):
        lines += ["", "Difference:"] + ["  - " + x for x in both["difference"]]
    ui.box("Best for this computer", lines)


def _show_pick(r, hw):
    top = r["pick"]
    m = top["model"]
    lines = [
        "Model:   %s%s" % (m.name, " (can read images)" if m.vision else ""),
        "Scores:  %s" % _scores(m),
        "File:    %s, %s GB download" % (top["quant"], _n(top["size_gb"])),
        "Fit:     %s" % top["label"],
        "Run:     ollama run %s" % m.ref(top["quant"]),
        "",
        "Why:",
    ] + ["  - " + x for x in r["reasons"]]
    if r["backups"]:
        lines += ["", "Backups:"]
        for i, b in enumerate(r["backups"], 1):
            lines.append("  %d) %s (%s, %s GB, %s)" % (i, b["model"].name, b["quant"], _n(b["size_gb"]),
                                                       _scores(b["model"])))
    ui.box("Pick for this computer", lines)


def _pick_json(r, hw):
    return {"pick": fit.entry_dict(r["pick"], hw), "backups": [fit.entry_dict(b, hw) for b in r["backups"]],
            "reasons": r["reasons"], "skipped": r["skipped"]}


def cmd_pick(args, hw, models, source):
    kind = getattr(args, "kind", None) or "both"
    online = not getattr(args, 'profile', None)
    if kind == "both":
        both = fit.pick_both(models, hw, online=online)
        r, other = both["uncensored"], both["original"]
    else:
        both, r, other = None, fit.pick(models, hw, online=online, kind=kind), None
    if args.json:
        out = {"ok": r["pick"] is not None, "hardware": hw, "source": source, "kind": kind,
               "sample_data": models_mod.is_sample(source)}
        out.update(_pick_json(r, hw))  # "pick" stays the uncensored pick unless --kind original
        if both is not None:
            out["original"] = _pick_json(other, hw)
            out["difference"] = both["difference"]
        ui.print_json(out)
        return 0 if r["pick"] else 1
    if r["pick"] is None and (other is None or other["pick"] is None):
        for x in r["reasons"]:
            ui.warn(x)
        return 1
    if both is not None and other["pick"] is not None:
        _show_both(both, hw)
        if r["pick"] is not None:
            ui.info(ui.dim("Why the uncensored pick: " + " ".join(r["reasons"][:2])))
    else:
        _show_pick(r, hw)
        ui.info("Install it: uai install %s" % r["pick"]["model"].id)
    ui.footer()
    return 0


def _show_fit(r, hw):
    label = r["label"]
    head = {"fits": "green", "slow": "yellow"}.get(label, "red" if label in ("no", "not_found") else "yellow")
    ui.info(ui.style(r["verdict"], head, "bold"))
    m = r.get("model")
    if m is not None and r.get("quant"):
        src = "from our list" if r["source"] == "list" else "read from Hugging Face"
        ui.info("  Scores:  %s (%s)" % (_scores(m), src))
        ui.info("  File:    %s, %s GB" % (r["quant"], _n(r["size_gb"])))
        if r.get("ref"):
            ui.info("  Run:     ollama run %s" % r["ref"])
    for note in r.get("notes") or []:
        ui.info(ui.dim("  " + note))
    alt = r.get("alternative")
    if alt is not None:
        am = alt["model"]
        lead = "A list model that surely fits" if label == "unknown" else "Closest that fits"
        ui.info("%s: %s (%s, %s GB, %s): uai install %s"
                % (lead, am.name, alt["quant"], _n(alt["size_gb"]), _scores(am), am.id))
    if r.get("suggestions"):
        ui.info("Did you mean: " + ", ".join(r["suggestions"]) + "?")


def cmd_fit(args, hw, models, source):
    r = fit.fit_query(_joined(args.query), models, hw)
    if args.json:
        out = {"ok": r["label"] in ("fits", "slow")}
        out.update(fit.fit_dict(r, hw))
        out["hardware"] = hw
        out["sample_data"] = models_mod.is_sample(source)
        ui.print_json(out)
        return 0 if r["label"] != "not_found" else 1
    _show_fit(r, hw)
    return 0 if r["label"] != "not_found" else 1


def cmd_install(args, hw, models, source):
    target = _joined(args.target)
    r = fit.fit_query(target, models, hw)
    label = r["label"]
    if label == "not_found":
        hint = (" Did you mean: %s?" % ", ".join(r["suggestions"])) if r["suggestions"] else ""
        return _fail(args, r["verdict"] + hint, suggestions=r["suggestions"])
    if not args.json:
        _show_fit(r, hw)
    if label == "no" and not args.force:
        alt = r.get("alternative")
        msg = r["verdict"]
        if alt is not None:
            msg += " Closest that fits: %s (uai install %s)." % (alt["model"].name, alt["model"].id)
        if args.json:
            return _fail(args, msg, alternative=fit.entry_dict(alt, hw))
        if alt is not None and ui.ask_yes_no("Install %s instead?" % alt["model"].name, default=True,
                                             assume_yes=False):
            return _install(_choice_from_entry(alt), hw, models, args)[0]
        ui.info("Nothing was installed. Add --force to install it anyway.")
        return 1
    choice = _choice_from_fit(r)
    if not choice.get("ref"):
        return _fail(args, "No Ollama reference for %s (no Hugging Face repo in the list)." % target)
    if label == "unknown":
        # Unknown size could be over 20 GB, so this needs a real answer even with --yes.
        if not ui.ask_yes_no("The download size is unknown. Install %s anyway?" % choice["ref"],
                             default=False, assume_yes=False):
            return _fail(args, "Not installed: size unknown. Check the connection and try again.")
    else:
        size = _n(choice["size_gb"])
        q = "Download %s %s (%s GB) and set it up as my-ai?" % (choice["model"].name, choice["quant"], size)
        if label == "slow":
            q = "It runs partly on the CPU (slower). " + q
        if not ui.ask_yes_no(q, default=True, assume_yes=args.yes):
            return _fail(args, "Not installed. Add --yes to confirm." if args.json else "Okay, nothing was installed.")
    return _install(choice, hw, models, args)[0]


# ====================================================================== install pipeline

def _next_smaller(choice, models, hw):
    """The best fitting model that is smaller than the current choice."""
    size = choice.get("size_gb")
    if not size:
        return None
    cur = choice["model"].id
    cands = [e for e in fit.rank(models, hw, "computer", choice["model"].kind)
             if e["label"] == "fits" and e["size_gb"] and e["size_gb"] < size and e["model"].id != cur]
    strong = [e for e in cands if not fit._weak(e)]
    return (strong or cands or [None])[0]


def _pipeline(ollama, modelfile, ref, size, num_ctx, args):
    """The install steps. Returns (tokens/s, None) or (0.0, (error, extra fields))."""
    if not ollama.ensure_installed(args.yes):
        return 0.0, ("Ollama is needed to run the model. Install it from https://ollama.com/download "
                     "and run uai again.", {})
    if not ollama.server_up() and not ollama.start_server():
        return 0.0, ("Ollama is installed but not running, and it could not be started.", {})
    if not ollama.pull(ref, size, args.yes):
        extra = {}
        if size and size > 20:
            extra["hint"] = ("Downloads over 20 GB always need a yes from the person. After they agree, run "
                             "again with UAI_ALLOW_LARGE_DOWNLOAD=1.")
        return 0.0, ("The download of %s did not finish." % ref, extra)
    state.add_pulled(ref)
    note = getattr(modelfile, "context_note", None)
    ui.info(note(num_ctx) if note else
            "Context: %d tokens. Ollama's default is only 4096 tokens on GPUs under 24 GB "
            "(docs.ollama.com/context-length), so models forget the start of the chat." % num_ctx)
    if not modelfile.create_my_ai(ref, num_ctx):
        return 0.0, ("Could not create my-ai from %s." % ref, {})
    ui.info("Speed test: one short answer...")
    try:
        return float(ollama.speed_test("my-ai") or 0.0), None
    except Exception:
        return 0.0, None


def _install(choice, hw, models, args, depth=0):
    """ensure Ollama -> pull -> create my-ai -> speed test -> final card. Returns (exit code, result)."""
    ollama = _feature_module("ollama")
    modelfile = _feature_module("modelfile")
    if ollama is None or modelfile is None:
        return _fail(args, "Install needs uai/ollama.py and uai/modelfile.py, which are missing in this copy."), None
    m, ref, size = choice["model"], choice["ref"], choice["size_gb"]
    num_ctx = fit.num_ctx_for(hw.get("budget_gb"), size, m, choice.get("quant"))
    # In --json mode everything the steps print (also child processes) goes to stderr.
    with ui.stdout_to_stderr(args.json):
        tps, failure = _pipeline(ollama, modelfile, ref, size, num_ctx, args)
    if failure:
        msg, extra = failure
        return _fail(args, msg, **extra), None

    st = state.load()
    st["model"] = {"id": m.id, "name": m.name, "ref": ref, "quant": choice["quant"], "size_gb": size,
                   "hf_repo": m.hf_repo, "ugi": m.ugi, "natint": m.natint, "num_ctx": num_ctx,
                   "tokens_per_s": round(tps, 1), "label": choice.get("label"), "profile": hw.get("profile")}
    state.save(st)

    smaller = None
    if 0 < tps < SLOW_TPS:
        smaller = _next_smaller(choice, models, hw)
        if not args.json:
            ui.warn("Only %s tokens/s: answers will feel slow." % _n(tps))
            if smaller is not None and depth < 2 and ui.ask_yes_no(
                    "Switch to the next smaller fit, %s (%s, %s GB)?" % (smaller["model"].name, smaller["quant"],
                                                                        _n(smaller["size_gb"])),
                    default=True, assume_yes=False):
                return _install(_choice_from_entry(smaller), hw, models, args, depth + 1)

    result = {"ok": True, "model": m.to_dict(), "id": m.id, "name": m.name, "ref": ref, "quant": choice["quant"],
              "size_gb": size, "num_ctx": num_ctx, "tokens_per_s": round(tps, 1),
              "slow": bool(0 < tps < SLOW_TPS), "next_smaller": fit.entry_dict(smaller, hw),
              "chat": "ollama run my-ai", "app": "Open the Ollama app and pick my-ai",
              "remove": "uai remove", "machine": _machine(hw)}
    if args.json:
        ui.print_json(result)
    else:
        _final_card(hw, choice, num_ctx, tps)
    return 0, result


def _final_card(hw, choice, num_ctx, tps):
    m = choice["model"]
    speed = "%s tokens/s" % _n(tps) if tps > 0 else "not measured (the speed test did not answer)"
    lines = [
        "Machine:  %s" % _machine(hw),
        "Model:    %s (%s)" % (m.name, _scores(m)),
        "File:     %s, %s GB" % (choice["quant"] or "?", _n(choice["size_gb"])),
        "Speed:    %s" % speed,
        "Context:  %d tokens (Ollama's default is only 4096 on GPUs under 24 GB, so models forget the "
        "start of the chat)" % num_ctx,
        "Chat:     ollama run my-ai   (or open the Ollama app and pick my-ai)",
        "Remove:   uai remove",
        "",
        "Try this: turn Wi-Fi off and ask it something: it still answers.",
    ]
    ui.box("Your private AI is ready", lines)
    ui.footer()


# ====================================================================== interactive flow

def _pick_for_me(args, hw, models):
    both = fit.pick_both(models, hw, online=not getattr(args, 'profile', None))
    r, o = both["uncensored"], both["original"]
    if r["pick"] is not None and o["pick"] is not None:
        _show_both(both, hw)
        ans = ui.ask("Install 1) the uncensored one or 2) the original? Type 1 or 2 [1], or n to stop: ").strip().lower()
        if ans.startswith("n"):
            return None
        e = o["pick"] if ans == "2" else r["pick"]
        if args.yes or ui.ask_yes_no("Install %s (%s, %s GB download)?" % (e["model"].name, e["quant"], _n(e["size_gb"])),
                                     default=True, assume_yes=args.yes):
            return _choice_from_entry(e)
        return None
    if r["pick"] is None:
        for x in r["reasons"]:
            ui.warn(x)
        return None
    _show_pick(r, hw)
    top = r["pick"]
    q = "Install %s (%s, %s GB download)?" % (top["model"].name, top["quant"], _n(top["size_gb"]))
    if ui.ask_yes_no(q, default=True, assume_yes=args.yes):
        return _choice_from_entry(top)
    if r["backups"]:
        ans = ui.ask("Type 1 or 2 to install a backup instead, or press Enter to stop: ")
        if ans in ("1", "2") and int(ans) <= len(r["backups"]):
            return _choice_from_entry(r["backups"][int(ans) - 1])
    return None


def _choose_on_site(args, hw, models):
    ui.info("Open %s , pick a model and press its Copy button." % SITE_URL)
    ui.open_url(SITE_URL)
    for _ in range(3):
        text = ui.ask("Paste the model name or its Copy command (Enter to stop): ")
        if not text:
            return None
        r = fit.fit_query(text, models, hw)
        _show_fit(r, hw)
        label = r["label"]
        if label == "fits":
            if ui.ask_yes_no("Install it?", default=True, assume_yes=args.yes):
                return _choice_from_fit(r)
            return None
        if label == "slow" and ui.ask_yes_no("It will run, but slowly. Install it anyway?", default=False,
                                             assume_yes=args.yes):
            return _choice_from_fit(r)
        if label == "unknown":
            if ui.ask_yes_no("Install it without a size check?", default=False, assume_yes=False):
                return _choice_from_fit(r)
            continue
        alt = r.get("alternative")
        if alt is not None and ui.ask_yes_no(
                "Install the closest that fits, %s (%s, %s GB), instead?" % (alt["model"].name, alt["quant"],
                                                                             _n(alt["size_gb"])),
                default=True, assume_yes=args.yes):
            return _choice_from_entry(alt)
        ui.info("Try another one.")
    return None


def interactive(args, hw, models, source):
    ui.box("all-uncensored-ai: your computer", detect_mod.spec_lines(hw))
    for note in hw.get("notes") or []:
        ui.info(ui.dim(note))
    if not models:
        return _fail(args, "No model list found. Run `uai update`.")
    try:
        interactive_stdin = sys.stdin.isatty()
    except (AttributeError, ValueError):
        interactive_stdin = False
    if not interactive_stdin:
        ui.info(ui.dim("Tip for agents: use uai detect --json, uai pick --json, uai fit \"<x>\" --json, "
                       "uai install <id> --yes --json."))
    ui.info("")
    ui.info("A) Pick for me  B) I'll choose on the site")
    ans = ui.ask("Type A or B [A]: ").strip().lower()
    if ans.startswith("b"):
        choice = _choose_on_site(args, hw, models)
    else:
        choice = _pick_for_me(args, hw, models)
    if choice is None:
        ui.info("Okay, nothing was installed. Run uai again any time.")
        ui.footer()
        return 0
    return _install(choice, hw, models, args)[0]


# ====================================================================== main

def _dispatch(args):
    try:
        hw = detect_mod.detect(args.profile)
    except ValueError as e:
        return _fail(args, str(e), 2)
    cmd = args.command
    if cmd == "detect":
        return cmd_detect(args, hw)
    models, source = models_mod.load_models(quiet=cmd not in WARN_SAMPLE)
    if cmd in FEATURES:
        mod = _feature_module(FEATURES[cmd])
        if mod is None or not hasattr(mod, "cmd"):
            return _fail(args, "`uai %s` is not available in this copy (uai/%s.py is missing)."
                         % (cmd, FEATURES[cmd]))
        return int(mod.cmd(args, hw, models) or 0)
    if not models:
        return _fail(args, "No model list found (data/models.json). Run `uai update`.")
    if cmd == "list":
        return cmd_list(args, hw, models, source)
    if cmd == "pick":
        return cmd_pick(args, hw, models, source)
    if cmd == "fit":
        return cmd_fit(args, hw, models, source)
    if cmd == "install":
        return cmd_install(args, hw, models, source)
    if args.json:  # `uai --json` with no command: the pick, machine readable
        return cmd_pick(args, hw, models, source)
    return interactive(args, hw, models, source)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(argv)
    ui.set_json_mode(args.json)
    try:
        return _dispatch(args)
    except KeyboardInterrupt:
        ui.info("")
        ui.info("Stopped.")
        return 130
    except Exception as e:  # last resort: a short message instead of a traceback
        import os
        if os.environ.get("UAI_DEBUG"):
            raise
        return _fail(args, "Something went wrong: %s (set UAI_DEBUG=1 for details)" % e)


if __name__ == "__main__":
    sys.exit(main())
