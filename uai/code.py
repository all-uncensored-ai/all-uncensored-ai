"""uai code [claude|codex|opencode]: start a coding agent on your local model via `ollama launch`.

Syntax (Ollama docs, CLI reference): `ollama launch <integration> --model <model>`.
`ollama launch` needs Ollama 0.15 or newer. Coding agents want at least 64K context.
"""

import shutil
import subprocess

from uai import fit, modelfile, ollama, ui, update

TOOLS = {"claude": "Claude Code", "codex": "Codex", "opencode": "OpenCode"}
TOOL_ORDER = ["claude", "codex", "opencode"]
RECOMMENDED_CTX = 65536
CONTEXT_DOC = "https://docs.ollama.com/context-length"
INSTALL_HINTS = {
    "claude": "ollama launch offers to install Claude Code if it is missing.",
    "codex": "Install Codex first: npm install -g @openai/codex",
    "opencode": "Install OpenCode first: curl -fsSL https://opencode.ai/install | bash "
                "(Windows: npm install -g opencode-ai)",
}


def add_arguments(p):
    p.add_argument("tool", nargs="?", choices=TOOL_ORDER, default=None, help="coding agent to start")
    p.add_argument("--model", dest="model", default=None, help="Ollama model (default: my-ai)")


def launch_argv(exe, tool, model):
    return [exe or "ollama", "launch", tool, "--model", model]


def _size_of_installed(st, models):
    info = (st or {}).get("model")
    if isinstance(info, dict) and info.get("size_gb"):
        try:
            return float(info["size_gb"])
        except (TypeError, ValueError):
            pass
    m, ref = update.installed_model(st, models or [])
    quant = update.quant_of_ref(ref)
    quants = ollama.mattr(m, "quants") or {}
    if quant and quant in quants:
        try:
            return float(quants[quant])
        except (TypeError, ValueError):
            return None
    return None


def context_check(hw, st, models):
    """What context my-ai has and whether memory can hold the 64K coding agents want."""
    my = (st or {}).get("my_ai") or {}
    num_ctx = my.get("num_ctx")
    size = _size_of_installed(st, models)
    budget = (hw or {}).get("budget_gb")
    max_ctx = None
    if size is not None and budget:
        try:
            max_ctx = int(fit.num_ctx_for(budget, size))
        except Exception:
            max_ctx = None
    if max_ctx is not None:
        holds = max_ctx >= RECOMMENDED_CTX
    elif num_ctx:
        holds = int(num_ctx) >= RECOMMENDED_CTX
    else:
        holds = None
    return {"num_ctx": num_ctx, "max_ctx": max_ctx, "recommended": RECOMMENDED_CTX, "holds_64k": holds}


def _choose_tool(js):
    if js:
        return None
    ui.info("Which coding agent?")
    for i, t in enumerate(TOOL_ORDER, 1):
        ui.info("  %d) %s" % (i, TOOLS[t]))
    ans = (ui.ask("Pick 1, 2 or 3: ") or "").strip().lower()
    if ans in TOOLS:
        return ans
    if ans.isdigit() and 1 <= int(ans) <= len(TOOL_ORDER):
        return TOOL_ORDER[int(ans) - 1]
    return None


def cmd(args, hw, models):
    js = ollama.is_json(args)
    tool = ollama.as_text(ollama.opt(args, "tool", "agent", "target", "app"))
    tool = tool.lower() if tool else _choose_tool(js)
    if tool not in TOOLS:
        return ollama.fail(js, "usage: uai code [claude|codex|opencode]", 2)
    model = ollama.as_text(ollama.opt(args, "model")) or modelfile.MY_AI

    if not ollama.installed():
        return ollama.fail(js, "Ollama is not installed. Run uai first.")
    ver = ollama.version()
    if not ollama.version_at_least(ver, ollama.LAUNCH_MIN_VERSION):
        hint = ollama.update_hint()
        return ollama.fail(js, "`ollama launch` needs Ollama 0.15 or newer (you have %s). %s" % (ver or "unknown", hint),
                           ollama_version=ver, update_hint=hint)
    if not ollama.start_server():
        return ollama.fail(js, "Ollama is not running and could not be started.")
    name = ollama.local_name(model)
    if not name:
        return ollama.fail(js, "%s is not installed yet. Run uai first." % model)

    st = ollama._load_state()
    warnings = []
    ctx = context_check(hw, st, models) if model == modelfile.MY_AI else \
        {"num_ctx": None, "max_ctx": None, "recommended": RECOMMENDED_CTX, "holds_64k": None}
    if ctx["holds_64k"] is False:
        warnings.append("Coding agents want at least 64K tokens of context (%s). With this model your memory "
                        "holds about %s tokens, so the agent can lose track in bigger tasks. A smaller model "
                        "leaves more room." % (CONTEXT_DOC, ctx["max_ctx"] or ctx["num_ctx"]))
    caps = ollama.show(name).get("capabilities")
    if isinstance(caps, list) and caps and "tools" not in caps:
        warnings.append("%s does not list tool calling, so %s may not be able to edit files or run commands."
                        % (model, TOOLS[tool]))
    if not shutil.which(tool):
        warnings.append(INSTALL_HINTS[tool])
    argv = launch_argv(ollama.exe(), tool, name)
    shown = " ".join(["ollama"] + argv[1:])

    if js:
        ui.print_json({"ok": True, "tool": tool, "model": name, "ollama_version": ver, "context": ctx,
                       "warnings": warnings, "command": ["ollama"] + argv[1:]})
        return 0

    ui.info("Recommended context for coding agents: 64K tokens (65536).")
    # memory holds 64K but my-ai was built smaller: offer to rebuild it
    my = st.get("my_ai") or {}
    if ctx["holds_64k"] and my.get("ref") and int(my.get("num_ctx") or 0) < RECOMMENDED_CTX:
        if ui.ask_yes_no("Rebuild my-ai with 64K context for coding?", default=True,
                         assume_yes=ollama.is_yes(args)):
            if modelfile.create_my_ai(my["ref"], RECOMMENDED_CTX):
                ui.ok("my-ai now has 64K context.")
    for w in warnings:
        ui.warn(w)
    ui.info("Starting: %s" % shown)
    try:
        return ui.run_interactive(argv)
    except KeyboardInterrupt:
        return 0
    except (OSError, subprocess.SubprocessError) as e:
        return ollama.fail(False, "Could not run ollama launch: %s" % e)
