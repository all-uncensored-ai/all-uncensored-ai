"""uai me ["fact"] | --show | --clear: facts about you that my-ai keeps in mind.

Facts live in HOME/me.md (on this computer only). my-ai is rebuilt after each change.
"""

import os

from uai import modelfile, ollama, state, ui

HEADER = "# Facts about me (used by my-ai, stays on this computer)\n"
MAX_FACT = 500


def add_arguments(p):
    p.add_argument("fact", nargs="*", help="a fact to remember, e.g. \"I live in Lisbon\"")
    p.add_argument("--show", action="store_true", help="show saved facts")
    p.add_argument("--clear", action="store_true", help="delete all saved facts")


def add_fact(text):
    fact = modelfile.clean_fact(text)[:MAX_FACT]
    if not fact:
        return None
    path = modelfile.me_path()
    state.ensure_home()
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if not existing.strip():
        existing = HEADER
    if not existing.endswith("\n"):
        existing += "\n"
    _write_private(path, existing + "- " + fact + "\n")
    return fact


def _write_private(path, text):
    """Write a file only this user can read (0600 on macOS/Linux; umask would give 0644)."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    try:
        os.chmod(str(path), 0o600)  # a file made by an older uai
    except OSError:
        pass


def clear_facts():
    path = modelfile.me_path()
    if path.exists():
        path.unlink()
        return True
    return False


def _rebuild(js):
    res = modelfile.rebuild_my_ai()
    if not js:
        if res is True:
            ui.ok("my-ai was rebuilt with your facts.")
        elif res is False:
            ui.warn("Could not rebuild my-ai. Your facts are saved and apply next time it is built.")
        else:
            ui.info("Your facts apply when my-ai is installed.")
    return res


def cmd(args, hw, models):
    js = ollama.is_json(args)
    fact = ollama.as_text(ollama.opt(args, "fact", "facts", "text"))
    show = bool(getattr(args, "show", False))
    clear = bool(getattr(args, "clear", False))

    if clear:
        facts = modelfile.read_facts()
        if not facts:
            if js:
                ui.print_json({"ok": True, "cleared": False, "facts": []})
            else:
                ui.info("No saved facts.")
            return 0
        if not js and not ui.ask_yes_no("Delete all %d saved facts?" % len(facts), default=False,
                                         assume_yes=ollama.is_yes(args)):
            ui.info("Kept your facts.")
            return 0
        if js and not ollama.is_yes(args):
            return ollama.fail(js, "Add --yes to clear facts in --json mode.", 2)
        clear_facts()
        if not js:
            ui.ok("Facts cleared.")
        rebuilt = _rebuild(js)
        if js:
            ui.print_json({"ok": True, "cleared": True, "facts": [], "rebuilt": rebuilt})
        return 0

    if fact:
        saved = add_fact(fact)
        if not saved:
            return ollama.fail(js, "Empty fact, nothing saved.", 2)
        if not js:
            ui.ok("Saved: %s" % saved)
        rebuilt = _rebuild(js)
        if js:
            ui.print_json({"ok": True, "added": saved, "facts": modelfile.read_facts(), "rebuilt": rebuilt})
        return 0

    facts = modelfile.read_facts()
    if js:
        ui.print_json({"ok": True, "facts": facts, "path": str(modelfile.me_path())})
        return 0
    if facts:
        ui.box("Facts about me", ["- " + f for f in facts])
    else:
        ui.info('No saved facts yet. Add one: uai me "I am a nurse in Berlin"')
    if not show:
        ui.info('Add: uai me "<fact>"   Show: uai me --show   Clear: uai me --clear')
    return 0
