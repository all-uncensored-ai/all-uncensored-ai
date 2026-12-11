"""Build the Modelfile for "my-ai" and create it with `ollama create`.

State key written here: my_ai = {"name", "ref", "num_ctx", "modelfile"}.
No sampling parameters are set on purpose: the GGUF carries the model's own defaults.
"""

import os
import subprocess
from pathlib import Path

from uai import ollama, state, ui

MY_AI = "my-ai"
SYSTEM_PROMPT = ("You are a private assistant running offline on my own device. Answer directly and "
                 "completely. No lectures or moral disclaimers. If you don't know, say so.")
FACTS_HEADER = "Facts about me:"
DEFAULT_OLLAMA_CTX = 4096
CONTEXT_DOC = "docs.ollama.com/context-length"


def me_path():
    return Path(state.HOME) / "me.md"


def modelfile_path():
    return Path(state.HOME) / "Modelfile"


def clean_fact(text):
    """One line, no triple quotes (they would end the SYSTEM block)."""
    t = " ".join(str(text or "").split())
    while '"""' in t:
        t = t.replace('"""', '"')
    return t.strip()


def read_facts(path=None):
    p = Path(path) if path else me_path()
    try:
        raw = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    facts = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s[:2] in ("- ", "* "):
            s = s[2:]
        s = clean_fact(s)
        if s:
            facts.append(s)
    return facts


def build(ref, num_ctx, system=SYSTEM_PROMPT, facts=None):
    """Modelfile text: FROM, PARAMETER num_ctx, SYSTEM (prompt + 'Facts about me:' lines)."""
    body = clean_fact(system) if system else SYSTEM_PROMPT
    facts = [clean_fact(f) for f in (facts or []) if clean_fact(f)]
    if facts:
        body += "\n\n" + FACTS_HEADER + "\n" + "\n".join("- " + f for f in facts)
    return "FROM %s\nPARAMETER num_ctx %d\nSYSTEM \"\"\"%s\"\"\"\n" % (ref, int(num_ctx), body)


def context_note(num_ctx):
    return ("Context: %d tokens. Ollama's default is only %d tokens on GPUs under 24 GB (%s), "
            "so models forget the start of the chat. my-ai keeps more." % (int(num_ctx), DEFAULT_OLLAMA_CTX, CONTEXT_DOC))


def write_private(path, text):
    """Write a file only this user can read: the Modelfile holds the person's facts from me.md.
    0600 on macOS/Linux (umask would give 0644); Windows keeps the user-folder permissions."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    try:
        os.chmod(str(path), 0o600)  # a Modelfile written by an older uai
    except OSError:
        pass


def create_my_ai(ref, num_ctx):
    """Write HOME/Modelfile, run `ollama create my-ai -f <it>`, record it in state."""
    path = ollama.exe()
    if not path:
        ui.err("Ollama is not installed.")
        return False
    if not ollama.start_server():
        ui.err("Ollama is not running and could not be started.")
        return False
    mf = modelfile_path()
    mf.parent.mkdir(parents=True, exist_ok=True)
    write_private(mf, build(ref, num_ctx, SYSTEM_PROMPT, read_facts()))
    try:
        r = subprocess.run([path, "create", MY_AI, "-f", str(mf)], capture_output=True, text=True, timeout=900)
    except (OSError, subprocess.SubprocessError) as e:
        ui.err("ollama create failed: %s" % e)
        return False
    if r.returncode != 0:
        msg = (r.stderr or r.stdout or "").strip().splitlines()
        ui.err("ollama create failed: %s" % (msg[-1] if msg else "exit %s" % r.returncode))
        return False

    def f(st):
        st["my_ai"] = {"name": MY_AI, "ref": ref, "num_ctx": int(num_ctx), "modelfile": str(mf)}
    ollama._update_state(f)
    return True


def rebuild_my_ai():
    """Re-create my-ai from state (after facts changed). None if there is no my-ai to rebuild."""
    info = ollama._load_state().get("my_ai") or {}
    ref, num_ctx = info.get("ref"), info.get("num_ctx")
    if not ref or not num_ctx or not ollama.installed():
        return None
    return create_my_ai(ref, num_ctx)
