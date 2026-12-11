"""Our own state in ~/.uncensored-ai/state.json (override the folder with env UAI_HOME).

Keys (other modules may add more, unknown keys are kept as they are):
  ollama_installed_by_us: bool    we ran the official Ollama installer
  pulled:                 [ref]   model refs that uai downloaded
  my_ai:                  dict    what "my-ai" was built from (written by modelfile.py)
  model:                  dict    the list model behind my-ai (id, name, ref, quant, size_gb, ...)
"""

import copy
import json
import os
from pathlib import Path


def _home():
    env = os.environ.get("UAI_HOME")
    return Path(env).expanduser() if env else Path.home() / ".uncensored-ai"


HOME = _home()

DEFAULTS = {
    "ollama_installed_by_us": False,
    "pulled": [],
    "my_ai": None,
    "model": None,
}


def path():
    return Path(HOME) / "state.json"


def ensure_home():
    """Create HOME, readable only by this user: me.md and the Modelfile hold personal facts.

    The default ~/.uncensored-ai is ours, so it is also tightened if an older uai made it with
    the default 0755. A folder chosen with UAI_HOME is created the same way but never changed.
    """
    p = Path(HOME)
    created = not p.is_dir()
    p.mkdir(mode=0o700, parents=True, exist_ok=True)
    if created or p == Path.home() / ".uncensored-ai":
        try:
            os.chmod(str(p), 0o700)
        except OSError:
            pass
    return p


def load():
    """State dict. Missing or broken file gives the defaults."""
    data = {}
    try:
        raw = json.loads(path().read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            data = raw
    except (OSError, ValueError):
        data = {}
    out = copy.deepcopy(DEFAULTS)
    out.update(data)
    return out


def save(d):
    """Write the state atomically (temp file, then rename)."""
    p = path()
    ensure_home()
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(d, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(p))


def update(**values):
    """Load, set the given keys, save. Returns the new state."""
    st = load()
    st.update(values)
    save(st)
    return st


def add_pulled(ref):
    """Remember a model ref that we downloaded (no duplicates)."""
    st = load()
    pulled = list(st.get("pulled") or [])
    if ref and ref not in pulled:
        pulled.append(ref)
        st["pulled"] = pulled
        save(st)
    return st
