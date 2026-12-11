"""uai update: fetch the newest model list, then offer a switch if a stronger model now fits."""

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from uai import fit, modelfile, ollama, state, ui
from uai import models as models_mod

PRIMARY_URL = "https://raw.githubusercontent.com/51bodila/all-uncensored-ai/main/data/models.json"
FALLBACK_URL = "https://0xcodila.com/uncensored-ai/models.json"
MAX_BYTES = 20 * 1024 * 1024


class UpdateError(RuntimeError):
    pass


def add_arguments(p):
    pass


def list_path():
    return Path(state.HOME) / "models.json"


def _download(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "uncensored-ai", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise UpdateError("file is too large")
    return data


def validate(data):
    """Parse + normalize raw bytes. Returns list[Model]. Raises UpdateError."""
    try:
        raw = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as e:
        raise UpdateError("not valid JSON (%s)" % e)
    try:
        items = models_mod.normalize(raw)
    except Exception as e:  # normalize is tolerant, but never trust a download
        raise UpdateError("unexpected format (%s)" % e)
    items = [m for m in (items or []) if ollama.mattr(m, "hf_repo") and ollama.mattr(m, "quants")]
    if not items:
        raise UpdateError("no usable models in the file")
    return items


def fetch(urls=(PRIMARY_URL, FALLBACK_URL), downloader=None):
    """(bytes, models, url) from the first URL that gives a valid list."""
    downloader = downloader or _download
    errors = []
    for url in urls:
        try:
            data = downloader(url)
            return data, validate(data), url
        except (UpdateError, urllib.error.URLError, OSError, ValueError) as e:
            errors.append("%s: %s" % (url, getattr(e, "reason", e)))
    raise UpdateError("; ".join(errors))


STATUS_URL = "https://raw.githubusercontent.com/51bodila/all-uncensored-ai/main/data/models-status.json"


def save_status(downloader=None):
    """Weekly Hugging Face check (which repos were deleted). Optional: a failure changes nothing."""
    downloader = downloader or _download
    try:
        data = downloader(STATUS_URL)
        json.loads(data.decode("utf-8-sig"))
    except Exception:
        return None
    p = list_path().with_name("models-status.json")
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(str(tmp), str(p))
    return p


def save(data):
    p = list_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(str(tmp), str(p))
    return p


# ------------------------------------------------------------------ diff logic

def repo_of_ref(ref):
    """'hf.co/org/repo:Q4_K_M' -> 'org/repo'."""
    r = (ref or "").strip()
    for prefix in ("https://", "hf.co/", "huggingface.co/"):
        if r.lower().startswith(prefix):
            r = r[len(prefix):]
    return r.split(":", 1)[0] or None


def quant_of_ref(ref):
    tail = (ref or "").rsplit("/", 1)[-1]
    return tail.split(":", 1)[1] if ":" in tail else None


def installed_model(st, items):
    """(Model or None, ref or None) for what uai installed, from state."""
    st = st or {}
    my_ai = st.get("my_ai") or {}
    pulled = st.get("pulled") or []
    model_info = st.get("model") if isinstance(st.get("model"), dict) else {}
    ref = my_ai.get("ref") or model_info.get("ref") or st.get("ref") or (pulled[-1] if pulled else None)
    mid = model_info.get("id") or st.get("model_id") or (st.get("model") if isinstance(st.get("model"), str) else None)
    if mid:
        for m in items:
            if str(ollama.mattr(m, "id")) == str(mid):
                return m, ref
    repo = repo_of_ref(ref)
    if repo:
        for m in items:
            if (ollama.mattr(m, "hf_repo") or "").lower() == repo.lower():
                return m, ref
    return None, ref


def entry_parts(entry, hw):
    """(model, quant, size_gb, composite) from a fit.pick()/rank() entry or a bare Model."""
    if entry is None:
        return None, None, None, None
    if isinstance(entry, dict) and "model" in entry:
        return entry.get("model"), entry.get("quant"), entry.get("size_gb"), entry.get("composite")
    q, s, _ = fit.best_quant(entry, hw)
    return entry, q, s, None


def _desc(m, quant=None, size=None, ref=None):
    if m is None:
        return {"id": None, "name": ref, "ref": ref}
    return {"id": ollama.mattr(m, "id"), "name": ollama.mattr(m, "name"), "quant": quant,
            "size_gb": size, "ugi": ollama.mattr(m, "ugi"), "natint": ollama.mattr(m, "natint"),
            "hf_repo": ollama.mattr(m, "hf_repo"), "ref": ref}


def diff(cur_model, cur_ref, best, ranked):
    """Decide whether to offer a switch. best = (model, quant, size, composite)."""
    best_m, best_q, best_s, best_c = best
    composites = {}
    for e in ranked or []:
        m = e.get("model") if isinstance(e, dict) else None
        if m is not None:
            composites[str(ollama.mattr(m, "id"))] = e.get("composite")
    if best_m is not None and best_c is None:
        best_c = composites.get(str(ollama.mattr(best_m, "id")))
    out = {"current": None, "best": None, "switch": False, "message": ""}
    if best_m is not None:
        out["best"] = _desc(best_m, best_q, best_s,
                            ollama.ref_for(ollama.mattr(best_m, "hf_repo"), best_q) if best_q else None)
    if cur_model is not None or cur_ref:
        out["current"] = _desc(cur_model, quant_of_ref(cur_ref), None, cur_ref)
    if best_m is None:
        out["message"] = "Nothing in the new list fits this computer."
        return out
    best_name = ollama.mattr(best_m, "name") or ollama.mattr(best_m, "id")
    if cur_model is None and not cur_ref:
        out["message"] = "No model installed by uai yet. Best for this computer: %s. Run: uai install %s" % (
            best_name, ollama.mattr(best_m, "id"))
        return out
    if cur_model is not None and str(ollama.mattr(cur_model, "id")) == str(ollama.mattr(best_m, "id")):
        out["message"] = "You already have the best model for your computer: %s." % best_name
        return out
    cur_name = ollama.mattr(cur_model, "name") if cur_model is not None else cur_ref
    cur_c = composites.get(str(ollama.mattr(cur_model, "id"))) if cur_model is not None else None
    if cur_c is not None and best_c is not None and cur_c >= best_c:
        out["message"] = "Your model %s still scores at least as high as %s. Keeping it." % (cur_name, best_name)
        return out
    out["switch"] = True
    out["message"] = "A stronger model for your computer came out: %s -> %s. Switch?" % (cur_name, best_name)
    return out


def plan(st, items, hw):
    cur_m, cur_ref = installed_model(st, items)
    # compare with the same kind: an original with originals, an uncensored model with uncensored ones
    kind = getattr(cur_m, "kind", None) or "uncensored"
    try:
        ranked = fit.rank(items, hw, device="computer", kind=kind)
        picked = fit.pick(items, hw, kind=kind) or {}
    except TypeError:
        ranked = fit.rank(items, hw)
        picked = fit.pick(items, hw) or {}
    best = entry_parts(picked.get("pick") if isinstance(picked, dict) else picked, hw)
    return diff(cur_m, cur_ref, best, ranked)


# ------------------------------------------------------------------ switch

def switch(best, hw, assume_yes, old_ref=None):
    m, quant, size, _ = best
    ref = ollama.ref_for(ollama.mattr(m, "hf_repo"), quant)
    if not ollama.ensure_installed(assume_yes) or not ollama.start_server():
        ui.err("Ollama is not available.")
        return False
    if not ollama.pull(ref, size, assume_yes):
        return False
    num_ctx = fit.num_ctx_for(hw.get("budget_gb") or 0, size or 0, m if hasattr(m, "quants") else None, quant)
    if not modelfile.create_my_ai(ref, num_ctx):
        return False

    def f(st):
        st["model"] = {"id": ollama.mattr(m, "id"), "name": ollama.mattr(m, "name"), "ref": ref,
                       "quant": quant, "size_gb": size, "ugi": ollama.mattr(m, "ugi"),
                       "natint": ollama.mattr(m, "natint"), "num_ctx": num_ctx}
    ollama._update_state(f)
    ui.ok("my-ai now runs %s (%s, %.1f GB)." % (ollama.mattr(m, "name"), quant, size or 0))
    ui.info(modelfile.context_note(num_ctx))
    tps = ollama.speed_test(modelfile.MY_AI)
    if tps:
        ui.info("Speed: %.1f tokens/s" % tps)
    st = ollama._load_state()
    if old_ref and not ollama.same_model(old_ref, ref) and old_ref in (st.get("pulled") or []) \
            and ollama.has_local(old_ref):
        if ui.ask_yes_no("Remove the old model %s to free disk space?" % old_ref, default=False):
            if ollama.remove_model(old_ref):
                def g(s):
                    s["pulled"] = [r for r in (s.get("pulled") or []) if r != old_ref]
                ollama._update_state(g)
                ui.ok("Removed %s." % old_ref)
    return True


def cmd(args, hw, models):
    js = ollama.is_json(args)
    if not js:
        ui.info("Downloading the newest model list...")
    try:
        data, items, url = fetch()
    except UpdateError as e:
        return ollama.fail(js, "Could not update the model list (kept the old one): %s" % e)
    path = save(data)
    if url == PRIMARY_URL:
        save_status()
    items = models_mod.drop_missing(items, path)
    computers = sum(1 for m in items if ollama.mattr(m, "device", "computer") == "computer")
    phones = sum(1 for m in items if ollama.mattr(m, "device") == "phone")
    st = ollama._load_state()
    result = plan(st, items, hw)
    if js:
        out = {"ok": True, "source": url, "path": str(path), "count": len(items),
               "computer": computers, "phone": phones, "updated_at": int(time.time())}
        out.update(result)
        if result["switch"] and result["best"]:
            out["switch_command"] = "uai install %s --yes" % result["best"]["id"]
        ui.print_json(out)
        return 0
    ui.ok("Model list updated: %d models (%d for computers, %d for phones)." % (len(items), computers, phones))
    if not result["switch"]:
        ui.info(result["message"])
        return 0
    if getattr(args, "profile", None):
        ui.info(result["message"].replace(" Switch?", ""))
        ui.info("Simulated hardware (--profile), so nothing is installed.")
        return 0
    if not ui.ask_yes_no(result["message"], default=True, assume_yes=ollama.is_yes(args)):
        ui.info("Kept your current model.")
        return 0
    best = entry_parts((fit.pick(items, hw) or {}).get("pick"), hw)
    return 0 if switch(best, hw, ollama.is_yes(args), (result.get("current") or {}).get("ref")) else 1
