"""Does a model fit this computer, and which one should we pick?

Rules (see SPEC.md):
  * quant ladder Q4_K_M, Q3_K_M, IQ3_M, Q2_K: take the first that fits
  * fits: size + 1 GB (compute buffers, vision part) + chat memory for 8K tokens <= budget
    AND free disk >= size + 5 GB. Chat memory (KV cache) comes from the model's real GGUF
    metadata (uai/kv.py). Until we have read it (offline, or a model outside the top few):
    size + 1.5 GB, and num_ctx from the memory left (budget - size - 1.5).
  * slow (gpu mode only): the same need <= VRAM + 50% of RAM, so part of it runs on the CPU
  * num_ctx: the largest of 64K, 32K, 16K, 8K whose chat memory still fits
  * composite = 0.5 * percentile(ugi) + 0.5 * percentile(natint) within the device list
  * pick skips the bottom 25% NatInt unless nothing else fits; near tie (0.02): vision wins;
    unscored last; pick + 2 backups + reasons
"""

import json
import urllib.error
import urllib.parse
import urllib.request

from uai import kv
from uai import models as models_mod
from uai.models import Model

LADDER = ("Q4_K_M", "Q3_K_M", "IQ3_M", "Q2_K")
OVERHEAD_GB = 1.5          # without a model to size the chat memory for
BASE_OVERHEAD_GB = 1.0     # with one: compute buffers and the vision part, chat memory on top
MIN_CTX = 8192
CTX_STEPS = (65536, 32768, 16384, 8192)
PREFETCH = 6               # models whose real chat memory pick() reads from Hugging Face
DISK_SPARE_GB = 5.0
SLOW_RAM_SHARE = 0.5
NEAR_TIE = 0.02
WEAK_NATINT = 0.25
HF_API = "https://huggingface.co/api/models/%s?blobs=true"
HF_TIMEOUT = 10
_EPS = 1e-9
_LABEL_ORDER = ("fits", "slow", "no")


def _n(x):
    """1.0 -> '1', 5.55 -> '5.6' for messages."""
    return ("%.1f" % x).rstrip("0").rstrip(".") if x is not None else "?"


# ---------------------------------------------------------------- one model

def _vram(hw):
    v = hw.get("vram_gb")
    if v:
        return float(v)
    return float(sum((g.get("vram_gb") or 0) for g in hw.get("gpus") or [] if g.get("vendor") != "apple"))


def disk_ok(size_gb, hw):
    free = hw.get("free_disk_gb")
    if free is None:
        return True  # unknown disk: do not block on it
    return float(free) + _EPS >= size_gb + DISK_SPARE_GB


def need_gb(size_gb, model=None, quant=None, num_ctx=MIN_CTX):
    """Memory a model needs: file + overhead (+ chat memory for num_ctx tokens when the model is known)."""
    if model is None or not kv.is_known(model, quant):
        return size_gb + OVERHEAD_GB
    return size_gb + BASE_OVERHEAD_GB + kv.gb_for(model, quant, num_ctx)


def label_for(size_gb, hw, model=None, quant=None):
    """'fits' | 'slow' | 'no' for one file size on this hardware."""
    if size_gb is None:
        return "no"
    if not disk_ok(size_gb, hw):
        return "no"
    need = need_gb(size_gb, model, quant)
    if need <= float(hw.get("budget_gb") or 0) + _EPS:
        return "fits"
    if hw.get("mode") == "gpu":
        limit = _vram(hw) + SLOW_RAM_SHARE * float(hw.get("ram_gb") or 0)
        if need <= limit + _EPS:
            return "slow"
    return "no"


def _candidates(model):
    """(quant, size) to try in order: the ladder; if the model has none of those, its own quants, biggest first."""
    q = {k: v for k, v in (model.quants or {}).items() if v}
    ladder = [(k, q[k]) for k in LADDER if k in q]
    if ladder:
        return ladder
    return sorted(q.items(), key=lambda kv: -kv[1])


def best_quant(model, hw):
    """(quant, size_gb, label). First ladder quant that fits; else the first that runs slowly; else (None, None, 'no')."""
    cands = _candidates(model)
    for quant, size in cands:
        if label_for(size, hw, model, quant) == "fits":
            return quant, size, "fits"
    for quant, size in cands:
        if label_for(size, hw, model, quant) == "slow":
            return quant, size, "slow"
    return None, None, "no"


def smallest(model):
    sizes = [v for v in (model.quants or {}).values() if v]
    return min(sizes) if sizes else None


def why_not(model, hw):
    """Short human reason a model does not fit."""
    small = smallest(model)
    if small is None:
        return "file size unknown"
    if not disk_ok(small, hw):
        return "needs %s GB of free disk, you have %s GB" % (_n(small + DISK_SPARE_GB), _n(hw.get("free_disk_gb")))
    q = next((k for k, v in (model.quants or {}).items() if v == small), None)
    return "needs about %s GB of memory, your budget is %s GB" % (_n(need_gb(small, model, q)), _n(hw.get("budget_gb")))


def num_ctx_for(budget_gb, size_gb, model=None, quant=None):
    """Context length. With a model: the largest step whose chat memory fits the budget.
    Without one: from memory left after the weights (left = budget - size - 1.5)."""
    if budget_gb is None or size_gb is None:
        return 8192
    if model is not None and kv.is_known(model, quant):
        for ctx in CTX_STEPS:
            if need_gb(size_gb, model, quant, ctx) <= float(budget_gb) + _EPS:
                return ctx
        return MIN_CTX
    left = float(budget_gb) - float(size_gb) - OVERHEAD_GB
    if left < 1 - _EPS:
        return 8192
    if left < 3 - _EPS:
        return 16384
    if left < 6 - _EPS:
        return 32768
    return 65536


# ---------------------------------------------------------------- ranking

def _percentiles(values):
    """Percentile 0..1 of each value among the non-None ones (ties share the average rank)."""
    scored = sorted(v for v in values if v is not None)
    n = len(scored)
    out = []
    for v in values:
        if v is None:
            out.append(None)
            continue
        if n == 1:
            out.append(1.0)
            continue
        below = sum(1 for x in scored if x < v)
        equal = sum(1 for x in scored if x == v)
        out.append((below + (equal - 1) / 2.0) / (n - 1))
    return out


def _order(entries):
    """Composite high to low, unscored last; near ties (<= 0.02) go to the vision model."""
    scored = [e for e in entries if e["composite"] is not None]
    unscored = [e for e in entries if e["composite"] is None]
    scored.sort(key=lambda e: (-e["composite"], -(e["model"].params_b or 0), e["model"].name.lower()))
    changed = True
    while changed:
        changed = False
        for i in range(len(scored) - 1):
            a, b = scored[i], scored[i + 1]
            if b["model"].vision and not a["model"].vision and a["composite"] - b["composite"] <= NEAR_TIE + _EPS:
                scored[i], scored[i + 1] = b, a
                changed = True
    unscored.sort(key=lambda e: (not e["model"].vision, -(e["model"].params_b or 0), e["model"].name.lower()))
    return scored + unscored


KINDS = ("uncensored", "original")


def rank(models, hw, device="computer", kind="uncensored"):
    """All models of one device, best first: fits, then slow, then no; each by composite.

    Each entry: {model, quant, size_gb, label, composite, ugi_pct, natint_pct}.
    device=None or "all" ranks every model together. kind: "uncensored" (default), "original"
    (the makers' own models) or None/"all" for both. Percentiles are taken within each kind, so an
    uncensored model is compared with other uncensored models and an original with other originals.
    """
    pool = [m for m in models if (device in (None, "all") or m.device == device)
            and (kind in (None, "all") or m.kind == kind)]
    pu, pn = [None] * len(pool), [None] * len(pool)
    for k in KINDS:
        idx = [i for i, m in enumerate(pool) if m.kind == k]
        for i, u, n in zip(idx, _percentiles([pool[i].ugi for i in idx]), _percentiles([pool[i].natint for i in idx])):
            pu[i], pn[i] = u, n
    entries = []
    for m, u, n in zip(pool, pu, pn):
        quant, size, label = best_quant(m, hw)
        if u is None and n is None:
            comp = None
        else:
            comp = round(0.5 * (u or 0.0) + 0.5 * (n or 0.0), 4)  # a missing score counts as bottom
        entries.append({"model": m, "quant": quant, "size_gb": size, "label": label, "composite": comp,
                        "ugi_pct": None if u is None else round(u, 4),
                        "natint_pct": None if n is None else round(n, 4)})
    out = []
    for lab in _LABEL_ORDER:
        out += _order([e for e in entries if e["label"] == lab])
    return out


def _weak(e):
    return e["natint_pct"] is not None and e["natint_pct"] < WEAK_NATINT - _EPS


def _beats(pct):
    return int(round((pct or 0) * 100))


def prefetch_kv(models, hw, limit=PREFETCH, kind="uncensored"):
    """Read the real chat memory of the strongest models whose file fits, from their GGUF headers
    on Hugging Face (in parallel, cached in ~/.uncensored-ai/kv.json)."""
    budget = float(hw.get("budget_gb") or 0)
    todo = []
    for e in rank(models, hw, "computer", kind):
        m = e["model"]
        if not m.hf_repo or e["composite"] is None:
            continue
        quant = next((q for q, s in _candidates(m) if s + BASE_OVERHEAD_GB <= budget + _EPS and disk_ok(s, hw)), None)
        if quant is None:
            continue
        todo.append((e["composite"], m, quant))
    todo.sort(key=lambda t: -t[0])
    todo = [(m, q) for _, m, q in todo if not kv.is_known(m, q) and not kv.failed(m, q)][:limit]
    if not todo:
        return 0
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(todo)) as ex:
        found = list(ex.map(lambda mq: kv.lookup(*mq), todo))
    return sum(1 for f in found if f)


def pick(models, hw, online=False, kind="uncensored"):
    """{'pick': entry|None, 'backups': [entry, entry], 'reasons': [str], 'skipped': [model ids]}.

    online=True first reads the real chat memory of the top models from Hugging Face (prefetch_kv),
    so the pick and its context fit fully in memory. kind="original" picks among the makers' own models."""
    if online:
        # Read the real chat memory of the strongest candidates. A real value can drop a model,
        # so repeat until the top 3 that fit are all checked (or nothing more can be read).
        for _ in range(8):
            top = [e for e in rank(models, hw, "computer", kind) if e["label"] == "fits"][:3]
            if all(kv.is_known(e["model"], e["quant"]) for e in top) or not prefetch_kv(models, hw, kind=kind):
                break
    entries = rank(models, hw, "computer", kind)
    pool = [e for e in entries if e["label"] == "fits"]
    slow_only = False
    if not pool:
        pool = [e for e in entries if e["label"] == "slow"]
        slow_only = bool(pool)
    if not pool:
        reasons = ["Nothing in the list fits this computer." if entries else
                   ("The list has no %s models yet." % ("original" if kind == "original" else "uncensored"))]
        sizes = [smallest(e["model"]) for e in entries if smallest(e["model"])]
        if sizes:
            reasons.append("The smallest model needs about %s GB of memory, your budget is %s GB."
                           % (_n(min(sizes) + BASE_OVERHEAD_GB), _n(hw.get("budget_gb"))))
        return {"pick": None, "backups": [], "reasons": reasons, "skipped": []}

    scored = [e for e in pool if e["composite"] is not None]
    unscored = [e for e in pool if e["composite"] is None]
    strong = _order([e for e in scored if not _weak(e)])
    weak = _order([e for e in scored if _weak(e)])
    order = strong + weak + unscored
    top, backups = order[0], order[1:3]

    # Weak-NatInt models that would have won on composite alone.
    skipped = [e for e in weak if top in strong and e["composite"] > top["composite"]]
    reasons = _pick_reasons(top, hw, scored, skipped, slow_only)
    return {"pick": top, "backups": backups, "reasons": reasons, "skipped": [e["model"].id for e in skipped]}


def pick_both(models, hw, online=False):
    """The best uncensored model and the best original (the maker's own) that fit, side by side.

    {'uncensored': pick(...), 'original': pick(...), 'difference': [str]}"""
    u = pick(models, hw, online, "uncensored")
    o = pick(models, hw, online, "original")
    return {"uncensored": u, "original": o, "difference": difference(u.get("pick"), o.get("pick"))}


def difference(u_entry, o_entry):
    """Plain lines on how the two picks differ, from their real scores only."""
    if not u_entry or not o_entry:
        return []
    u, o = u_entry["model"], o_entry["model"]
    out = []
    if u.w10 is not None and o.w10 is not None:
        out.append("Hard questions answered: uncensored %s of 10, original %s of 10." % (_n(u.w10), _n(o.w10)))
    if u.ugi is not None and o.ugi is not None:
        better = "uncensored" if u.ugi > o.ugi else "original"
        out.append("Answers freely (UGI): uncensored %s, original %s, so the %s one holds back less."
                   % (_n(u.ugi), _n(o.ugi), better) if u.ugi != o.ugi else "Answers freely (UGI): both %s." % _n(u.ugi))
    if u.natint is not None and o.natint is not None:
        if u.natint == o.natint:
            out.append("Knows and reasons (NatInt): both %s." % _n(u.natint))
        else:
            better = "uncensored" if u.natint > o.natint else "original"
            out.append("Knows and reasons (NatInt): uncensored %s, original %s, so the %s one is a bit sharper."
                       % (_n(u.natint), _n(o.natint), better))
    if u.base and o.base and u.base == o.base:
        out.append("Both are %s: the uncensored one is the same model with its refusals removed%s."
                   % (u.base, (" by " + u.author) if u.author else ""))
    return out


def _pick_reasons(top, hw, scored, skipped, slow_only):
    m = top["model"]
    r = []
    if slow_only:
        r.append("Nothing fits fully in GPU memory, so this runs partly on the CPU (slower).")
    else:
        r.append("Strongest model in the list that fits your %s GB budget." % _n(hw.get("budget_gb")))
    if top["composite"] is not None:
        parts = []
        if m.ugi is not None:
            parts.append("UGI %s (beats %d%% of the list on uncensored answers)" % (_n(m.ugi), _beats(top["ugi_pct"])))
        if m.natint is not None:
            parts.append("NatInt %s (beats %d%% on general smarts)" % (_n(m.natint), _beats(top["natint_pct"])))
        if parts:
            r.append("Scores: " + ", ".join(parts) + ".")
    else:
        r.append("No leaderboard scores yet for the models that fit, so this is a best guess by size.")
    ctx = num_ctx_for(hw.get("budget_gb"), top["size_gb"], m, top["quant"])
    r.append("%s is %s GB; with chat memory for %d tokens of context it needs about %s GB of your %s GB."
             % (top["quant"], _n(top["size_gb"]), ctx, _n(need_gb(top["size_gb"], m, top["quant"], ctx)),
                _n(hw.get("budget_gb"))))
    if top["quant"] != LADDER[0]:
        r.append("Uses the smaller %s file so it fits; answers are a bit less sharp than %s." % (top["quant"], LADDER[0]))
    if skipped:
        r.append("Skipped %s: higher UGI but weak at reasoning (bottom 25%% NatInt)."
                 % ", ".join(e["model"].name for e in skipped[:3]))
    if m.vision:
        rivals = [e for e in scored if not e["model"].vision and e is not top and e["composite"] is not None
                  and top["composite"] is not None and e["composite"] > top["composite"]
                  and e["composite"] - top["composite"] <= NEAR_TIE + _EPS and not _weak(e)]
        if rivals:
            r.append("Near tie with %s: picked this one because it can also read images." % rivals[0]["model"].name)
        else:
            r.append("It can also read images.")
    return r


# ---------------------------------------------------------------- Hugging Face lookup

class LookupFailed(Exception):
    """kind: 'offline' | 'not_found' | 'error'"""

    def __init__(self, kind, message):
        Exception.__init__(self, message)
        self.kind = kind


def sizes_from_siblings(siblings):
    """HF API 'siblings' -> ({QUANT: gb}, {QUANT: first file}). Split GGUF parts are added up."""
    total, files = {}, {}
    for s in siblings or []:
        if not isinstance(s, dict):
            continue
        name = s.get("rfilename") or s.get("path") or ""
        base = name.replace("\\", "/").rsplit("/", 1)[-1]
        if not base.lower().endswith(".gguf") or base.lower().startswith("mmproj"):
            continue
        quant = models_mod.quant_from_text(base)
        if not quant:
            continue
        size = s.get("size")
        if size is None and isinstance(s.get("lfs"), dict):
            size = s["lfs"].get("size")
        if not size:
            continue
        total[quant] = total.get(quant, 0) + int(size)
        files.setdefault(quant, name)
    return {q: round(b / 1e9, 2) for q, b in total.items()}, files


def hf_lookup(repo, timeout=HF_TIMEOUT):
    """GGUF sizes of a Hugging Face repo. Raises LookupFailed."""
    url = HF_API % urllib.parse.quote(repo, safe="/")
    req = urllib.request.Request(url, headers={"User-Agent": "uai-cli", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            raise LookupFailed("not_found", "%s was not found on Hugging Face (or it is private)" % repo)
        raise LookupFailed("error", "Hugging Face answered HTTP %s" % e.code)
    except (urllib.error.URLError, OSError) as e:
        raise LookupFailed("offline", "could not reach Hugging Face (%s)" % getattr(e, "reason", e))
    except ValueError:
        raise LookupFailed("error", "Hugging Face sent something that is not JSON")
    sizes, files = sizes_from_siblings(data.get("siblings") if isinstance(data, dict) else None)
    return {"quants": sizes, "files": files, "id": (data or {}).get("id") or repo}


# ---------------------------------------------------------------- fit "<anything>"

def closest_fit(model, models, hw):
    """Best fitting computer model, same family first. None if nothing fits."""
    kind = model.kind if model is not None else "uncensored"
    fitting = [e for e in rank(models, hw, "computer", kind) if e["label"] == "fits"
               and (model is None or e["model"].id != model.id)]
    if not fitting:
        return None
    fam = (model.family or "").lower() if model else ""
    same = [e for e in fitting if fam and (e["model"].family or "").lower() == fam and not _weak(e)]
    if same:
        return same[0]
    p = pick(models, hw, kind=kind)["pick"]
    if p is not None and p["label"] == "fits" and (model is None or p["model"].id != model.id):
        return p
    return fitting[0]


def _verdict(model, quant, size, label, hw):
    name = model.name
    if label == "fits":
        return "Fits: %s %s (%s GB) fits your %s GB budget." % (name, quant, _n(size), _n(hw.get("budget_gb")))
    if label == "slow":
        return ("Runs, but slowly: %s %s (%s GB) needs about %s GB with its chat memory, more than the %s GB "
                "your GPU has free, so part of it runs on the CPU."
                % (name, quant, _n(size), _n(need_gb(size, model, quant)), _n(hw.get("budget_gb"))))
    if not model.quants:
        return "Does not fit: %s has no GGUF file sizes we can check." % name
    return "Does not fit: %s %s." % (name, why_not(model, hw))


def fit_query(query, models, hw, online=True):
    """Check anything a person pastes: list name/id, "ollama run hf.co/org/repo:Q", "hf.co/org/repo:Q", "org/repo".

    Returns a dict: query, found, source ("list" | "huggingface" | None), model (Model|None), repo,
    requested_quant, quant, size_gb, label ("fits" | "slow" | "no" | "unknown" | "not_found"),
    ref, num_ctx, verdict, notes [str], alternative (rank entry|None), suggestions [names].
    """
    raw = (query or "").strip()
    repo, req_quant = models_mod.parse_ref(raw)
    res = {"query": raw, "found": False, "source": None, "model": None, "repo": repo,
           "requested_quant": req_quant, "requested_label": None, "quant": None, "size_gb": None, "label": "not_found",
           "ref": None, "num_ctx": None, "verdict": "", "notes": [], "alternative": None, "suggestions": []}

    model = models_mod.find(raw, models) if raw else None
    if model is not None:
        res["source"] = "list"
    elif repo and online:
        try:
            info = hf_lookup(repo)
        except LookupFailed as e:
            res["notes"].append(str(e))
            if e.kind == "not_found":
                res["verdict"] = "Not found: %s is not on Hugging Face." % repo
                res["alternative"] = closest_fit(None, models, hw)
                return res
        else:
            short = repo.split("/")[-1]
            model = Model(id=repo, name=short, family=models_mod._family_from_name(short), device="computer",
                          params_b=models_mod._params_from_name(short), hf_repo=repo,
                          quants=info["quants"], files=info["files"])
            res["source"] = "huggingface"

    if model is None and repo:
        quant = req_quant or LADDER[0]
        res.update(label="unknown", quant=quant, ref="hf.co/%s:%s" % (repo, quant))
        res["verdict"] = ("Size unknown: %s is not in our list and Hugging Face could not be reached to read "
                          "the file sizes." % repo)
        res["alternative"] = closest_fit(None, models, hw)
        return res
    if model is None:
        res["verdict"] = "Not found: %r is not in the list. Paste the Copy command from the site, or an org/repo name." % raw
        res["suggestions"] = models_mod.suggestions(raw, models)
        return res

    res["found"] = True
    res["model"] = model
    res["repo"] = model.hf_repo or repo
    quant, size, label = best_quant(model, hw)

    if req_quant:
        rsize = (model.quants or {}).get(req_quant)
        rlabel = label_for(rsize, hw, model, req_quant) if rsize else "unknown"
        res["requested_label"] = rlabel
        if rlabel == "fits" or (rlabel == "slow" and label != "fits"):
            quant, size, label = req_quant, rsize, rlabel
        elif rlabel == "unknown":
            res["notes"].append("No size known for %s, so it was checked with %s instead." % (req_quant, quant or "the ladder"))
        elif quant:
            res["notes"].append("%s (%s GB) is too big for this computer, so %s was checked instead."
                                % (req_quant, _n(rsize), quant))

    if model.hf_repo and not model.quants and res["source"] == "huggingface":
        res.update(label="no", verdict="Does not fit Ollama: no GGUF files found in %s. Ollama needs GGUF." % model.hf_repo)
        res["alternative"] = closest_fit(model, models, hw)
        return res

    res["label"] = label
    if quant:
        res.update(quant=quant, size_gb=size, ref=model.ref(quant) or None,
                   num_ctx=num_ctx_for(hw.get("budget_gb"), size, model, quant))
    res["verdict"] = _verdict(model, quant, size, label, hw)
    if label != "fits":
        res["alternative"] = closest_fit(model, models, hw)
    return res


# ---------------------------------------------------------------- JSON helpers

def entry_dict(entry, hw=None):
    """A rank entry as plain JSON-ready data."""
    if entry is None:
        return None
    m = entry["model"]
    d = m.to_dict()
    quant, size = entry.get("quant"), entry.get("size_gb")
    d.update({
        "quant": quant,
        "size_gb": size,
        "label": entry.get("label"),
        "composite": entry.get("composite"),
        "ugi_pct": entry.get("ugi_pct"),
        "natint_pct": entry.get("natint_pct"),
        "ref": m.ref(quant) if quant and m.hf_repo else None,
        "ollama_cmd": ("ollama run " + m.ref(quant)) if quant and m.hf_repo else None,
        "install_cmd": "uai install %s --yes" % (m.id if " " not in m.id else '"%s"' % m.id),
    })
    if hw is not None:
        d["num_ctx"] = num_ctx_for(hw.get("budget_gb"), size, m, entry.get("quant")) if size else None
        if entry.get("label") == "no":
            d["why_not"] = why_not(m, hw)
    return d


def fit_dict(res, hw=None):
    """fit_query() result as plain JSON-ready data."""
    out = dict(res)
    m = res.get("model")
    out["model"] = m.to_dict() if m is not None else None
    out["alternative"] = entry_dict(res.get("alternative"), hw)
    if out.get("ref"):
        out["ollama_cmd"] = "ollama run " + out["ref"]
        target = m.id if (m is not None and res.get("source") == "list") else out["ref"]
        out["install_cmd"] = "uai install %s --yes" % (target if " " not in target else '"%s"' % target)
    return out

