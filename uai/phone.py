"""uai phone ["<phone model or RAM GB>"]: the best phone model from the list for PocketPal AI.

Rule: biggest quant whose file is at most 45% of RAM on iPhone, 50% on Android.
The repo always comes from the model list, never guessed. The GGUF file name is shown
only when the list or the Hugging Face API gives it.
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request

from uai import ollama, ui

SITE = "https://0xcodila.com/uncensored-ai/"
SHARE = {"ios": 0.45, "android": 0.50}
HF_API = "https://huggingface.co/api/models/"

# Smallest RAM (GB) of common phones. Variants with more RAM exist for some.
PHONES = {
    # iPhone
    "iphone xr": 3, "iphone xs": 4, "iphone xs max": 4,
    "iphone 11": 4, "iphone 11 pro": 4, "iphone 11 pro max": 4,
    "iphone se 2": 3, "iphone se 2020": 3, "iphone se 3": 4, "iphone se 2022": 4,
    "iphone 12 mini": 4, "iphone 12": 4, "iphone 12 pro": 6, "iphone 12 pro max": 6,
    "iphone 13 mini": 4, "iphone 13": 4, "iphone 13 pro": 6, "iphone 13 pro max": 6,
    "iphone 14": 6, "iphone 14 plus": 6, "iphone 14 pro": 6, "iphone 14 pro max": 6,
    "iphone 15": 6, "iphone 15 plus": 6, "iphone 15 pro": 8, "iphone 15 pro max": 8,
    "iphone 16e": 8, "iphone 16": 8, "iphone 16 plus": 8, "iphone 16 pro": 8, "iphone 16 pro max": 8,
    "iphone 17": 8, "iphone air": 12, "iphone 17 pro": 12, "iphone 17 pro max": 12,
    # Google Pixel
    "pixel 6": 8, "pixel 6 pro": 12, "pixel 6a": 6,
    "pixel 7": 8, "pixel 7 pro": 12, "pixel 7a": 8,
    "pixel 8": 8, "pixel 8 pro": 12, "pixel 8a": 8,
    "pixel 9": 12, "pixel 9 pro": 16, "pixel 9 pro xl": 16, "pixel 9 pro fold": 16, "pixel 9a": 8,
    "pixel 10": 12, "pixel 10 pro": 16, "pixel 10 pro xl": 16,
    # Samsung Galaxy S
    "s21": 8, "s21 plus": 8, "s21 ultra": 12,
    "s22": 8, "s22 plus": 8, "s22 ultra": 8,
    "s23": 8, "s23 plus": 8, "s23 ultra": 8, "s23 fe": 8,
    "s24": 8, "s24 plus": 12, "s24 ultra": 12, "s24 fe": 8,
    "s25": 12, "s25 plus": 12, "s25 ultra": 12, "s25 edge": 12,
    # OnePlus
    "oneplus 12": 12, "oneplus 13": 12,
}
ANDROID_WORDS = ("android", "pixel", "galaxy", "samsung", "oneplus", "xiaomi", "redmi", "poco", "motorola",
                 "moto", "nothing", "oppo", "vivo", "realme", "honor", "huawei", "xperia", "sony", "nokia",
                 "asus", "rog", "zenfone", "s21", "s22", "s23", "s24", "s25")
IOS_WORDS = ("iphone", "ios", "apple")


def add_arguments(p):
    p.add_argument("phone", nargs="*", help='phone model or RAM, e.g. "iPhone 15 Pro" or "8"')
    p.add_argument("--table", action="store_true",
                   help="best model for 4, 6, 8, 12 and 16 GB phones, iPhone and Android (used for PHONE.md)")


# ------------------------------------------------------------------ parsing

def normalize_name(text):
    t = (text or "").lower().replace("+", " plus ")
    t = re.sub(r"[^a-z0-9. ]+", " ", t)
    t = re.sub(r"\b(apple|google|samsung|galaxy)\b", " ", t)
    t = re.sub(r"\bse\s*\(?(2nd|second)\s*gen(eration)?\)?", "se 2", t)
    t = re.sub(r"\bse\s*\(?(3rd|third)\s*gen(eration)?\)?", "se 3", t)
    t = re.sub(r"\bone\s*plus\b", "oneplus", t)
    return " ".join(t.split())


def platform_of(text):
    t = (text or "").lower()
    if any(w in t for w in IOS_WORDS):
        return "ios"
    if any(re.search(r"\b%s" % re.escape(w), t) for w in ANDROID_WORDS):
        return "android"
    return None


def lookup_phone(text):
    """(table key, ram_gb) for the longest table name the text starts with, or (None, None)."""
    t = normalize_name(text)
    best = None
    for key in PHONES:
        if t == key or t.startswith(key + " "):
            if best is None or len(key) > len(best):
                best = key
    return (best, PHONES[best]) if best else (None, None)


def ram_from_text(text):
    """RAM in GB if the text clearly gives it ('8', '8 GB', '12gb ram', 'ram 6'), else None."""
    t = (text or "").lower().strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:gb|g|gib)?\s*(?:ram)?", t)
    if not m:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(?:gb|gib|g)\b", t) or re.search(r"\bram\s*:?\s*(\d+(?:\.\d+)?)", t)
    if not m:
        return None
    v = float(m.group(1))
    return v if 1 <= v <= 64 else None


def parse_query(text):
    """dict(name, ram_gb, platform, known) from a phone name or RAM text."""
    key, ram = lookup_phone(text)
    explicit = None
    t = (text or "").lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:gb|gib|g)\s*(?:of\s*)?ram\b", t) or re.search(r"\bram\s*:?\s*(\d+(?:\.\d+)?)", t)
    if m:
        explicit = float(m.group(1))
    if key:
        plat = "ios" if key.startswith("iphone") else "android"
        return {"name": key, "ram_gb": explicit or float(ram), "platform": plat, "known": True}
    ram = explicit or ram_from_text(text)
    return {"name": (text or "").strip() or None, "ram_gb": ram, "platform": platform_of(text), "known": False}


def model_budget(ram_gb, platform):
    share = SHARE.get(platform or "", SHARE["ios"])
    return round(float(ram_gb) * share, 2)


# ------------------------------------------------------------------ choosing

def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _percentile(values, v):
    if v is None or not values:
        return None
    below = sum(1 for x in values if x < v)
    equal = sum(1 for x in values if x == v)
    return (below + 0.5 * equal) / len(values)


def biggest_quant(model, limit_gb):
    """(quant, size_gb) of the biggest file <= limit_gb, or (None, None)."""
    best = (None, None)
    for q, s in (ollama.mattr(model, "quants") or {}).items():
        s = _num(s)
        if s is not None and s <= limit_gb and (best[1] is None or s > best[1]):
            best = (q, s)
    return best


def choose(models, limit_gb):
    """Phone models that fit, best first: list of dict(model, quant, size_gb, composite)."""
    phones = [m for m in models or [] if ollama.mattr(m, "device") == "phone" and ollama.mattr(m, "hf_repo")]
    ugis = [_num(ollama.mattr(m, "ugi")) for m in phones if _num(ollama.mattr(m, "ugi")) is not None]
    nats = [_num(ollama.mattr(m, "natint")) for m in phones if _num(ollama.mattr(m, "natint")) is not None]
    out = []
    for m in phones:
        q, s = biggest_quant(m, limit_gb)
        if not q:
            continue
        pu = _percentile(ugis, _num(ollama.mattr(m, "ugi")))
        pn = _percentile(nats, _num(ollama.mattr(m, "natint")))
        comp = None if pu is None and pn is None else 0.5 * (pu or 0) + 0.5 * (pn or 0)
        out.append({"model": m, "quant": q, "size_gb": s, "composite": comp})
    out.sort(key=lambda e: (e["composite"] is None, -(e["composite"] or 0),
                            -(_num(ollama.mattr(e["model"], "params_b")) or 0), -e["size_gb"]))
    return out


# ------------------------------------------------------------------ GGUF file name

def gguf_file_for(quant, filenames):
    """The single GGUF file for `quant` among repo file names, or None if unclear."""
    q = (quant or "").lower()
    cands = [f for f in filenames or [] if f.lower().endswith(".gguf") and "mmproj" not in f.lower()
             and re.search(r"[-_.]%s\.gguf$" % re.escape(q), f.lower())]
    if len(cands) > 1:
        cands = [f for f in cands if "-of-" not in f.lower()] or cands
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        return sorted(cands, key=len)[0]
    return None


def hf_files(repo, timeout=10):
    url = HF_API + urllib.parse.quote(repo, safe="/")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "uncensored-ai"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        return None
    return [s.get("rfilename") for s in data.get("siblings", []) if s.get("rfilename")]


def known_file(model, quant, online=True):
    files = ollama.mattr(model, "files")
    if isinstance(files, dict) and files.get(quant):
        return files[quant]
    if not online:
        return None
    names = hf_files(ollama.mattr(model, "hf_repo"))
    return gguf_file_for(quant, names) if names else None


# ------------------------------------------------------------------ output

def steps(platform, repo, quant, filename):
    store = {"ios": "the App Store", "android": "Google Play"}.get(platform, "the App Store (iPhone) or Google Play (Android)")
    file_txt = filename or "the file whose name ends in %s.gguf" % quant
    return [
        "Install PocketPal AI from %s." % store,
        "Open PocketPal AI, tap the menu (☰), go to Models, tap + and add a model from Hugging Face.",
        "Search for %s and download %s." % (repo, file_txt),
        "Tap Load and start chatting. It runs on the phone, offline.",
    ]


def _entry_json(e, filename=None):
    m = e["model"]
    return {"id": ollama.mattr(m, "id"), "name": ollama.mattr(m, "name"), "hf_repo": ollama.mattr(m, "hf_repo"),
            "quant": e["quant"], "size_gb": e["size_gb"], "file": filename,
            "ugi": ollama.mattr(m, "ugi"), "natint": ollama.mattr(m, "natint"), "vision": ollama.mattr(m, "vision")}


def _ask_details(info):
    if info["ram_gb"] is None:
        ans = ui.ask("How much RAM does the phone have, in GB? (for example 8): ")
        info["ram_gb"] = ram_from_text(ans or "")
    if info["platform"] is None and info["ram_gb"] is not None:
        ans = (ui.ask("iPhone or Android? (i/a): ") or "").strip().lower()
        info["platform"] = "ios" if ans.startswith("i") else "android" if ans.startswith("a") else None
    return info


TABLE_RAM = (4, 6, 8, 12, 16)


def table(models, online=True, ram_list=TABLE_RAM):
    """Rows for every RAM size and platform: the same pick as `uai phone <RAM>`.

    file is the exact GGUF name from the list or Hugging Face; file_verified is False when it
    could not be checked (offline) and the name follows the repo's usual <name>.<QUANT>.gguf pattern.
    """
    rows, cache = [], {}
    for plat in ("ios", "android"):
        for ram in ram_list:
            limit = model_budget(ram, plat)
            ranked = choose(models, limit)
            row = {"platform": plat, "ram_gb": ram, "limit_gb": limit, "pick": None}
            if ranked:
                best = ranked[0]
                m = best["model"]
                key = (ollama.mattr(m, "hf_repo"), best["quant"])
                if key not in cache:
                    cache[key] = known_file(m, best["quant"], online=online)
                fname, verified = cache[key], True
                if not fname:
                    fname, verified = "%s.%s.gguf" % (ollama.mattr(m, "name"), best["quant"]), False
                row["pick"] = dict(_entry_json(best, fname), file_verified=verified)
            rows.append(row)
    return rows


def table_markdown(rows):
    out = ["| Phone | RAM | Max file | Best model | Hugging Face repo | File | Size | Reads images |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        plat = "iPhone" if r["platform"] == "ios" else "Android"
        p = r["pick"]
        if not p:
            out.append("| %s | %g GB | %g GB | none fits | | | | |" % (plat, r["ram_gb"], r["limit_gb"]))
            continue
        out.append("| %s | %g GB | %g GB | %s | [%s](https://huggingface.co/%s) | `%s`%s | %g GB | %s |" % (
            plat, r["ram_gb"], r["limit_gb"], p["name"], p["hf_repo"], p["hf_repo"], p["file"],
            "" if p["file_verified"] else " (unverified)", p["size_gb"], "yes" if p["vision"] else "no"))
    return "\n".join(out)


def cmd(args, hw, models):
    js = ollama.is_json(args)
    if getattr(args, "table", False):
        rows = table(models)
        if js:
            ui.print_json({"ok": True, "rule": {"ios": SHARE["ios"], "android": SHARE["android"]}, "rows": rows,
                           "app": "PocketPal AI", "site": SITE})
        else:
            ui.info(table_markdown(rows))
        return 0
    query = ollama.as_text(ollama.opt(args, "phone", "query", "device", "target", "name"))
    if not query and not js:
        query = ui.ask("Phone model or RAM in GB (for example \"iPhone 15 Pro\" or 8): ")
    info = parse_query(query or "")
    if not js:
        info = _ask_details(info)
    if info["ram_gb"] is None:
        return ollama.fail(js, "Unknown phone. Pass its RAM in GB, for example: uai phone 8  or  uai phone \"8 GB android\"",
                           2, site=SITE)
    note = None
    if info["platform"] is None:
        note = "Phone type unknown, so the stricter iPhone rule (45% of RAM) is used."
    limit = model_budget(info["ram_gb"], info["platform"])
    ranked = choose(models, limit)
    plat_name = {"ios": "iPhone", "android": "Android"}.get(info["platform"], "unknown")
    share = int(SHARE.get(info["platform"] or "", SHARE["ios"]) * 100)

    if not ranked:
        msg = "No phone model in the list fits %.1f GB (%d%% of %.0f GB RAM). See %s" % (limit, share, info["ram_gb"], SITE)
        return ollama.fail(js, msg, 1, ram_gb=info["ram_gb"], platform=info["platform"], limit_gb=limit, site=SITE)

    best = ranked[0]
    repo = ollama.mattr(best["model"], "hf_repo")
    filename = known_file(best["model"], best["quant"])
    howto = steps(info["platform"], repo, best["quant"], filename)
    if js:
        ui.print_json({"ok": True, "phone": info["name"], "known_phone": info["known"], "ram_gb": info["ram_gb"],
                       "platform": info["platform"], "share": share / 100.0, "limit_gb": limit, "note": note,
                       "pick": _entry_json(best, filename), "backups": [_entry_json(e) for e in ranked[1:3]],
                       "app": "PocketPal AI", "steps": howto, "site": SITE})
        return 0

    m = best["model"]
    label = info["name"].title().replace("Iphone", "iPhone") if info["known"] else "Your phone"
    head = "%s, %s GB RAM (%s)" % (label, ("%g" % info["ram_gb"]), plat_name)
    lines = [head, "Model budget: %d%% of RAM = %.1f GB" % (share, limit), "",
             "Best model: %s" % ollama.mattr(m, "name"),
             "Scores: UGI %s, NatInt %s" % (ollama.mattr(m, "ugi", "?"), ollama.mattr(m, "natint", "?")),
             "Quant: %s (%.1f GB)" % (best["quant"], best["size_gb"]),
             "Hugging Face repo: %s" % repo,
             "File: %s" % (filename or "not known offline; pick the one ending in %s.gguf" % best["quant"])]
    ui.box("Phone", lines)
    if note:
        ui.warn(note)
    if info["known"]:
        ui.info("RAM is from a built-in table (smallest version). If yours has more, run: uai phone <RAM in GB>")
    ui.info("")
    ui.info("How to run it with PocketPal AI:")
    for i, s in enumerate(howto, 1):
        ui.info("  %d. %s" % (i, s))
    if len(ranked) > 1:
        ui.info("")
        ui.info("Backups:")
        for e in ranked[1:3]:
            ui.info("  - %s  %s  %s (%.1f GB)" % (ollama.mattr(e["model"], "name"), ollama.mattr(e["model"], "hf_repo"),
                                               e["quant"], e["size_gb"]))
    ui.info("")
    ui.info("More phone models: %s" % SITE)
    return 0
