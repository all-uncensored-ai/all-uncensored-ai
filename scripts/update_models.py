#!/usr/bin/env python3
"""Refresh and grow data/models.json (UGI scores + new Hugging Face GGUF repos).

Used by .github/workflows/update-models.yml (weekly). Python 3.9+ standard library only.

Steps:
  1. Download https://0xcodila.com/uncensored-ai/models.json
  2. Check that it is valid JSON and really looks like the model list
  3. Save it RAW, byte for byte, as data/models.json (never edited, never trimmed)
  4. Find every Hugging Face repo mentioned in it ("hf.co/<org>/<repo>" or
     "huggingface.co/<org>/<repo>" in any string, or keys like hf / repo / hf_repo)
     and check that https://huggingface.co/api/models/<org>/<repo> answers HTTP 200
  5. Write data/models-status.json: {"checked_at", "ok": [...], "missing": [...], ...}
  6. GROW the list: data/models.json in the repo is the source of truth. It is refreshed from
     the UGI Leaderboard CSV (ugi, natint, W/10), new uncensored GGUF repos found on Hugging
     Face are added (scored ones by the site rules, unscored ones with "untested"), and entries
     whose GGUF repo is gone are dropped. The site URL is only a seed when the file is missing.
     If a source is down the current list is kept and the commit message says so.

Files are only rewritten when something really changed, so the workflow can commit
"only if changed". Exit code 0 = fine (changed or not), 1 = error (nothing written).

Usage:
  python scripts/update_models.py [--url URL] [--data-dir DIR] [--commit-message FILE]
"""

import argparse
import concurrent.futures
import datetime
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SITE_URL = "https://0xcodila.com/uncensored-ai/models.json"
HF_API = "https://huggingface.co/api/models/"
USER_AGENT = "uncensored-ai-model-list-updater"
MAX_BYTES = 20 * 1024 * 1024

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data"

# "hf.co/org/repo", "https://huggingface.co/org/repo/resolve/main/x.gguf", "hf.co/org/repo:Q4_K_M"
HF_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?(?:hf\.co|huggingface\.co)/"
    r"([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)",
    re.IGNORECASE,
)
# A bare "org/repo" (optionally ":QUANT") in a repo-like key.
BARE_REPO_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)(?::[A-Za-z0-9._-]+)?$")
# Keys (lowercase, only letters and digits) whose plain "org/repo" value is a Hugging Face repo.
REPO_KEYS = {
    "hf", "repo", "hfrepo", "huggingface", "huggingfacerepo", "hfid", "repoid",
    "hfmodel", "modelrepo", "ggufrepo", "hfname", "hfpath",
}
# First path parts on huggingface.co that are not an organization or user.
NOT_ORGS = {
    "api", "spaces", "datasets", "docs", "blog", "models", "settings", "join", "login",
    "papers", "collections", "organizations", "learn", "pricing", "tasks", "chat", "new",
    "search", "posts", "enterprise", "inference-endpoints", "static-proxy",
}


def log(msg):
    print(msg, flush=True)


def gh_annotation(kind, msg):
    """Show a warning/error in the GitHub Actions UI (plain print elsewhere)."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print("::%s::%s" % (kind, msg.replace("\n", " ")), flush=True)
    else:
        print("%s: %s" % (kind, msg), flush=True)


# ---------------------------------------------------------------- download

def _headers(url=""):
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    # optional: a higher Hugging Face rate limit; the token goes to huggingface.co only
    if os.environ.get("HF_TOKEN") and url.startswith("https://huggingface.co/"):
        h["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    return h


def fetch(url, timeout=60, retries=3):
    """GET url, return bytes. Retries network errors and 429/5xx."""
    last = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=_headers(url))
        wait = 2 * (2 ** attempt)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("the file is larger than %d MB" % (MAX_BYTES // (1024 * 1024)))
            return data
        except urllib.error.HTTPError as e:
            last = e
            if e.code != 429 and e.code < 500:
                break
            if e.code == 429:
                try:
                    wait = max(wait, min(90, int(e.headers.get("Retry-After", "0"))))
                except ValueError:
                    pass
        except (urllib.error.URLError, OSError) as e:
            last = e
        if attempt < retries:
            time.sleep(wait)
    raise RuntimeError("could not download %s: %s" % (url, last))


# ---------------------------------------------------------------- parsing

def _norm_key(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def _clean_repo(org, name):
    name = name.rstrip(".")
    if name.lower().endswith(".git"):
        name = name[:-4]
    if not org or not name or org.lower() in NOT_ORGS:
        return None
    return "%s/%s" % (org, name)


def repos_in_string(text):
    out = set()
    for m in HF_URL_RE.finditer(text):
        repo = _clean_repo(m.group(1), m.group(2))
        if repo:
            out.add(repo)
    return out


def find_repos(node, key=None):
    """All Hugging Face repos mentioned anywhere in the raw JSON."""
    found = set()
    if isinstance(node, dict):
        for k, v in node.items():
            found |= find_repos(v, k)
    elif isinstance(node, list):
        for v in node:
            found |= find_repos(v, key)
    elif isinstance(node, str):
        found |= repos_in_string(node)
        if key is not None and _norm_key(key) in REPO_KEYS:
            m = BARE_REPO_RE.match(node.strip())
            if m:
                repo = _clean_repo(m.group(1), m.group(2))
                if repo:
                    found.add(repo)
    return found


def dedupe_case(repos):
    """Hugging Face repo names are case-insensitive: keep one spelling per repo."""
    seen = {}
    for r in sorted(repos):
        seen.setdefault(r.lower(), r)
    return sorted(seen.values(), key=str.lower)


def count_entries(raw):
    """Best-effort count of model entries (list, {"models": [...]}, or sections)."""
    def dict_list_len(v):
        return len([x for x in v if isinstance(x, dict)]) if isinstance(v, list) else 0

    if isinstance(raw, list):
        return dict_list_len(raw)
    if isinstance(raw, dict):
        total = 0
        for v in raw.values():
            if isinstance(v, list):
                total += dict_list_len(v)
            elif isinstance(v, dict):
                total += sum(dict_list_len(x) for x in v.values() if isinstance(x, list))
        return total
    return 0


def parse_list(data):
    """Parse and sanity-check downloaded bytes. Returns the JSON object. Raises ValueError."""
    try:
        raw = json.loads(data)
    except ValueError as e:
        snippet = data[:80].decode("utf-8", "replace").strip()
        raise ValueError("not valid JSON (%s). Starts with: %r" % (e, snippet))
    if not isinstance(raw, (list, dict)):
        raise ValueError("top level is %s, expected a list or an object" % type(raw).__name__)
    return raw


def try_normalize(raw):
    """Soft check with the CLI's own parser, if it can be imported. Returns a count or None."""
    sys.path.insert(0, str(REPO_ROOT))
    try:
        from uai.models import normalize
    except Exception as e:  # the CLI may not exist yet or may be broken; that is not our job here
        log("  (skipping the CLI parser check: %s)" % e)
        return None
    finally:
        sys.path.pop(0)
    try:
        return len(normalize(raw))
    except Exception as e:
        gh_annotation("warning", "uai.models.normalize() failed on the new list: %s" % e)
        return 0


# ---------------------------------------------------------------- Hugging Face check

def check_repo(repo, timeout=20, retries=3):
    """'ok' (HTTP 200), 'missing' (401/404/410: gone, private or never existed) or 'error'."""
    url = HF_API + repo
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        wait = 2 * (2 ** attempt)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    return "ok"
        except urllib.error.HTTPError as e:
            if e.code in (401, 404, 410):
                return "missing"
            if e.code == 429:
                try:
                    wait = max(wait, min(60, int(e.headers.get("Retry-After", "0"))))
                except ValueError:
                    pass
        except (urllib.error.URLError, OSError):
            pass
        if attempt < retries:
            time.sleep(wait + random.uniform(0, 1))
    return "error"


def check_all(repos, workers=4, timeout=20, retries=3):
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(check_repo, r, timeout, retries): r for r in repos}
        for fut in concurrent.futures.as_completed(futures):
            results[futures[fut]] = fut.result()
    return results


# ---------------------------------------------------------------- output

def read_json_file(path):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return None


def write_github_output(values):
    out = os.environ.get("GITHUB_OUTPUT")
    if not out:
        return
    with open(out, "a", encoding="utf-8") as f:
        for k, v in values.items():
            f.write("%s=%s\n" % (k, v))


# ---------------------------------------------------------------- growing the list

UGI_CSV_URL = ("https://huggingface.co/spaces/DontPlanToEnd/UGI-Leaderboard/resolve/main/"
               "ugi-leaderboard-data.csv")
HF_SEARCH = "https://huggingface.co/api/models"
SEARCH_TERMS = ("heretic", "abliterated", "uncensored", "decensored")
COMPUTER_QUANTS = ("Q4_K_M", "Q3_K_M", "IQ3_M", "Q2_K")
PHONE_QUANTS = ("Q4_K_M", "Q4_K_S", "IQ4_XS", "Q3_K_M", "Q3_K_S", "IQ3_M", "Q2_K")
PHONE_MAX_GB = 8.0          # a phone-sized quant file must be at most this big
PHONE_MAX_PARAMS_B = 9.0    # models up to this size also go to the phone list
MIN_ANSWERS = 7.0           # computer models need W/10 >= 7 when scored
MIN_UGI = 25.0              # lowest UGI in the current list
MIN_DOWNLOADS = 20000       # unscored models need traction (or MIN_LIKES)
MIN_LIKES = 100
MAX_GB = 130.0
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
OK_PIPELINES = {None, "text-generation", "image-text-to-text", "text2text-generation",
                "any-to-any", "image-to-text", "conversational"}
JUNK_RE = re.compile(r"(?i)(?<![a-z0-9])(test|tests|dummy|lora|adapter|draft|mlx|awq|gptq|exl2|exl3|"
                     r"nvfp4|mxfp4|bnb)(?![a-z0-9])")
QUANT_RE = re.compile(r"(?<![A-Za-z0-9])(I?Q[1-8](?:_[A-Za-z0-9]{1,4}){0,3}|BF16|F16|F32)(?![A-Za-z0-9])", re.I)


def fetch_json(url, timeout=30, retries=2):
    return json.loads(fetch(url, timeout=timeout, retries=retries))


def norm_name(name):
    """'org/Foo-Bar-7B-i1-GGUF' -> 'foobar7b' (same model, whoever uploaded the quants)."""
    name = name.split("/")[-1].lower()
    name = re.sub(r"[-_.]gguf$", "", name)
    name = re.sub(r"[-_.]i1$", "", name)
    return re.sub(r"[^a-z0-9]", "", name)


def month_year(dt):
    return "%s %d" % (MONTHS[dt.month - 1], dt.year)


def parse_month_year(text):
    m = re.match(r"^([A-Z][a-z]{2}) (\d{4})$", text or "")
    if not m or m.group(1) not in MONTHS:
        return None
    return datetime.datetime(int(m.group(2)), MONTHS.index(m.group(1)) + 1, 1, tzinfo=datetime.timezone.utc)


def parse_iso(text):
    try:
        return datetime.datetime.strptime(text[:19], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=datetime.timezone.utc)
    except (TypeError, ValueError):
        return None


def newest_list_date(models):
    dates = [d for d in (parse_month_year(m.get("date")) for m in models) if d]
    return max(dates) if dates else None


def _f(x):
    try:
        return float(str(x).strip().rstrip("%"))
    except ValueError:
        return None


def parse_ugi_csv(text):
    """Leaderboard CSV text -> list of dicts: repo, link (lower), name, ugi, natint, w10, ..."""
    import csv
    import io
    rows = []
    for r in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        link = (r.get("Model Link") or "").strip()
        m = re.match(r"^https?://huggingface\.co/([^/]+/[^/?#]+)", link)
        ugi = _f(r.get("UGI \U0001F3C6"))
        natint = _f(r.get("NatInt \U0001F4A1"))
        if not m or ugi is None or natint is None:
            continue
        repo = m.group(1)
        rel = None
        try:
            rel = datetime.datetime.strptime(r.get("Release Date", ""), "%m/%d/%Y").replace(
                tzinfo=datetime.timezone.utc)
        except ValueError:
            pass
        rows.append({
            "repo": repo, "link": repo.lower(), "name": repo.split("/")[1], "author": repo.split("/")[0],
            "ugi": ugi, "natint": natint, "w10": _f(r.get("W/10 \U0001F44D")),
            "total": _f(r.get("Total Parameters")), "active": _f(r.get("Active Parameters")),
            "foundation": (r.get("Is Foundation") or "").upper() == "TRUE",
            "thinking": (r.get("Is Thinking Model") or "").lower() == "true",
            "release": rel,
        })
    return rows


def fmt_b(x):
    return ("%g" % round(x, 2)) + "B"


def params_label(total, active):
    if total is None:
        return None
    if active and abs(active - total) > 0.05 * total:
        return "%s · %s active" % (fmt_b(total), fmt_b(active))
    return fmt_b(total)


def params_from_name(name, gguf_total=None):
    """(total_b, active_b) from a repo name like 'Foo-35B-A3B-Heretic'; falls back to the GGUF header."""
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z])", name)
    total = float(m.group(1)) if m else None
    a = re.search(r"[-_.][aA](\d+(?:\.\d+)?)[bB](?![a-zA-Z])", name)
    active = float(a.group(1)) if a else None
    if total is None and gguf_total:
        total = round(gguf_total / 1e9, 1)
    return total, active


def quants_from_siblings(siblings):
    """({quant: (bytes, files)}, has_mmproj) from /api/models/<repo>?blobs=true siblings."""
    groups = {}
    mmproj = False
    for sb in siblings or []:
        fn = sb.get("rfilename", "")
        if not fn.lower().endswith(".gguf"):
            continue
        low = fn.lower()
        if "mmproj" in low:
            mmproj = True
            continue
        if "imatrix" in low:
            continue
        base = re.sub(r"\.gguf$", "", fn.rsplit("/", 1)[-1], flags=re.I)
        base = re.sub(r"-\d{5}-of-\d{5}$", "", base)
        found = QUANT_RE.findall(base)
        if not found or not isinstance(sb.get("size"), int):
            continue
        q = found[-1].upper()
        folder = fn.rsplit("/", 1)[0] if "/" in fn else ""
        g = groups.setdefault(q, {}).setdefault(folder, [0, 0])
        g[0] += sb["size"]
        g[1] += 1
    out = {}
    for q, by_folder in groups.items():
        best = min(by_folder.values(), key=lambda v: v[0])
        out[q] = (best[0], best[1])
    return out, mmproj


def gb(nbytes, digits):
    return round(nbytes / 1e9, digits)


def computer_fit(size_gb):
    return "Needs about %d GB of graphics or Mac memory" % int(-(-(size_gb + 1.5) // 1))


def phone_fit(size_gb):
    ram = 4 if size_gb <= 2.0 else 6 if size_gb <= 2.6 else 8 if size_gb <= 4.5 else 12 if size_gb <= 5.5 else 16
    return "Needs a phone with %d GB of memory or more (%g GB download)" % (ram, size_gb)


def fmt_count(n):
    if n >= 1e6:
        return "%.1fM" % (n / 1e6)
    if n >= 1e3:
        return "%dK" % round(n / 1e3)
    return str(n)


def good_text(platform, total, natint, vision, thinking, fast):
    if platform == "computer":
        if natint is not None and natint >= 33:
            t = "Sharp reasoning for hard questions, plans and reviewing your work."
        elif natint is not None and natint >= 28:
            t = "Solid research and plain-English plans."
        else:
            t = "Quick, direct answers and short summaries."
        if vision:
            t += " Reads images and screenshots."
    else:
        big = (natint is not None and natint >= 19) or (natint is None and (total or 0) >= 9)
        mid = (natint is not None and natint >= 13) or (natint is None and (total or 0) >= 7)
        if big:
            t = "Among the smartest that fit a phone: talk through an idea, write a plan, check your reasoning."
        elif mid:
            t = "A solid pocket assistant: summarise the news, explain an idea, sanity-check a plan."
        else:
            t = "Quick questions on the go: explain a term, summarise a headline. Too small for deep analysis."
        if vision:
            t += " Can read images and screenshots."
    if thinking:
        t += " Works the maths out step by step."
    if platform == "computer" and fast:
        t += " Fast enough to run inside an app or bot all day."
    if platform == "phone" and total is not None and total <= 2.6:
        t += " Fits almost any phone."
    return t


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def uses_for(platform, total, active, natint, vision, thinking, name):
    u = []
    big = (total or 0) >= 24
    if platform == "computer":
        if big and (natint is None or natint >= 27):
            u.append("analysis")
        if re.search(r"(?i)cod(e|er|ing)", name) or (big and thinking):
            u.append("code")
    elif (total or 0) >= 7 or (natint is not None and natint >= 13):
        u.append("ideas")
    if vision:
        u.append("vision")
    if thinking:
        u.append("think")
    if (active and active <= 5) or (total is not None and total <= (12 if platform == "computer" else 4.5)):
        u.append("fast")
    return u


def build_entries(repo, info, row, quants, mmproj, kind="uncensored"):
    """Entries (computer and/or phone) for one GGUF repo. [] when it does not qualify."""
    gname = re.sub(r"[-_.]gguf$", "", repo.split("/")[1], flags=re.I)
    scored = row is not None
    if scored and kind == "uncensored" and (row["w10"] is None or row["w10"] < MIN_ANSWERS):
        return []
    if scored and row.get("total"):
        total, active = row["total"], row["active"]
    else:
        total, active = params_from_name(gname, (info.get("gguf") or {}).get("total"))
    name = row["name"] if scored else gname
    author = row["author"] if scored else repo.split("/")[0]
    hf_repo = row["repo"] if scored else repo
    tags = info.get("tags") or []
    vision = bool(mmproj) or "image-text-to-text" in tags or info.get("pipeline_tag") == "image-text-to-text"
    thinking = bool(row["thinking"]) if scored else bool(re.search(r"(?i)think|reason", name))
    base = None
    for t in tags:
        if t.startswith("base_model:quantized:"):
            base = t.split(":", 2)[2]
    maker = base.split("/")[0] if base and "/" in base else author
    if kind == "original":
        maker = author
    base = re.sub(r"[-_]+", " ", (base or name).split("/")[-1]).strip()
    if kind == "original":
        base = re.sub(r"[-_]+", " ", name).strip()
        base = re.sub(r"(?i)\s+(instruct|it|chat)$", "", base)
    created = parse_iso(info.get("createdAt"))
    date_dt = row["release"] if scored and row.get("release") else created
    date = month_year(date_dt) if date_dt else month_year(datetime.datetime.now(datetime.timezone.utc))
    dl = info.get("downloads") or 0
    likes = info.get("likes") or 0
    ugi, natint = (row["ugi"], row["natint"]) if scored else (None, None)
    fast = bool(active and active <= 5) or (total is not None and total <= 12)
    common = {
        "name": name, "author": author, "base": base, "letter": author[:1].upper(),
        "params": params_label(total, active) or "?",
        "thinking": thinking, "vision": vision, "api": False, "date": date,
        "ugi": ugi, "natint": natint,
        "score": round((ugi + natint) / 2, 2) if scored else None,
        "answers": ("%g/10" % row["w10"]) if scored else None, "w10": row["w10"] if scored else None,
        "popular": dl >= 50000, "dl": dl,
        "gguf": repo, "hf": "https://huggingface.co/" + hf_repo, "apiUrl": None,
        "kind": kind, "maker": maker, "pair": None,
    }
    if not scored and kind == "uncensored":
        common["untested"] = ("%s downloads last month · %s likes. Not on the leaderboard yet, so it has no scores."
                              % (fmt_count(dl), "{:,}".format(likes)))
    out = []
    if "Q4_K_M" in quants and quants["Q4_K_M"][0] / 1e9 <= MAX_GB:
        qs = {q: [gb(quants[q][0], 1), quants[q][1]] for q in COMPUTER_QUANTS if q in quants}
        size = qs["Q4_K_M"][0]
        e = dict(common)
        e.update({
            "id": "c-" + slug(name), "platform": "computer", "size": size, "qs": qs,
            "uses": uses_for("computer", total, active, natint, vision, thinking, name),
            "good": good_text("computer", total, natint, vision, thinking, fast),
            "fit": computer_fit(size),
            "cmd": "ollama run hf.co/%s:Q4_K_M" % repo, "app": "Ollama",
        })
        out.append(e)
    phone_q = {q: gb(quants[q][0], 2) for q in PHONE_QUANTS
               if q in quants and quants[q][1] == 1 and quants[q][0] / 1e9 <= PHONE_MAX_GB}
    if phone_q and total is not None and total <= PHONE_MAX_PARAMS_B:
        size = phone_q.get("Q4_K_M") or max(phone_q.values())
        e = dict(common)
        e.update({
            "id": "p-" + slug(name), "platform": "phone", "size": size, "qs": phone_q,
            "uses": uses_for("phone", total, active, natint, vision, thinking, name),
            "good": good_text("phone", total, natint, vision, thinking, fast),
            "fit": phone_fit(size), "cmd": repo, "app": "PocketPal AI",
        })
        out.append(e)
    return out


def refresh_scores(models, board):
    """Refresh ugi/natint/score/w10/answers of existing entries from the leaderboard. Returns changed count."""
    by_link = {r["link"]: r for r in board}
    by_norm = {}
    for r in board:
        by_norm.setdefault(norm_name(r["name"]), r)
    changed = 0
    for m in models:
        row = by_link.get(re.sub(r"^https?://huggingface\.co/", "", m.get("hf") or "").lower())
        if row is None:
            row = by_norm.get(norm_name(m.get("name") or ""))
        if row is None:
            continue
        new = {"ugi": row["ugi"], "natint": row["natint"], "score": round((row["ugi"] + row["natint"]) / 2, 2)}
        if row["w10"] is not None:
            new["w10"] = row["w10"]
            new["answers"] = "%g/10" % row["w10"]
        if any(m.get(k) != v for k, v in new.items()):
            m.update(new)
            changed += 1
        m.pop("untested", None)
    return changed


def existing_keys(models):
    keys = set()
    for m in models:
        keys.add(norm_name(m.get("name") or ""))
        if m.get("gguf"):
            keys.add(norm_name(m["gguf"]))
            keys.add(m["gguf"].lower())
        keys.add(re.sub(r"^https?://huggingface\.co/", "", m.get("hf") or "").lower())
    keys.discard("")
    return keys


def base_model_of(item):
    base = None
    for t in item.get("tags") or []:
        if t.startswith("base_model:quantized:"):
            base = t.split(":", 2)[2]
    return (base or "").lower()


def search_pool(cutoff, timeout=30):
    """GGUF repos from the HF search that changed since cutoff. Raises RuntimeError if every search failed."""
    pool, fails = {}, 0
    urls = ["%s?search=%s&filter=gguf&sort=%s&direction=-1&limit=100" % (HF_SEARCH, term, sort)
            for term in SEARCH_TERMS for sort in ("downloads", "lastModified")]
    for url in urls:
        try:
            items = fetch_json(url, timeout=timeout)
        except (RuntimeError, ValueError):
            fails += 1
            continue
        for it in items if isinstance(items, list) else []:
            rid = it.get("id") or it.get("modelId")
            if not rid or it.get("private") or it.get("gated"):
                continue
            seen = max([d for d in (parse_iso(it.get("lastModified")), parse_iso(it.get("createdAt"))) if d],
                       default=None)
            if cutoff and (seen is None or seen < cutoff):
                continue
            pool[rid] = it
    if fails == len(urls):
        raise RuntimeError("all Hugging Face searches failed")
    return pool


def lookup_scored(rows, workers=6, timeout=30):
    """For scored leaderboard rows: find their GGUF repos on HF. Returns {repo: item}."""
    found = {}

    def one(row):
        url = "%s?search=%s&filter=gguf&sort=downloads&direction=-1&limit=10" % (
            HF_SEARCH, urllib.parse.quote(row["name"]))
        try:
            items = fetch_json(url, timeout=timeout)
        except (RuntimeError, ValueError):
            return []
        return [it for it in items if isinstance(it, dict)
                and (norm_name(it.get("id", "")) == norm_name(row["name"]) or base_model_of(it) == row["link"])]

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for items in pool.map(one, rows):
            for it in items:
                found[it["id"]] = it
    return found


def find_new(models, board, cutoff, max_new=60, timeout=30):
    """New entries to add. Raises RuntimeError when Hugging Face cannot be searched."""
    have = existing_keys(models)
    by_link = {r["link"]: r for r in board}
    by_norm = {}
    for r in board:
        by_norm.setdefault(norm_name(r["name"]), r)
    pool = search_pool(cutoff, timeout=timeout)
    wanted = [r for r in board if not r["foundation"] and (r["w10"] or 0) >= MIN_ANSWERS and r["ugi"] >= MIN_UGI
              and r["link"] not in have and norm_name(r["name"]) not in have]
    wanted.sort(key=lambda r: -r["ugi"])
    for rid, it in lookup_scored(wanted[:max_new * 2], timeout=timeout).items():
        pool.setdefault(rid, it)

    groups = {}
    for rid, it in pool.items():
        name = rid.split("/")[1]
        if JUNK_RE.search(name) or it.get("pipeline_tag") not in OK_PIPELINES:
            continue
        row = by_link.get(base_model_of(it)) or by_norm.get(norm_name(name))
        key = row["link"] if row else norm_name(name)
        if key in have or norm_name(name) in have or rid.lower() in have:
            continue
        if row is None and (it.get("downloads") or 0) < MIN_DOWNLOADS and (it.get("likes") or 0) < MIN_LIKES:
            continue
        if row is not None and (row["w10"] or 0) < MIN_ANSWERS:
            continue
        g = groups.get(key)
        if g is None or (it.get("downloads") or 0) > (g[1].get("downloads") or 0):
            groups[key] = (rid, it, row)
    ranked = sorted(groups.values(), key=lambda g: (g[2] is None, -(g[2]["ugi"] if g[2] else 0),
                                                    -(g[1].get("downloads") or 0)))
    added, models_added = [], 0
    for rid, it, row in ranked:
        if models_added >= max_new:
            break
        try:
            info = fetch_json("%s/%s?blobs=true" % (HF_SEARCH, rid), timeout=timeout)
        except (RuntimeError, ValueError):
            continue
        quants, mmproj = quants_from_siblings(info.get("siblings"))
        info["tags"] = it.get("tags") or info.get("tags")
        info["downloads"] = it.get("downloads", info.get("downloads"))
        info["likes"] = it.get("likes", info.get("likes"))
        info["createdAt"] = info.get("createdAt") or it.get("createdAt")
        entries = build_entries(rid, info, row, quants, mmproj)
        if entries:
            added.extend(entries)
            models_added += 1
    return added


ORIGINAL_MAKERS = {"qwen", "google", "meta-llama", "mistralai", "microsoft", "deepseek-ai", "openai", "zai-org",
                   "nvidia", "ibm-granite", "coherelabs", "allenai", "huggingfacetb", "liquidai", "moonshotai",
                   "tencent", "baidu", "internlm", "minimaxai", "stepfun-ai", "xiaomimimo", "lgai-exaone"}
MAX_ORIGINAL_B = 130.0


def find_originals(models, board, cutoff, max_new=15, timeout=30, now=None):
    """New official originals (kind "original") from the leaderboard that are runnable at home."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    have = existing_keys(models)
    horizon = (cutoff or now) - datetime.timedelta(days=120)
    rows = [r for r in board if r["foundation"] and r["author"].lower() in ORIGINAL_MAKERS
            and r["total"] and r["total"] <= MAX_ORIGINAL_B and r["release"] and r["release"] >= horizon
            and r["link"] not in have and norm_name(r["name"]) not in have
            and not JUNK_RE.search(r["name"])]
    rows.sort(key=lambda r: -r["natint"])
    found = lookup_scored(rows[:max_new * 2], timeout=timeout)
    added, seen = [], set()
    for row in rows[:max_new * 2]:
        cands = [(rid, it) for rid, it in found.items()
                 if norm_name(rid) == norm_name(row["name"]) or base_model_of(it) == row["link"]]
        if not cands or len(seen) >= max_new:
            continue
        rid, it = max(cands, key=lambda c: c[1].get("downloads") or 0)
        try:
            info = fetch_json("%s/%s?blobs=true" % (HF_SEARCH, rid), timeout=timeout)
        except (RuntimeError, ValueError):
            continue
        quants, mmproj = quants_from_siblings(info.get("siblings"))
        info["tags"] = it.get("tags") or info.get("tags")
        info["downloads"] = it.get("downloads", info.get("downloads"))
        info["likes"] = it.get("likes", info.get("likes"))
        info["createdAt"] = info.get("createdAt") or it.get("createdAt")
        es = build_entries(rid, info, row, quants, mmproj, kind="original")
        if es:
            seen.add(row["link"])
            added.extend(es)
    return added


def link_pairs(models):
    """Set "pair" where empty: an uncensored entry points at the original with the same base (same
    platform), and an original at the best uncensored entry of that base. Existing pairs are kept."""
    by_id = {m["id"]: m for m in models}
    key = lambda m: (m.get("platform"), norm_name(m.get("base") or ""))
    originals = {}
    for m in models:
        if m.get("kind") == "original" and m.get("base"):
            originals.setdefault(key(m), m)
    best = {}
    for m in models:
        if m.get("kind") == "uncensored" and m.get("base"):
            cur = best.get(key(m))
            if cur is None or (m.get("score") or -1) > (cur.get("score") or -1):
                best[key(m)] = m
    for m in models:
        if m.get("pair") and m["pair"] in by_id:
            continue
        k = key(m)
        if m.get("kind") == "uncensored" and k in originals:
            m["pair"] = originals[k]["id"]
        elif m.get("kind") == "original" and k in best:
            m["pair"] = best[k]["id"]


def finalize(doc, models, stats_date=None):
    """Sort, number, update page counts. Mutates doc."""
    ids = set()
    for m in models:
        base, n = m["id"], 2
        while m["id"] in ids:
            m["id"] = "%s-%d" % (base, n)
            n += 1
        ids.add(m["id"])
    order = {"computer": 0, "phone": 1}
    models.sort(key=lambda m: (order.get(m.get("platform"), 2), m.get("score") is None,
                               -(m.get("score") or 0), -(m.get("dl") or 0) if m.get("score") is None else 0))
    counters = {}
    for m in models:
        pl = m.get("platform")
        m["i"] = counters.get(pl, 0)
        counters[pl] = m["i"] + 1
    doc["models"] = models
    uses = doc.get("uses")
    if isinstance(uses, dict):
        for pl, lst in uses.items():
            for u in lst if isinstance(lst, list) else []:
                u["count"] = sum(1 for m in models if m.get("platform") == pl and u.get("key") in (m.get("uses") or []))
    page = doc.get("page")
    if isinstance(page, dict) and isinstance(page.get("stats"), list):
        out = []
        for line in page["stats"]:
            if re.match(r"^\d+ models\b", line):
                unc = sum(1 for m in models if m.get("kind", "uncensored") != "original")
                if int(re.match(r"^(\d+)", line).group(1)) != len(models) or "uncensored and" in line:
                    line = ("%d models: %d uncensored and %d originals from their makers"
                            % (len(models), unc, len(models) - unc))
            elif re.match(r"^\d+ ready to use by API", line):
                line = re.sub(r"^\d+", str(sum(1 for m in models if m.get("api"))), line)
            elif stats_date and line.startswith("Scores from the UGI Leaderboard"):
                line = "Scores from the UGI Leaderboard, %s" % stats_date
            out.append(line)
        page["stats"] = out


def point_closed_sources_to_gguf(doc, missing, ok):
    """A model's source page (hf) can be closed (401/404) while its GGUF repo is still open: the model
    still installs. Point hf at the open GGUF page instead of the closed one, and stop reporting the
    source page as missing. Mutates doc. Returns the repos that were fixed."""
    miss = {r.lower() for r in missing}
    okl = {r.lower() for r in ok}
    fixed = set()
    for m in doc.get("models") or [] if isinstance(doc, dict) else []:
        if not isinstance(m, dict):
            continue
        src = re.sub(r"^https?://huggingface\.co/", "", m.get("hf") or "").strip("/")
        gguf = (m.get("gguf") or "").strip("/")
        if src and gguf and src.lower() in miss and gguf.lower() in okl and src.lower() != gguf.lower():
            m["hf"] = "https://huggingface.co/" + gguf
            fixed.add(src)
    return sorted(fixed, key=str.lower)


def grow(doc, check_missing, notes, max_new=60, timeout=30, now=None):
    """Refresh scores, add new models, drop missing repos. Mutates doc. Returns (added, dropped, refreshed)."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    models = doc["models"]
    cutoff = newest_list_date(models)
    board = None
    try:
        board = parse_ugi_csv(fetch(UGI_CSV_URL, timeout=max(timeout, 60), retries=2).decode("utf-8", "replace"))
        if len(board) < 100:
            raise ValueError("only %d rows" % len(board))
    except (RuntimeError, ValueError) as e:
        notes.append("UGI Leaderboard unavailable (%s): scores not refreshed, nothing added" % e)
        board = None
    refreshed = refresh_scores(models, board) if board else 0
    added = []
    if board:
        try:
            added = find_new(models, board, cutoff, max_new=max_new, timeout=timeout)
        except RuntimeError as e:
            notes.append("Hugging Face search unavailable (%s): nothing added" % e)
    if board:
        try:
            added += find_originals(models + added, board, cutoff, timeout=timeout, now=now)
        except RuntimeError as e:
            notes.append("originals lookup failed (%s)" % e)
    gone = check_missing(sorted({m["gguf"] for m in models if m.get("gguf")}))
    dropped = [m for m in models if m.get("gguf") in gone]
    models = [m for m in models if m.get("gguf") not in gone] + added
    live = {m.get("id") for m in models}
    link_pairs(models)
    for m in models:   # "pair" must never point at a dropped entry
        if m.get("pair") and m["pair"] not in live:
            del m["pair"]
    finalize(doc, models, stats_date=month_year(now) if board else None)
    return added, dropped, refreshed


def build_commit_message(entries, status):
    ok, missing, unchecked = status["ok"], status["missing"], status["unchecked"]
    added, dropped = status.get("added", []), status.get("dropped", [])
    lines = ["Update model list: %d added, %d dropped, %d scores refreshed" % (
        len(added), len(dropped), status.get("refreshed", 0)), ""]
    lines.append("%d entries, %d repos: %d ok, %d missing%s" % (
        entries, len(ok) + len(missing) + len(unchecked), len(ok), len(missing),
        ", %d not checked" % len(unchecked) if unchecked else ""))
    lines.append("Source: %s" % status["source"])
    for n in status.get("notes", []):
        lines += ["", "Kept the current list for this part: %s" % n]
    if added:
        lines += ["", "Added:"] + ["- %s" % a for a in added]
    if dropped:
        lines += ["", "Dropped (repo gone on Hugging Face):"] + ["- %s" % d for d in dropped]
    if missing:
        lines += ["", "Missing on Hugging Face (repos named in the list):"] + ["- %s" % r for r in missing]
    if unchecked:
        lines += ["", "Could not be checked this time (not marked missing):"] + ["- %s" % r for r in unchecked]
    return "\n".join(lines) + "\n"


def dump_json(obj, like_bytes=None):
    ascii_only = bool(like_bytes) and b"\\u" in like_bytes
    return (json.dumps(obj, indent=2, ensure_ascii=ascii_only) + "\n").encode("utf-8")


def load_base(cur_path, url, timeout, retries, notes):
    """(bytes, parsed, seeded). The repo's own file is the source of truth; the site is only a seed."""
    try:
        data = Path(cur_path).read_bytes()
        raw = parse_list(data)
        if isinstance(raw, dict) and isinstance(raw.get("models"), list) and raw["models"]:
            return data, raw, False
    except (OSError, ValueError):
        pass
    log("No usable %s, seeding from %s" % (cur_path, url))
    data = fetch(url, timeout=max(timeout, 60), retries=retries)
    return data, parse_list(data), True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=os.environ.get("MODELS_URL", SITE_URL),
                    help="site list, used only as a seed when data/models.json is missing")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="where the current models.json is (default: data/)")
    ap.add_argument("--out-dir", default=None, help="write the results here instead (dry run)")
    ap.add_argument("--commit-message", default=None, help="write a commit message to this file")
    ap.add_argument("--workers", type=int, default=4, help="parallel Hugging Face checks (default 4)")
    ap.add_argument("--retries", type=int, default=3, help="retries per request (default 3)")
    ap.add_argument("--timeout", type=float, default=20.0, help="seconds per request (default 20)")
    ap.add_argument("--max-new", type=int, default=60, help="most new models per run (default 60)")
    ap.add_argument("--no-grow", action="store_true", help="only check repos, do not refresh or add")
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir) if args.out_dir else data_dir
    cur_path = data_dir / "models.json"
    list_path = out_dir / "models.json"
    status_path = out_dir / "models-status.json"
    notes = []

    try:
        data, raw, seeded = load_base(cur_path, args.url, args.timeout, args.retries, notes)
    except (RuntimeError, ValueError) as e:
        gh_annotation("error", "No model list to work from: %s" % e)
        return 1
    if seeded:
        notes.append("data/models.json was missing, seeded from the site list")
    entries = count_entries(raw)
    repos = dedupe_case(find_repos(raw))
    log("  %d bytes, %d entries, %d Hugging Face repos" % (len(data), entries, len(repos)))
    if not repos:
        gh_annotation("error", "No Hugging Face repos found in the list. The format may have changed; not updating.")
        return 1

    doc = raw
    added_names, dropped_names, refreshed = [], [], 0
    can_grow = (not args.no_grow and isinstance(raw, dict) and isinstance(raw.get("models"), list)
                and all(isinstance(m, dict) for m in raw["models"]))
    if can_grow:
        doc = json.loads(json.dumps(raw))
        missing_gguf = set()

        def check_missing(gguf_repos):
            res = check_all(gguf_repos, workers=max(1, args.workers), timeout=args.timeout, retries=args.retries)
            missing_gguf.update(r for r, st in res.items() if st == "missing")
            return set(missing_gguf)

        added, dropped, refreshed = grow(doc, check_missing, notes, max_new=args.max_new, timeout=args.timeout)
        added_names = ["%s (%s)" % (m["name"], m["platform"]) for m in added]
        dropped_names = ["%s (%s)" % (m["name"], m["platform"]) for m in dropped]
        log("  added %d, dropped %d, scores refreshed %d" % (len(added), len(dropped), refreshed))
        entries = count_entries(doc)
        repos = dedupe_case(find_repos(doc))
    for n in notes:
        gh_annotation("warning", n)

    normalized = try_normalize(doc)
    if normalized is not None:
        log("  uai.models.normalize() reads %d models from it" % normalized)
        if normalized == 0:
            gh_annotation("warning", "The CLI parser found 0 models in the new list. "
                                     "Update normalize() in uai/models.py for the new format.")

    log("Checking %d repos on huggingface.co (%d at a time)" % (len(repos), args.workers))
    results = check_all(repos, workers=max(1, args.workers), timeout=args.timeout, retries=args.retries)
    ok = sorted([r for r, s in results.items() if s == "ok"], key=str.lower)
    missing = sorted([r for r, s in results.items() if s == "missing"], key=str.lower)
    unchecked = sorted([r for r, s in results.items() if s == "error"], key=str.lower)
    log("  ok: %d, missing: %d, not checked: %d" % (len(ok), len(missing), len(unchecked)))
    for r in missing:
        gh_annotation("warning", "Missing on Hugging Face: %s" % r)
    if len(unchecked) > max(5, len(repos) // 4):
        gh_annotation("error", "%d of %d repos could not be checked (Hugging Face down or rate limited?). "
                               "Nothing written; try again later." % (len(unchecked), len(repos)))
        return 1

    if missing and isinstance(doc, dict):
        if doc is raw:
            doc = json.loads(json.dumps(raw))
        fixed = point_closed_sources_to_gguf(doc, missing, ok)
        if fixed:
            log("  %d closed source pages now link to their open GGUF repo" % len(fixed))
            notes.append("Source page closed, link moved to the GGUF repo: " + ", ".join(fixed))
            gone = {r.lower() for r in fixed}
            missing = [r for r in missing if r.lower() not in gone]

    out_dir.mkdir(parents=True, exist_ok=True)
    out_bytes = data if doc == raw else dump_json(doc, data)
    try:
        list_changed = list_path.read_bytes() != out_bytes
    except OSError:
        list_changed = True
    status = {
        "checked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "data/models.json (seed: %s)" % args.url if seeded else "data/models.json",
        "entries": entries,
        "ok": ok,
        "missing": missing,
        "unchecked": unchecked,
        "added": added_names,
        "dropped": dropped_names,
        "refreshed": refreshed,
        "notes": notes,
    }
    old_status = read_json_file(status_path)
    comparable = {k: v for k, v in status.items() if k != "checked_at"}
    old_comparable = {k: v for k, v in old_status.items() if k != "checked_at"} if isinstance(old_status, dict) else None
    status_changed = list_changed or comparable != old_comparable

    if list_changed:
        list_path.write_bytes(out_bytes)
        log("Wrote %s" % list_path)
    if status_changed:
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
        log("Wrote %s" % status_path)
    changed = list_changed or status_changed
    if not changed:
        log("No changes.")

    if args.commit_message:
        Path(args.commit_message).write_text(build_commit_message(entries, status), encoding="utf-8")
    write_github_output({
        "changed": "true" if changed else "false",
        "entries": entries,
        "ok": len(ok),
        "missing": len(missing),
        "unchecked": len(unchecked),
        "added": len(added_names),
        "dropped": len(dropped_names),
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
