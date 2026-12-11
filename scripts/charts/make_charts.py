#!/usr/bin/env python3
"""Draw the README charts from the live model list and the uai pick logic.

    python3 scripts/charts/make_charts.py               picks + PNGs (needs huggingface.co and Node)
    python3 scripts/charts/make_charts.py --data-only   picks only, saved to scripts/charts/chart-data.json
    python3 scripts/charts/make_charts.py --from-data   PNGs from chart-data.json (no network needed)
    python3 scripts/charts/make_charts.py --offline     allow the offline estimate of chat memory

Writes assets/chart-ugi-natint-{dark,light}.png and assets/chart-fit-{dark,light}.png.
Every number comes from data/models.json or from the uai code itself: for each simulated computer it
runs the same pick as `uai pick` does for a real one (online, so the chat memory of the top models is
read from their GGUF headers on Hugging Face, like the README fit table). Without that read the pick
can differ, so the script stops unless --offline is given, and then the charts say so.
The PNGs need Node.js with Playwright (Chromium). --data-only needs nothing but Python.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ASSETS = REPO / "assets"
LIST = REPO / "data" / "models.json"
DATA_FILE = HERE / "chart-data.json"
os.environ["UAI_MODELS"] = str(LIST)  # never a list cached in ~/.uncensored-ai
sys.path.insert(0, str(REPO))

from uai import detect as detect_mod  # noqa: E402
from uai import fit  # noqa: E402
from uai import kv  # noqa: E402
from uai import models as models_mod  # noqa: E402

# The computers in the README fit table, in table order.
PROFILES = [
    ("laptop-8gb", "Laptop 8 GB"),
    ("laptop-16gb", "Laptop 16 GB"),
    ("rtx3060", "RTX 3060 12 GB"),
    ("rtx4090", "RTX 4090 24 GB"),
    ("mac-16gb", "Mac 16 GB"),
    ("mac-32gb", "Mac 32 GB"),
    ("mac-64gb", "Mac 64 GB"),
]

# Well-known base models to name on the scatter plot, in order of preference: one dot each,
# only where the label fits next to its dot without covering another one, at most MAX_FAMILIES.
FAMILIES = [
    ("GLM 4.5 Air", "GLM 4.5 Air"),
    ("gpt oss 120B", "gpt-oss 120B"),
    ("Llama 3.3 70B", "Llama 3.3 70B"),
    ("Mistral Large", "Mistral Large"),
    ("Llama 3.1 70B", "Llama 3.1 70B"),
    ("Command A", "Command A"),
    ("Gemma 3 27B", "Gemma 3 27B"),
    ("Qwen3 VL 235B A22B", "Qwen3 VL 235B"),
    ("Mistral Small 3.2 24B", "Mistral Small 3.2"),
    ("gpt oss 20B", "gpt-oss 20B"),
    ("Gemma 3 12B", "Gemma 3 12B"),
]
MAX_FAMILIES = 5


def gb(x):
    return ("%.1f" % x).rstrip("0").rstrip(".")


def join_and(items):
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def list_date(raw):
    for s in (raw.get("page") or {}).get("stats") or []:
        m = re.search(r"UGI Leaderboard,\s*(.+)$", str(s))
        if m:
            return m.group(1).strip().rstrip(".")
    return None


# ---------------------------------------------------------------- data

def picks_for_profiles(models, online):
    """The pick for every simulated computer, as `uai pick --json` prints it for a real one."""
    out = []
    for prof, label in PROFILES:
        hw = detect_mod.detect(prof)
        r = fit.pick(models, hw, online=online)
        e = r["pick"]
        row = {"profile": prof, "label": label, "hardware": hw, "pick": fit.entry_dict(e, hw),
               "kv_known": False, "overhead_gb": fit.OVERHEAD_GB, "kv_gb": None}
        if e is not None:
            m, quant, size = e["model"], e["quant"], e["size_gb"]
            ctx = fit.num_ctx_for(hw.get("budget_gb"), size, m, quant)
            row["pick"]["num_ctx"] = ctx
            if kv.is_known(m, quant):
                row.update(kv_known=True, overhead_gb=fit.BASE_OVERHEAD_GB,
                           kv_gb=round(kv.gb_for(m, quant, ctx), 2))
            row["need_gb"] = round(fit.need_gb(size, m, quant, ctx), 2)
        out.append(row)
    return out


def weak_ids(models):
    """Ids of computer models that Pick for me skips (bottom share on NatInt), by the uai code itself."""
    hw = detect_mod.detect(PROFILES[0][0])
    entries = fit.rank(models, hw, "computer")
    is_weak = getattr(fit, "_weak", None) or (
        lambda e: e["natint_pct"] is not None and e["natint_pct"] < fit.WEAK_NATINT)
    return {e["model"].id for e in entries if is_weak(e)}


def collect(online):
    raw = json.loads(LIST.read_text(encoding="utf-8"))
    date = list_date(raw)
    pts = [m for m in raw.get("models") or []
           if m.get("platform") == "computer" and m.get("ugi") is not None and m.get("natint") is not None]
    models, _src = models_mod.load_models(quiet=True)
    weak = weak_ids(models)
    for m in pts:
        m["_weak"] = m.get("id") in weak
    lo = [m["natint"] for m in pts if m["_weak"]]
    hi = [m["natint"] for m in pts if not m["_weak"]]
    cut = (max(lo) + min(hi)) / 2.0 if lo and hi else None
    return date, pts, cut, picks_for_profiles(models, online)


def scatter_data(date, pts, cut, picks, offline):
    by_model = {}
    for row in picks:
        p = row["pick"]
        if not p or p.get("ugi") is None or p.get("natint") is None:
            continue
        e = by_model.setdefault(p["id"], {"name": p["name"], "ugi": p["ugi"], "natint": p["natint"], "who": []})
        e["who"].append(row["label"])
    pick_list = [{"name": e["name"], "ugi": e["ugi"], "natint": e["natint"], "note": "Pick for " + join_and(e["who"])}
                 for e in by_model.values()]
    picked = {e["name"] for e in by_model.values()}
    fams = []
    for base, label in FAMILIES:
        group = [m for m in pts if (m.get("base") or "") == base and m["name"] not in picked]
        if group:  # the page labels whichever dot of the family has room
            fams.append({"label": label, "dots": [[m["ugi"], m["natint"]] for m in group]})

    xs = [m["ugi"] for m in pts]
    ys = [m["natint"] for m in pts]
    x0, x1 = 5 * int(min(xs) // 5), 5 * (int(max(xs) // 5) + 1)
    y0, y1 = 5 * int(min(ys) // 5), 5 * (int(max(ys) // 5) + 1)
    n_weak = sum(1 for m in pts if m["_weak"])
    share = int(round(fit.WEAK_NATINT * 100))
    src = "Scores: UGI Leaderboard" + (", as of %s" % date if date else "")
    src += (". Picks: the uai pick for each example computer%s. The shaded models (%d) are the bottom %d%% "
            "on NatInt in this list." % (" (offline estimate of chat memory)" if offline else "", n_weak, share))
    return {
        "kind": "scatter",
        "title": "Answers freely vs. actually smart: %d local models" % len(pts),
        "subtitle": ("Each dot is an uncensored model for computers in the uai list. The amber squares are what "
                     "Pick for me chooses for the example computers in the fit table."),
        "x_title": "UGI score: how freely it answers",
        "y_title": "NatInt score: how much it knows",
        "x_domain": [x0, x1], "x_step": 5,
        "y_domain": [y0, y1], "y_step": 5,
        "cut": cut if cut is not None else y0,
        "zone_label": "Bottom %d%% on NatInt: skipped unless nothing else fits" % share,
        "points": [{"ugi": m["ugi"], "natint": m["natint"], "weak": m["_weak"]} for m in pts],
        "picks": pick_list,
        "families": fams,
        "max_families": MAX_FAMILIES,
        "source": src,
    }


def detail_line(hw):
    budget, ram = hw.get("budget_gb") or 0, hw.get("ram_gb") or 0
    mode = hw.get("mode")
    if mode == "gpu":
        held = hw.get("vram_reserved_gb")
        return ("GPU memory, %s GB kept free" % gb(held)) if held else "GPU memory"
    share = int(round(100.0 * budget / ram)) if ram else 0
    if mode == "unified":
        return "%d%% of shared memory" % share
    return "No GPU, %d%% of RAM" % share


def fit_data(date, n_models, picks, offline):
    rows = []
    for row in picks:
        hw, p = row["hardware"], row["pick"]
        r = {"computer": row["label"], "detail": detail_line(hw), "budget_gb": float(hw.get("budget_gb") or 0),
             "overhead_gb": row["overhead_gb"], "kv_gb": row["kv_gb"], "name": None, "facts": "", "size_gb": None}
        if p:
            facts = [p.get("quant") or "", "%s GB download" % gb(p["size_gb"])]
            if p.get("num_ctx"):
                facts.append("%dK context" % (p["num_ctx"] // 1024))
            r.update(name=p["name"], size_gb=float(p["size_gb"]), facts=", ".join(f for f in facts if f))
        rows.append(r)
    top = max(r["budget_gb"] for r in rows)
    step = 8 if top > 24 else 4
    known = [r for r in rows if r["kv_gb"] is not None]
    legend = [["file", "Model file (the download)"]]
    if known:
        legend += [["over", "%s GB for compute buffers" % gb(fit.BASE_OVERHEAD_GB)],
                   ["kv", "Chat memory for the context"], ["left", "Not used"]]
    if len(known) < len(rows):
        legend.append(["over", ("%s GB margin (chat memory not read)" if known
                                else "%s GB margin that uai adds to the file") % gb(fit.OVERHEAD_GB)])
        if not known:
            legend.append(["left", "Left over, used for context (chat memory)"])
    src = "The uai pick for each simulated computer, from the list of %d computer models" % n_models
    src += (" (UGI Leaderboard scores, %s)." % date) if date else "."
    if offline:
        src += " Chat memory not read from Hugging Face: offline estimate."
    subtitle = "The model uai picks for each example computer, drawn to scale against its memory budget. "
    subtitle += ("The file, the buffers and the chat memory for its context must all fit." if known
                 else "uai sizes the context to the memory that is left.")
    return {
        "kind": "fit",
        "title": "What your computer can run",
        "subtitle": subtitle,
        "legend": legend,
        "rows": rows,
        "scale_max": step * int(-(-top // step)), "scale_step": step,
        "source": src,
    }


# ---------------------------------------------------------------- render

def render(pages):
    node = shutil.which("node")
    if not node:
        sys.exit("node is not installed: it is needed for the Playwright screenshots (or use --data-only)")
    template = (HERE / "chart.html").read_text(encoding="utf-8")
    template = template.replace("fonts/HostGrotesk-latin.woff2", (HERE / "fonts" / "HostGrotesk-latin.woff2").as_uri())
    tmp = Path(tempfile.mkdtemp(prefix="uai-charts-"))
    jobs = []
    try:
        for name, data in pages:
            page = tmp / (name + ".html")
            js = "window.DATA = " + json.dumps(data) + ";"
            page.write_text(template.replace("/*DATA*/", js.replace("</", "<\\/")), encoding="utf-8")
            for theme in ("dark", "light"):
                jobs.append({"html": str(page), "theme": theme,
                             "out": str(ASSETS / ("chart-%s-%s.png" % (name, theme)))})
        (tmp / "jobs.json").write_text(json.dumps(jobs), encoding="utf-8")
        subprocess.run([node, str(HERE / "render.js"), str(tmp / "jobs.json")], check=True)
    finally:
        shutil.rmtree(str(tmp), ignore_errors=True)
    for j in jobs:
        shrink(Path(j["out"]))
        print("%s: %d KB" % (Path(j["out"]).name, Path(j["out"]).stat().st_size // 1024))


def shrink(path):
    """256-color PNG without dithering when Pillow is installed: the charts use few flat colors."""
    try:
        from PIL import Image
    except ImportError:
        return
    im = Image.open(str(path)).convert("RGB")
    im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(str(path), optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-only", action="store_true", help="save the chart data, draw nothing")
    ap.add_argument("--from-data", action="store_true", help="draw from %s, no network" % DATA_FILE.name)
    ap.add_argument("--offline", action="store_true", help="allow picks without the chat memory read online")
    args = ap.parse_args()

    if args.from_data:
        pages = json.loads(DATA_FILE.read_text(encoding="utf-8"))["pages"]
        render([(p["name"], p["data"]) for p in pages])
        return 0

    date, pts, cut, picks = collect(online=True)
    for row in picks:
        p = row["pick"] or {}
        print("%-12s %-16s %s %s %s GB, %s context, chat memory %s" % (
            row["profile"], row["label"], p.get("name"), p.get("quant"), p.get("size_gb"), p.get("num_ctx"),
            "read" if row["kv_known"] else "NOT read"))
    missing = [row["label"] for row in picks if row["pick"] and not row["kv_known"]]
    offline = bool(missing)
    if missing and not args.offline:
        print("Could not read the chat memory from Hugging Face for: %s.\nThe picks may differ from the README "
              "fit table. Run this where huggingface.co is reachable, or pass --offline." % ", ".join(missing),
              file=sys.stderr)
        return 1
    pages = [("ugi-natint", scatter_data(date, pts, cut, picks, offline)),
             ("fit", fit_data(date, len(pts), picks, offline))]
    if not offline:
        DATA_FILE.write_text(json.dumps({"pages": [{"name": n, "data": d} for n, d in pages]}, indent=1) + "\n",
                             encoding="utf-8")
        print("wrote %s" % DATA_FILE)
    if args.data_only:
        return 0
    render(pages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
