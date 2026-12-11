"""Shared helpers for the FEATURES tests (no tests in here).

If a CORE module is not there yet, a tiny stub is installed in sys.modules for these
tests only. Real modules are always preferred.
"""

import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uai  # noqa: E402


def _install(name, factory):
    try:
        __import__(name)
    except ModuleNotFoundError as e:
        if e.name != name:
            raise
        mod = factory()
        sys.modules[name] = mod
        setattr(uai, name.split(".", 1)[1], mod)


def _stub_ui():
    m = types.ModuleType("uai.ui")
    m.info = lambda msg: print(msg)
    m.ok = lambda msg: print("OK " + str(msg))
    m.warn = lambda msg: print("Note: " + str(msg), file=sys.stderr)
    m.err = lambda msg: print("Error: " + str(msg), file=sys.stderr)
    m.ask_yes_no = lambda q, default=True, assume_yes=False: True if assume_yes else default
    m.ask = lambda prompt: ""
    m.table = lambda rows, headers: None
    m.box = lambda title, lines: print("\n".join([title] + list(lines)))
    m.print_json = lambda obj: print(json.dumps(obj, default=str))
    m.open_url = lambda url: None
    return m


def _stub_state():
    m = types.ModuleType("uai.state")
    m.HOME = Path(tempfile.gettempdir()) / "uai-test-home"

    def load():
        try:
            return json.loads((Path(m.HOME) / "state.json").read_text())
        except (OSError, ValueError):
            return {}

    def save(d):
        Path(m.HOME).mkdir(parents=True, exist_ok=True)
        (Path(m.HOME) / "state.json").write_text(json.dumps(d))

    m.load, m.save = load, save
    return m


def _stub_models():
    m = types.ModuleType("uai.models")

    @dataclass
    class Model:
        id: str
        name: str
        family: str = ""
        device: str = "computer"
        params_b: Optional[float] = None
        ugi: Optional[float] = None
        natint: Optional[float] = None
        vision: bool = False
        hf_repo: str = ""
        quants: Dict[str, float] = field(default_factory=dict)
        license: str = ""
        notes: str = ""

    def find(query, models):
        q = (query or "").lower()
        for x in models:
            if q in (x.id.lower(), x.name.lower(), x.hf_repo.lower()):
                return x
        return None

    def normalize(raw):
        items = raw.get("models", []) if isinstance(raw, dict) else raw
        return [Model(**{k: v for k, v in it.items() if k in Model.__dataclass_fields__}) for it in items]

    m.Model, m.find, m.normalize = Model, find, normalize
    m.load_models = lambda: ([], "")
    return m


def _stub_fit():
    m = types.ModuleType("uai.fit")

    def num_ctx_for(budget_gb, size_gb):
        left = budget_gb - size_gb - 1.5
        return 8192 if left < 1 else 16384 if left < 3 else 32768 if left < 6 else 65536

    def best_quant(model, hw):
        for q in ("Q4_K_M", "Q3_K_M", "IQ3_M", "Q2_K"):
            s = model.quants.get(q)
            if s is not None and s + 1.5 <= hw.get("budget_gb", 0):
                return q, s, "fits"
        return None, None, "no"

    def rank(models, hw, device="computer"):
        out = []
        for x in models:
            if x.device != device:
                continue
            q, s, label = best_quant(x, hw)
            out.append({"model": x, "quant": q, "size_gb": s, "label": label, "composite": (x.ugi or 0) / 100.0})
        return sorted(out, key=lambda e: -e["composite"])

    def pick(models, hw):
        r = [e for e in rank(models, hw) if e["label"] == "fits"]
        return {"pick": r[0] if r else None, "backups": r[1:3], "reasons": []}

    m.num_ctx_for, m.best_quant, m.rank, m.pick = num_ctx_for, best_quant, rank, pick
    m.fit_query = lambda query, models, hw: {}
    return m


_install("uai.ui", _stub_ui)
_install("uai.state", _stub_state)
_install("uai.models", _stub_models)
_install("uai.fit", _stub_fit)

from uai import models as models_mod  # noqa: E402
from uai import state  # noqa: E402


def make_model(id, **kw):
    """A Model with spec fields; works with the real dataclass or the stub."""
    base = dict(id=id, name=kw.pop("name", id), family="", device="computer", params_b=None, ugi=None,
                natint=None, vision=False, hf_repo="", quants={}, license="", notes="")
    base.update(kw)
    fields = getattr(models_mod.Model, "__dataclass_fields__", base)
    extra = {k: v for k, v in base.items() if k not in fields}
    m = models_mod.Model(**{k: v for k, v in base.items() if k in fields})
    for k, v in extra.items():
        setattr(m, k, v)
    return m


def spec_num_ctx(budget_gb, size_gb):
    left = budget_gb - size_gb - 1.5
    return 8192 if left < 1 else 16384 if left < 3 else 32768 if left < 6 else 65536


class Args(types.SimpleNamespace):
    """argparse-like namespace with the global flags."""

    def __init__(self, **kw):
        kw.setdefault("json", False)
        kw.setdefault("yes", False)
        kw.setdefault("profile", None)
        super().__init__(**kw)


class FeatureTest(unittest.TestCase):
    """Temp HOME, clean OLLAMA_HOST, helpers to capture output."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="uai-feat-"))
        p = mock.patch.object(state, "HOME", self.tmp)
        p.start()
        self.addCleanup(p.stop)
        env = mock.patch.dict("os.environ", {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        import os
        os.environ.pop("OLLAMA_HOST", None)
        os.environ.pop("UAI_ALLOW_LARGE_DOWNLOAD", None)
        self.addCleanup(shutil.rmtree, str(self.tmp), True)

    def run_cmd(self, fn, *a):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = fn(*a)
        return code, out.getvalue(), err.getvalue()

    def run_json(self, fn, *a):
        code, out, err = self.run_cmd(fn, *a)
        try:
            return code, json.loads(out), err
        except ValueError:
            self.fail("stdout is not JSON:\n%s\n--- stderr:\n%s" % (out, err))
