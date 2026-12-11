import io
import json
import unittest
from contextlib import redirect_stdout
from unittest import mock

from uai import cli, fit, ui
from uai import detect as detect_mod
from uai import models as models_mod

RAW = {"models": [
    {"id": "u-ink", "name": "Inkling-2-Mini-Uncensored", "platform": "computer", "kind": "uncensored",
     "author": "AtomicChat", "base": "Inkling 2 Mini", "pair": "o-ink", "ugi": 50, "natint": 30, "w10": 10,
     "repo": "AtomicChat/Inkling-2-Mini-Uncensored-GGUF", "qs": {"Q4_K_M": [6.0, 1]}},
    {"id": "u-other", "name": "Other-heretic", "platform": "computer", "author": "someone", "base": "Other 7B",
     "ugi": 40, "natint": 20, "w10": 9, "repo": "someone/Other-heretic-GGUF", "qs": {"Q4_K_M": [4.0, 1]}},
    {"id": "o-ink", "name": "Inkling-2-Mini", "platform": "computer", "kind": "original",
     "maker": "Thinking Machines", "base": "Inkling 2 Mini", "pair": None, "ugi": 35, "natint": 32, "w10": 4,
     "repo": "maker/Inkling-2-Mini-GGUF", "qs": {"Q4_K_M": [6.0, 1]}},
    {"id": "o-big", "name": "Huge-Original", "platform": "computer", "kind": "original", "maker": "Big Lab",
     "base": "Huge", "ugi": 45, "natint": 50, "w10": 5, "repo": "big/Huge-GGUF", "qs": {"Q4_K_M": [90.0, 1]}},
]}


class KindTests(unittest.TestCase):
    def setUp(self):
        self.models = models_mod.normalize(RAW)
        self.hw = detect_mod.detect("rtx3060")

    def test_kind_fields_are_read(self):
        by = {m.id: m for m in self.models}
        self.assertEqual(by["u-ink"].kind, "uncensored")
        self.assertEqual(by["u-other"].kind, "uncensored")  # no kind field: uncensored, like every older list
        self.assertEqual(by["o-ink"].kind, "original")
        self.assertEqual(by["o-ink"].maker, "Thinking Machines")
        self.assertEqual(by["u-ink"].author, "AtomicChat")
        self.assertEqual(by["u-ink"].pair, "o-ink")
        self.assertEqual(by["u-ink"].w10, 10)
        self.assertEqual(by["u-ink"].device, "computer")

    def test_rank_filters_by_kind(self):
        kinds = {e["model"].kind for e in fit.rank(self.models, self.hw, "computer", "original")}
        self.assertEqual(kinds, {"original"})
        self.assertEqual(len(fit.rank(self.models, self.hw, "computer", "all")), 4)
        self.assertEqual({e["model"].kind for e in fit.rank(self.models, self.hw)}, {"uncensored"})

    def test_pick_both_and_difference(self):
        both = fit.pick_both(self.models, self.hw)
        self.assertEqual(both["uncensored"]["pick"]["model"].id, "u-ink")
        self.assertEqual(both["original"]["pick"]["model"].id, "o-ink")  # the 90 GB one does not fit
        text = " ".join(both["difference"])
        self.assertIn("uncensored 10 of 10, original 4 of 10", text)
        self.assertIn("refusals removed by AtomicChat", text)

    def test_pick_json_keeps_old_shape_and_adds_original(self):
        args = cli.parse_args(["pick", "--json", "--profile", "rtx3060"])
        buf = io.StringIO()
        ui.set_json_mode(True)
        try:
            with redirect_stdout(buf), mock.patch.object(ui, "_out", return_value=buf):
                cli.cmd_pick(args, self.hw, self.models, "test")
        finally:
            ui.set_json_mode(False)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["pick"]["id"], "u-ink")
        self.assertEqual(data["original"]["pick"]["id"], "o-ink")
        self.assertEqual(data["pick"]["kind"], "uncensored")
        self.assertTrue(data["difference"])

    def test_pick_original_only(self):
        r = fit.pick(self.models, self.hw, kind="original")
        self.assertEqual(r["pick"]["model"].id, "o-ink")

    def test_closest_fit_stays_in_the_same_kind(self):
        big = next(m for m in self.models if m.id == "o-big")
        alt = fit.closest_fit(big, self.models, self.hw)
        self.assertEqual(alt["model"].kind, "original")


if __name__ == "__main__":
    unittest.main()
