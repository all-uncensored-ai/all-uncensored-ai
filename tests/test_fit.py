import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uai import detect, fit, models  # noqa: E402
from uai.models import Model  # noqa: E402

SAMPLE = models.normalize((ROOT / "data" / "models.sample.json").read_text(encoding="utf-8"))


def hw(mode="gpu", budget=12.0, ram=32.0, vram=None, disk=500.0):
    if vram is None:
        vram = budget if mode == "gpu" else 0.0
    return {"mode": mode, "budget_gb": budget, "ram_gb": ram, "vram_gb": vram, "free_disk_gb": disk, "gpus": []}


def mk(id_, ugi=None, natint=None, sizes=(5.0,), vision=False, family="", params=None, device="computer"):
    quants = dict(zip(fit.LADDER, sizes))
    return Model(id=id_, name=id_.title(), family=family, device=device, params_b=params, ugi=ugi,
                 natint=natint, vision=vision, hf_repo="test-org/%s-GGUF" % id_, quants=quants)


class BestQuantTests(unittest.TestCase):
    def test_exactly_at_budget_fits(self):
        m = mk("a", sizes=(10.5, 9.0))
        self.assertEqual(fit.best_quant(m, hw(budget=12.0)), ("Q4_K_M", 10.5, "fits"))

    def test_just_over_budget_steps_down_the_ladder(self):
        m = mk("a", sizes=(10.51, 9.0, 8.0, 7.0))
        self.assertEqual(fit.best_quant(m, hw(budget=12.0)), ("Q3_K_M", 9.0, "fits"))

    def test_ladder_order(self):
        m = mk("a", sizes=(20.0, 15.0, 9.0, 8.0))
        self.assertEqual(fit.best_quant(m, hw(mode="cpu", budget=11.0))[0], "IQ3_M")
        self.assertEqual(fit.best_quant(m, hw(mode="cpu", budget=9.6))[0], "Q2_K")

    def test_disk_limit_exact_and_below(self):
        m = mk("a", sizes=(9.0, 7.0))
        self.assertEqual(fit.best_quant(m, hw(budget=24.0, disk=14.0)), ("Q4_K_M", 9.0, "fits"))
        self.assertEqual(fit.best_quant(m, hw(budget=24.0, disk=13.9)), ("Q3_K_M", 7.0, "fits"))
        self.assertEqual(fit.best_quant(m, hw(budget=24.0, disk=11.0)), (None, None, "no"))

    def test_nothing_fits(self):
        m = mk("a", sizes=(40.0, 30.0, 28.0, 25.0))
        self.assertEqual(fit.best_quant(m, hw(mode="cpu", budget=9.6, ram=16.0)), (None, None, "no"))

    def test_no_sizes(self):
        self.assertEqual(fit.best_quant(Model(id="x", name="X"), hw()), (None, None, "no"))

    def test_non_ladder_quants_biggest_that_fits(self):
        m = Model(id="p", name="P", quants={"Q8_0": 8.5, "Q5_K_M": 5.7, "Q4_0": 4.6})
        self.assertEqual(fit.best_quant(m, hw(mode="cpu", budget=7.5)), ("Q5_K_M", 5.7, "fits"))

    def test_profiles_give_different_picks(self):
        picks = {p: fit.pick(SAMPLE, detect.detect(p))["pick"]["model"].id
                 for p in ("laptop-8gb", "laptop-16gb", "rtx3060", "rtx4090", "mac-64gb")}
        self.assertEqual(len(set(picks.values())), 4)  # laptop-16gb and rtx3060 share delta (Q3 vs Q4)
        self.assertEqual(picks["laptop-8gb"], "bravo-4b-vision")
        self.assertEqual(picks["rtx4090"], "foxtrot-32b")
        self.assertEqual(picks["mac-64gb"], "golf-70b")


class SlowLabelTests(unittest.TestCase):
    def test_gpu_spill_is_slow(self):
        # VRAM 12 + 50% of 32 GB RAM = 28 GB limit for size + 1.5
        self.assertEqual(fit.best_quant(mk("a", sizes=(20.0,)), hw(budget=12.0, ram=32.0))[2], "slow")
        self.assertEqual(fit.best_quant(mk("a", sizes=(26.5,)), hw(budget=12.0, ram=32.0))[2], "slow")
        self.assertEqual(fit.best_quant(mk("a", sizes=(26.6,)), hw(budget=12.0, ram=32.0))[2], "no")

    def test_slow_takes_first_ladder_quant_that_runs(self):
        m = mk("a", sizes=(42.5, 34.3, 31.9, 26.4))
        self.assertEqual(fit.best_quant(m, hw(budget=12.0, ram=32.0)), ("Q2_K", 26.4, "slow"))

    def test_fits_beats_slow(self):
        m = mk("a", sizes=(16.0, 10.0))
        self.assertEqual(fit.best_quant(m, hw(budget=12.0, ram=32.0)), ("Q3_K_M", 10.0, "fits"))

    def test_no_slow_outside_gpu_mode(self):
        for mode in ("cpu", "unified"):
            self.assertEqual(fit.best_quant(mk("a", sizes=(20.0,)), hw(mode=mode, budget=12.0, ram=32.0))[2], "no")

    def test_slow_needs_disk_too(self):
        self.assertEqual(fit.best_quant(mk("a", sizes=(20.0,)), hw(budget=12.0, ram=32.0, disk=20.0))[2], "no")


class NumCtxTests(unittest.TestCase):
    def test_tiers(self):
        cases = [(10.5, 8192), (9.51, 8192), (9.5, 16384), (7.51, 16384), (7.5, 32768),
                 (4.51, 32768), (4.5, 65536), (1.0, 65536), (20.0, 8192)]
        for size, want in cases:
            self.assertEqual(fit.num_ctx_for(12.0, size), want, size)

    def test_unknown(self):
        self.assertEqual(fit.num_ctx_for(12.0, None), 8192)
        self.assertEqual(fit.num_ctx_for(None, 5.0), 8192)


class RankPickTests(unittest.TestCase):
    def five(self):
        # ugi / natint percentiles: T 0, S .25, R .5, then P and Q share the top
        return [
            mk("p", ugi=50, natint=40, params=20, family="fam-a"),
            mk("q", ugi=40, natint=50, params=10, vision=True, family="fam-b"),
            mk("r", ugi=30, natint=30, family="fam-a"),
            mk("s", ugi=20, natint=20),
            mk("t", ugi=10, natint=10),
        ]

    def test_composite_percentiles(self):
        entries = {e["model"].id: e for e in fit.rank(self.five(), hw())}
        self.assertAlmostEqual(entries["p"]["composite"], 0.875)
        self.assertAlmostEqual(entries["r"]["composite"], 0.5)
        self.assertAlmostEqual(entries["t"]["composite"], 0.0)

    def test_rank_groups_labels_and_unscored_last(self):
        ms = [mk("big", ugi=99, natint=99, sizes=(40.0,)), mk("mid", ugi=50, natint=50),
              mk("low", ugi=10, natint=10), mk("none", sizes=(3.0,)),
              mk("spill", ugi=70, natint=70, sizes=(20.0,))]
        order = [(e["model"].id, e["label"]) for e in fit.rank(ms, hw(budget=12.0, ram=32.0))]
        self.assertEqual(order, [("mid", "fits"), ("low", "fits"), ("none", "fits"),
                                 ("spill", "slow"), ("big", "no")])

    def test_rank_filters_device(self):
        ms = self.five() + [mk("phone1", ugi=99, natint=99, device="phone")]
        self.assertNotIn("phone1", [e["model"].id for e in fit.rank(ms, hw())])
        self.assertEqual([e["model"].id for e in fit.rank(ms, hw(), device="phone")], ["phone1"])

    def test_vision_wins_near_tie(self):
        r = fit.pick(self.five(), hw())
        self.assertEqual(r["pick"]["model"].id, "q")
        self.assertEqual([b["model"].id for b in r["backups"]], ["p", "r"])
        self.assertTrue(any("images" in x for x in r["reasons"]))

    def test_order_tie_window(self):
        def e(id_, comp, vision):
            return {"model": mk(id_, vision=vision), "composite": comp}
        self.assertEqual([x["model"].id for x in fit._order([e("a", 0.80, False), e("b", 0.785, True)])], ["b", "a"])
        self.assertEqual([x["model"].id for x in fit._order([e("a", 0.80, False), e("b", 0.77, True)])], ["a", "b"])
        self.assertEqual([x["model"].id for x in fit._order([e("u", None, True), e("a", 0.1, False)])], ["a", "u"])

    def test_no_tiebreak_when_gap_is_large(self):
        ms = self.five()
        ms[1].natint = 35  # q drops below p by more than 0.02
        self.assertEqual(fit.pick(ms, hw())["pick"]["model"].id, "p")

    def test_weak_natint_skipped(self):
        # 9 models: "dumb" has the top UGI and the 2nd lowest NatInt (bottom 25%), so it leads on
        # composite (0.5625) while every other model sits at 0.5 or below.
        others = [("a", 10, 90), ("b", 20, 80), ("c", 30, 70), ("d", 40, 60), ("e", 50, 50),
                  ("f", 60, 40), ("g", 70, 30), ("z", 80, 1)]
        ms = [mk("dumb", ugi=99, natint=2)] + [mk(i, ugi=u, natint=n) for i, u, n in others]
        r = fit.pick(ms, hw())
        ranked = [e["model"].id for e in fit.rank(ms, hw())]
        self.assertEqual(ranked[0], "dumb")  # best composite on paper
        self.assertEqual(r["pick"]["model"].id, "a")
        self.assertEqual(r["skipped"], ["dumb"])
        self.assertTrue(any("bottom 25%" in x for x in r["reasons"]))

    def test_weak_natint_used_when_nothing_else_fits(self):
        ms = [mk("dumb", ugi=99, natint=1, sizes=(2.0,)), mk("a", ugi=60, natint=60, sizes=(30.0,)),
              mk("b", ugi=50, natint=50, sizes=(30.0,)), mk("c", ugi=40, natint=40, sizes=(30.0,))]
        r = fit.pick(ms, hw(mode="cpu", budget=4.8, ram=8.0))
        self.assertEqual(r["pick"]["model"].id, "dumb")

    def test_unscored_last_and_two_backups(self):
        ms = [mk("none", sizes=(3.0,), params=70), mk("a", ugi=60, natint=60), mk("b", ugi=50, natint=50),
              mk("c", ugi=40, natint=40), mk("d", ugi=30, natint=30)]
        r = fit.pick(ms, hw())
        self.assertEqual(r["pick"]["model"].id, "a")
        self.assertEqual(len(r["backups"]), 2)
        self.assertNotIn("none", [b["model"].id for b in r["backups"]])

    def test_slow_only_pick(self):
        ms = [mk("a", ugi=60, natint=60, sizes=(20.0,)), mk("b", ugi=50, natint=50, sizes=(22.0,))]
        r = fit.pick(ms, hw(budget=12.0, ram=32.0))
        self.assertEqual(r["pick"]["label"], "slow")
        self.assertIn("CPU", r["reasons"][0])

    def test_nothing_fits(self):
        r = fit.pick([mk("a", ugi=1, natint=1, sizes=(90.0,))], hw(mode="cpu", budget=4.8, ram=8.0))
        self.assertIsNone(r["pick"])
        self.assertEqual(r["backups"], [])
        self.assertTrue(r["reasons"])

    def test_reasons_are_plain_text(self):
        r = fit.pick(SAMPLE, detect.detect("laptop-16gb"))
        text = " ".join(r["reasons"])
        self.assertIn("Q3_K_M", text)
        self.assertNotIn("\u2014", text)
        self.assertTrue(all(isinstance(x, str) and x.endswith(".") for x in r["reasons"]))


class FitQueryTests(unittest.TestCase):
    HW = hw(budget=12.0, ram=32.0)

    def q(self, text, **kw):
        return fit.fit_query(text, SAMPLE, kw.get("hw", self.HW), online=kw.get("online", True))

    def test_by_name_and_id(self):
        for text in ("Delta 14B Uncensored", "delta-14b", "delta 14b"):
            r = self.q(text)
            self.assertEqual(r["source"], "list", text)
            self.assertEqual(r["model"].id, "delta-14b")
            self.assertEqual((r["quant"], r["label"]), ("Q4_K_M", "fits"))
            self.assertEqual(r["ref"], "hf.co/test-org/delta-14b-uncensored-GGUF:Q4_K_M")
            self.assertEqual(r["num_ctx"], 16384)

    def test_ollama_command_with_quant(self):
        r = self.q("ollama run hf.co/test-org/alpha-9b-uncensored-GGUF:Q3_K_M")
        self.assertEqual(r["model"].id, "alpha-9b")
        self.assertEqual(r["requested_quant"], "Q3_K_M")
        self.assertEqual((r["quant"], r["label"]), ("Q3_K_M", "fits"))

    def test_hf_ref_and_org_repo(self):
        r = self.q("hf.co/test-org/alpha-9b-uncensored-GGUF:Q4_K_M")
        self.assertEqual((r["model"].id, r["quant"]), ("alpha-9b", "Q4_K_M"))
        r = self.q("test-org/alpha-9b-uncensored-GGUF")
        self.assertEqual((r["model"].id, r["quant"], r["requested_quant"]), ("alpha-9b", "Q4_K_M", None))

    def test_requested_quant_too_big(self):
        r = self.q("hf.co/test-org/echo-27b-vision-uncensored-GGUF:Q4_K_M", hw=hw(budget=16.0, ram=32.0))
        self.assertEqual(r["requested_label"], "slow")
        self.assertEqual((r["quant"], r["label"]), ("Q3_K_M", "fits"))
        self.assertTrue(r["notes"])

    def test_does_not_fit_gives_alternative(self):
        r = self.q("golf-70b", hw=hw(mode="cpu", budget=9.6, ram=16.0))
        self.assertEqual(r["label"], "no")
        self.assertIn("Does not fit", r["verdict"])
        alt = r["alternative"]
        self.assertEqual(alt["label"], "fits")
        self.assertEqual(alt["model"].family, "testfam-a")  # same family first

    def test_slow_gives_alternative(self):
        r = self.q("golf-70b")
        self.assertEqual(r["label"], "slow")
        self.assertIsNotNone(r["alternative"])

    def test_hugging_face_lookup(self):
        info = {"quants": {"Q4_K_M": 4.9, "Q8_0": 8.5}, "files": {"Q4_K_M": "m.Q4_K_M.gguf"}, "id": "o/m-8B-GGUF"}
        with mock.patch.object(fit, "hf_lookup", return_value=info) as look:
            r = self.q("ollama run hf.co/o/m-8B-GGUF:Q4_K_M")
        look.assert_called_once_with("o/m-8B-GGUF")
        self.assertEqual(r["source"], "huggingface")
        self.assertEqual((r["quant"], r["size_gb"], r["label"]), ("Q4_K_M", 4.9, "fits"))
        self.assertEqual(r["model"].params_b, 8.0)

    def test_offline_means_size_unknown(self):
        with mock.patch.object(fit, "hf_lookup", side_effect=fit.LookupFailed("offline", "no network")):
            r = self.q("o/m-GGUF:Q3_K_M")
        self.assertEqual(r["label"], "unknown")
        self.assertEqual(r["ref"], "hf.co/o/m-GGUF:Q3_K_M")
        self.assertIn("unknown", r["verdict"].lower())
        self.assertIsNotNone(r["alternative"])

    def test_offline_flag_skips_network(self):
        with mock.patch.object(fit, "hf_lookup") as look:
            r = self.q("o/m-GGUF", online=False)
        look.assert_not_called()
        self.assertEqual((r["label"], r["quant"]), ("unknown", "Q4_K_M"))

    def test_hf_not_found(self):
        with mock.patch.object(fit, "hf_lookup", side_effect=fit.LookupFailed("not_found", "gone")):
            r = self.q("o/missing")
        self.assertEqual(r["label"], "not_found")

    def test_repo_without_gguf(self):
        with mock.patch.object(fit, "hf_lookup", return_value={"quants": {}, "files": {}, "id": "o/raw"}):
            r = self.q("o/raw")
        self.assertEqual(r["label"], "no")
        self.assertIn("GGUF", r["verdict"])

    def test_unknown_name(self):
        r = self.q("Alpha 9 Uncensord")
        self.assertEqual(r["label"], "not_found")
        self.assertIn("Alpha 9B Uncensored", r["suggestions"])
        self.assertEqual(self.q("")["label"], "not_found")

    def test_fit_dict_is_json_ready(self):
        import json
        d = fit.fit_dict(self.q("golf-70b"), self.HW)
        json.dumps(d)
        self.assertEqual(d["install_cmd"], "uai install golf-70b --yes")
        self.assertTrue(d["ollama_cmd"].startswith("ollama run hf.co/"))


class SiblingsTests(unittest.TestCase):
    def test_sizes_from_siblings(self):
        sib = [
            {"rfilename": "m.Q4_K_M.gguf", "size": 4_900_000_000},
            {"rfilename": "Q8_0/m-Q8_0-00001-of-00002.gguf", "size": 5_000_000_000},
            {"rfilename": "Q8_0/m-Q8_0-00002-of-00002.gguf", "lfs": {"size": 3_500_000_000}},
            {"rfilename": "mmproj-m-f16.gguf", "size": 900_000_000},
            {"rfilename": "README.md", "size": 1000},
            {"rfilename": "m.IQ3_M.gguf"},
        ]
        sizes, files = fit.sizes_from_siblings(sib)
        self.assertEqual(sizes, {"Q4_K_M": 4.9, "Q8_0": 8.5})
        self.assertEqual(files["Q8_0"], "Q8_0/m-Q8_0-00001-of-00002.gguf")


if __name__ == "__main__":
    unittest.main()
