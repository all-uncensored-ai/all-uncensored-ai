"""Tests for scripts/update_models.py (the weekly list updater). No network: saved responses in
tests/fixtures/update_models."""
import copy
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
FIX = Path(__file__).resolve().parent / "fixtures" / "update_models"
spec = importlib.util.spec_from_file_location("update_models", ROOT / "scripts" / "update_models.py")
um = importlib.util.module_from_spec(spec)
spec.loader.exec_module(um)


def fixture(name):
    return (FIX / name).read_bytes()


def existing(name, repo, **kw):
    m = {"id": "c-" + name.lower(), "platform": "computer", "i": 0, "name": name, "author": "acme", "base": "x",
         "letter": "A", "params": "8B", "thinking": False, "vision": False, "api": False, "date": "Sep 2026",
         "ugi": 10.0, "natint": 10.0, "score": 10.0, "answers": "8/10", "w10": 8, "popular": False, "dl": 5,
         "size": 4.9, "qs": {"Q4_K_M": [4.9, 1]}, "uses": [], "good": "g", "fit": "f",
         "cmd": "ollama run hf.co/%s:Q4_K_M" % repo, "gguf": repo, "hf": "https://huggingface.co/acme/" + name,
         "apiUrl": None, "app": "Ollama"}
    m.update(kw)
    return m


def base_doc():
    return {"page": {"stats": ["1 models, junk and copies removed", "0 ready to use by API",
                               "Scores from the UGI Leaderboard, Oct 2026"]},
            "uses": {"computer": [{"key": "fast", "label": "Fast", "count": 0}]},
            "models": [existing("Old-Model-8B", "quant/Old-Model-8B-GGUF")]}


def make_fetch(down=(), missing_blobs=()):
    """Fake urllib fetch keyed on URL parts. `down`: substrings whose request fails."""
    def fetch(url, timeout=0, retries=0):
        for d in down:
            if d in url:
                raise RuntimeError("down: " + d)
        if "ugi-leaderboard-data.csv" in url:
            return fixture("ugi.csv")
        if "/api/models?" in url:
            if "search=Origin" in url:
                return fixture("search_origin.json")
            if "search=Fresh" in url or "search=Dumb" in url or "search=Old" in url:
                return b"[]"
            return fixture("search.json")
        if "quant/Fresh-Heretic-12B-GGUF?blobs=true" in url:
            return fixture("model_fresh.json")
        if "bart/Origin-9B-GGUF?blobs=true" in url:
            return fixture("model_origin.json")
        if "quant/Giant-Unscored-70B-heretic-GGUF?blobs=true" in url:
            return fixture("model_giant.json")
        raise RuntimeError("unexpected url " + url)
    return fetch


class Sizes(unittest.TestCase):
    def test_split_files_summed_and_counted(self):
        sib = [{"rfilename": "m.Q4_K_M-00001-of-00002.gguf", "size": 20 * 10**9},
               {"rfilename": "m.Q4_K_M-00002-of-00002.gguf", "size": 22 * 10**9},
               {"rfilename": "m.Q2_K.gguf", "size": 5 * 10**9},
               {"rfilename": "m.mmproj-f16.gguf", "size": 10**9},
               {"rfilename": "README.md", "size": 10}]
        q, mm = um.quants_from_siblings(sib)
        self.assertEqual(q["Q4_K_M"], (42 * 10**9, 2))
        self.assertEqual(q["Q2_K"], (5 * 10**9, 1))
        self.assertTrue(mm)
        self.assertNotIn("F16", q)

    def test_entry_sizes_and_platforms(self):
        info = {"tags": ["gguf"], "createdAt": "2026-11-05T10:00:00.000Z", "downloads": 70000, "likes": 12}
        sib = [{"rfilename": "s.Q4_K_M.gguf", "size": 2707514784}, {"rfilename": "s.Q4_K_S.gguf", "size": 2557007264},
               {"rfilename": "s.IQ4_XS.gguf", "size": 2450388384}, {"rfilename": "s.Q8_0.gguf", "size": 4482403744},
               {"rfilename": "s.mmproj-f16.gguf", "size": 672423616}]
        q, mm = um.quants_from_siblings(sib)
        es = um.build_entries("up/Small-4B-heretic-GGUF", info, None, q, mm)
        self.assertEqual([e["platform"] for e in es], ["computer", "phone"])
        comp, phone = es
        self.assertEqual(comp["qs"], {"Q4_K_M": [2.7, 1]})
        self.assertEqual(phone["qs"], {"Q4_K_M": 2.71, "Q4_K_S": 2.56, "IQ4_XS": 2.45})
        self.assertTrue(comp["vision"])
        self.assertTrue(comp["untested"])
        self.assertIsNone(comp["ugi"])
        self.assertEqual(comp["cmd"], "ollama run hf.co/up/Small-4B-heretic-GGUF:Q4_K_M")
        self.assertEqual(phone["cmd"], "up/Small-4B-heretic-GGUF")

    def test_big_model_not_on_phone(self):
        q = {"Q4_K_M": (42 * 10**9, 2)}
        es = um.build_entries("up/Big-70B-GGUF", {"tags": []}, None, q, False)
        self.assertEqual([e["platform"] for e in es], ["computer"])
        self.assertEqual(es[0]["qs"]["Q4_K_M"], [42.0, 2])


class Merge(unittest.TestCase):
    def run_grow(self, doc=None, **kw):
        doc = doc or base_doc()
        notes = []
        with mock.patch.object(um, "fetch", make_fetch(**kw)):
            res = um.grow(doc, lambda repos: set(), notes, max_new=10)
        return doc, res, notes

    def test_adds_scored_and_unscored_and_filters_junk(self):
        doc, (added, dropped, refreshed), notes = self.run_grow()
        names = sorted(m["name"] for m in doc["models"])
        self.assertEqual(names, ["Fresh-Heretic-12B", "Giant-Unscored-70B-heretic", "Old-Model-8B", "Origin-9B", "Origin-9B"])
        self.assertEqual(len(added), 4)   # 2 uncensored + original on computer and phone
        self.assertEqual(notes, [])
        fresh = next(m for m in doc["models"] if m["name"] == "Fresh-Heretic-12B")
        self.assertEqual((fresh["ugi"], fresh["natint"], fresh["score"], fresh["answers"]), (50.1, 30.4, 40.25, "8.5/10"))
        self.assertTrue(fresh["vision"])
        self.assertNotIn("untested", fresh)
        self.assertEqual(fresh["hf"], "https://huggingface.co/acme/Fresh-Heretic-12B")
        self.assertEqual(fresh["gguf"], "quant/Fresh-Heretic-12B-GGUF")   # best-downloaded copy only
        giant = next(m for m in doc["models"] if m["name"].startswith("Giant"))
        self.assertIn("untested", giant)
        self.assertIsNone(giant["ugi"])
        self.assertEqual(giant["qs"]["Q4_K_M"], [42.0, 2])
        self.assertEqual(giant["platform"], "computer")
        # dumb (W/10 5), junk name, unpopular, stale and already-listed repos stay out
        self.assertFalse(any("Dumb" in m["name"] or "test" in m["name"] or "nobody" in m["name"]
                             or "stale" in m["name"] for m in doc["models"]))
        self.assertEqual(sum(1 for m in doc["models"] if "Old-Model" in m["name"]), 1)

    def test_scores_refreshed_order_and_stats(self):
        doc, (added, dropped, refreshed), _ = self.run_grow()
        old = next(m for m in doc["models"] if m["name"] == "Old-Model-8B")
        self.assertEqual((old["ugi"], old["natint"], old["w10"], old["answers"]), (41.5, 22.2, 9.0, "9/10"))
        self.assertEqual(refreshed, 1)
        self.assertEqual([m["i"] for m in doc["models"]], [0, 1, 2, 3, 0])
        self.assertEqual([m for m in doc["models"] if m["platform"] == "computer"][-1]["name"], "Giant-Unscored-70B-heretic")   # unscored last
        self.assertTrue(doc["page"]["stats"][0].startswith("5 models"))
        self.assertTrue(doc["page"]["stats"][2].startswith("Scores from the UGI Leaderboard, "))
        self.assertNotIn("Oct 2026", doc["page"]["stats"][2])
        self.assertEqual(doc["uses"]["computer"][0]["count"], sum(1 for m in doc["models"] if "fast" in m["uses"]))

    def test_missing_repo_is_dropped_others_kept(self):
        doc = base_doc()
        doc["models"].append(existing("Gone-8B", "quant/Gone-8B-GGUF"))
        notes = []
        with mock.patch.object(um, "fetch", make_fetch()):
            added, dropped, _ = um.grow(doc, lambda repos: {"quant/Gone-8B-GGUF"}, notes, max_new=10)
        self.assertEqual([m["name"] for m in dropped], ["Gone-8B"])
        self.assertNotIn("Gone-8B", [m["name"] for m in doc["models"]])
        self.assertIn("Old-Model-8B", [m["name"] for m in doc["models"]])

    def test_untested_entry_gets_scores_when_board_has_it(self):
        doc = base_doc()
        doc["models"][0]["untested"] = "no scores yet"
        doc["models"][0]["ugi"] = None
        self.run_grow(doc=doc)
        old = next(m for m in doc["models"] if m["name"] == "Old-Model-8B")
        self.assertNotIn("untested", old)
        self.assertEqual(old["ugi"], 41.5)


class KindAndPair(unittest.TestCase):
    def test_new_are_uncensored_and_kind_pair_kept(self):
        doc = base_doc()
        orig = existing("Orig-8B", "quant/Orig-8B-GGUF", kind="original", pair="c-old-model-8b")
        doc["models"][0].update({"kind": "uncensored", "pair": "c-orig-8b"})
        doc["models"].append(orig)
        with mock.patch.object(um, "fetch", make_fetch()):
            added, _, _ = um.grow(doc, lambda r: set(), [], max_new=10)
        self.assertTrue(added and all(e["kind"] == "uncensored" for e in added if not e["name"].startswith("Origin")))
        by = {m["name"]: m for m in doc["models"]}
        self.assertEqual(by["Orig-8B"]["kind"], "original")
        self.assertEqual(by["Orig-8B"]["pair"], "c-old-model-8b")
        self.assertEqual(by["Old-Model-8B"]["pair"], "c-orig-8b")

    def test_pair_cleared_when_partner_dropped(self):
        doc = base_doc()
        doc["models"][0]["pair"] = "c-gone-8b"
        doc["models"].append(existing("Gone-8B", "quant/Gone-8B-GGUF", kind="original", pair="c-old-model-8b"))
        with mock.patch.object(um, "fetch", make_fetch()):
            um.grow(doc, lambda r: {"quant/Gone-8B-GGUF"}, [], max_new=10)
        self.assertNotIn("pair", next(m for m in doc["models"] if m["name"] == "Old-Model-8B"))


class Originals(unittest.TestCase):
    def test_new_official_original_added_on_both_lists_with_maker(self):
        doc = base_doc()
        with mock.patch.object(um, "fetch", make_fetch()):
            um.grow(doc, lambda r: set(), [], max_new=10)
        orig = [m for m in doc["models"] if m.get("kind") == "original"]
        self.assertEqual(sorted(m["platform"] for m in orig), ["computer", "phone"])
        o = orig[0]
        self.assertEqual((o["name"], o["maker"], o["base"]), ("Origin-9B", "Qwen", "Origin 9B"))
        self.assertEqual(o["gguf"], "bart/Origin-9B-GGUF")
        self.assertEqual(o["ugi"], 12.0)
        self.assertIsNone(o["pair"])   # no uncensored version of it in this list
        self.assertNotIn("meta", {m["maker"] for m in doc["models"] if "maker" in m})   # not a listed maker
        self.assertTrue(all(m["kind"] == "uncensored" for m in doc["models"] if m["name"].startswith(("Fresh", "Giant"))))

    def test_link_pairs_sets_empty_pairs_only(self):
        a = existing("Het-9B", "q/Het-9B-GGUF", id="c-het", kind="uncensored", base="Origin 9B", score=30)
        b = existing("Het2-9B", "q/Het2-9B-GGUF", id="c-het2", kind="uncensored", base="Origin 9B", score=20, pair="c-het")
        o = existing("Origin-9B", "q/Origin-9B-GGUF", id="c-origin", kind="original", base="Origin 9B", pair=None)
        ph = existing("Het-9B", "q/Het-9B-GGUF", id="p-het", platform="phone", kind="uncensored", base="Origin 9B")
        models = [a, b, o, ph]
        um.link_pairs(models)
        self.assertEqual(a["pair"], "c-origin")
        self.assertEqual(b["pair"], "c-het")
        self.assertEqual(o["pair"], "c-het")
        self.assertIsNone(ph.get("pair"))   # other platform: no original there

    def test_new_uncensored_with_same_base_gets_pair(self):
        doc = base_doc()
        doc["models"].append(existing("Origin-9B", "bart/Origin-9B-GGUF", id="c-origin", kind="original",
                                      base="Origin 9B", pair=None))
        orig_info = {"tags": ["gguf", "base_model:quantized:Qwen/Origin-9B"], "downloads": 90000}
        es = um.build_entries("x/Origin-9B-heretic-GGUF", orig_info, None, {"Q4_K_M": (5500000000, 1)}, False)
        self.assertEqual(es[0]["maker"], "Qwen")
        self.assertEqual(es[0]["base"], "Origin 9B")
        doc["models"].append(es[0])
        um.link_pairs(doc["models"])
        self.assertEqual(es[0]["pair"], "c-origin")


class Failures(unittest.TestCase):
    def test_ugi_down_keeps_list_and_notes_it(self):
        doc = base_doc()
        before = copy.deepcopy(doc["models"])
        notes = []
        with mock.patch.object(um, "fetch", make_fetch(down=["ugi-leaderboard-data"])):
            added, dropped, refreshed = um.grow(doc, lambda r: set(), notes)
        self.assertEqual((added, dropped, refreshed), ([], [], 0))
        self.assertEqual([m["name"] for m in doc["models"]], [m["name"] for m in before])
        self.assertEqual(doc["models"][0]["ugi"], 10.0)
        self.assertEqual(len(notes), 1)
        self.assertIn("UGI", notes[0])
        self.assertIn("Oct 2026", doc["page"]["stats"][2])   # date line untouched

    def test_hf_search_down_keeps_list_but_refreshes_scores(self):
        doc = base_doc()
        notes = []
        with mock.patch.object(um, "fetch", make_fetch(down=["/api/models?"])):
            added, dropped, refreshed = um.grow(doc, lambda r: set(), notes)
        self.assertEqual(added, [])
        self.assertEqual(len(doc["models"]), 1)
        self.assertEqual(doc["models"][0]["ugi"], 41.5)
        self.assertIn("Hugging Face search unavailable", notes[0])

    def test_commit_message_mentions_failures(self):
        status = {"ok": ["a/b"], "missing": [], "unchecked": [], "source": "data/models.json", "added": ["X (computer)"],
                  "dropped": [], "refreshed": 2, "notes": ["UGI Leaderboard unavailable (boom)"]}
        msg = um.build_commit_message(3, status)
        self.assertIn("1 added", msg)
        self.assertIn("UGI Leaderboard unavailable", msg)
        self.assertNotIn("Co-Authored", msg)


class RepoFileIsSourceOfTruth(unittest.TestCase):
    def run_main(self, tmp, fetch, extra=()):
        data = Path(tmp) / "data"
        out = Path(tmp) / "out"
        with mock.patch.object(um, "fetch", fetch), \
                mock.patch.object(um, "check_all", lambda repos, **kw: {r: "ok" for r in repos}), \
                mock.patch.object(um, "try_normalize", lambda raw: None):
            rc = um.main(["--data-dir", str(data), "--out-dir", str(out), "--commit-message",
                          str(Path(tmp) / "msg.txt"), *extra])
        return rc, out

    def test_repo_file_is_merged_never_replaced_by_site_list(self):
        site = json.dumps({"page": {}, "models": [existing("Site-Only-8B", "quant/Site-Only-8B-GGUF")]}).encode()
        hand = base_doc()
        hand["models"].append(existing("Hand-Added-35B", "quant/Hand-Added-35B-GGUF", untested="hand added",
                                       ugi=None, natint=None, score=None, w10=None, answers=None))
        calls = []
        inner = make_fetch()

        def fetch(url, timeout=0, retries=0):
            calls.append(url)
            if "0xcodila.com" in url:
                return site
            return inner(url, timeout, retries)

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "data").mkdir()
            (Path(tmp) / "data" / "models.json").write_text(json.dumps(hand), encoding="utf-8")
            rc, out = self.run_main(tmp, fetch)
            self.assertEqual(rc, 0)
            names = {m["name"] for m in json.loads((out / "models.json").read_text(encoding="utf-8"))["models"]}
            self.assertIn("Hand-Added-35B", names)
            self.assertIn("Old-Model-8B", names)
            self.assertIn("Fresh-Heretic-12B", names)
            self.assertNotIn("Site-Only-8B", names)
            self.assertFalse(any("0xcodila.com" in c for c in calls))
            self.assertIn("Added:", (Path(tmp) / "msg.txt").read_text(encoding="utf-8"))
            # the input file was not touched
            self.assertEqual(json.loads((Path(tmp) / "data" / "models.json").read_text(encoding="utf-8")), hand)

    def test_site_list_is_only_a_seed_when_repo_file_missing(self):
        site = json.dumps({"page": {"stats": []}, "models": [existing("Site-Only-8B", "quant/Site-Only-8B-GGUF")]}).encode()
        inner = make_fetch()

        def fetch(url, timeout=0, retries=0):
            return site if "0xcodila.com" in url else inner(url, timeout, retries)

        with tempfile.TemporaryDirectory() as tmp:
            rc, out = self.run_main(tmp, fetch)
            self.assertEqual(rc, 0)
            names = {m["name"] for m in json.loads((out / "models.json").read_text(encoding="utf-8"))["models"]}
            self.assertIn("Site-Only-8B", names)
            self.assertIn("Fresh-Heretic-12B", names)

    def test_all_sources_down_leaves_file_byte_identical(self):
        hand = json.dumps(base_doc(), indent=2) + "\n"

        def fetch(url, timeout=0, retries=0):
            raise RuntimeError("offline")

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "data").mkdir()
            (Path(tmp) / "data" / "models.json").write_text(hand, encoding="utf-8")
            rc, out = self.run_main(tmp, fetch)
            self.assertEqual(rc, 0)
            self.assertEqual((out / "models.json").read_text(encoding="utf-8"), hand)
            self.assertIn("unavailable", (Path(tmp) / "msg.txt").read_text(encoding="utf-8"))


class Reader(unittest.TestCase):
    def test_uai_normalize_reads_grown_list(self):
        import sys
        sys.path.insert(0, str(ROOT))
        from uai.models import normalize
        doc = base_doc()
        with mock.patch.object(um, "fetch", make_fetch()):
            um.grow(doc, lambda r: set(), [], max_new=10)
        self.assertEqual(len(normalize(doc)), 5)



class ClosedSourcePageTests(unittest.TestCase):
    def test_closed_source_page_links_to_open_gguf_repo(self):
        doc = {"models": [
            {"name": "A", "gguf": "mradermacher/A-i1-GGUF", "hf": "https://huggingface.co/darkc0de/A"},
            {"name": "B", "gguf": "bartowski/B-GGUF", "hf": "https://huggingface.co/org/B"},
            {"name": "C", "gguf": "gone/C-GGUF", "hf": "https://huggingface.co/org/C"},
        ]}
        fixed = um.point_closed_sources_to_gguf(
            doc, missing=["darkc0de/A", "org/C", "gone/C-GGUF"], ok=["mradermacher/A-i1-GGUF", "bartowski/B-GGUF"])
        self.assertEqual(fixed, ["darkc0de/A"])
        self.assertEqual(doc["models"][0]["hf"], "https://huggingface.co/mradermacher/A-i1-GGUF")
        self.assertEqual(doc["models"][1]["hf"], "https://huggingface.co/org/B")   # source page fine: kept
        self.assertEqual(doc["models"][2]["hf"], "https://huggingface.co/org/C")   # GGUF gone too: left for the drop step


if __name__ == "__main__":
    unittest.main()
