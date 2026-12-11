import json
import os
import sys
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import Args, FeatureTest, make_model, state  # noqa: E402

from uai import fit, ollama, update  # noqa: E402

OLD = make_model("old-8b", name="Old 8B", hf_repo="test-org/old-8b-GGUF", quants={"Q4_K_M": 5.0}, ugi=30, natint=30)
NEW = make_model("new-12b", name="New 12B", hf_repo="test-org/new-12b-GGUF", quants={"Q4_K_M": 7.5}, ugi=50, natint=45)

SAMPLE = json.dumps({"models": [
    {"id": "new-12b", "name": "New 12B", "device": "computer", "hf_repo": "test-org/new-12b-GGUF",
     "quants": {"Q4_K_M": 7.5}, "ugi": 50, "natint": 45},
    {"id": "tiny-1b", "name": "Tiny 1B", "device": "phone", "hf_repo": "test-org/tiny-1b-GGUF",
     "quants": {"Q4_K_M": 0.8}, "ugi": 20, "natint": 10},
]}).encode()


def ranked(*pairs):
    return [{"model": m, "quant": "Q4_K_M", "size_gb": 5.0, "label": "fits", "composite": c} for m, c in pairs]


class FetchTests(FeatureTest):
    def test_validate(self):
        items = update.validate(SAMPLE)
        self.assertEqual({m.id for m in items}, {"new-12b", "tiny-1b"})
        with self.assertRaises(update.UpdateError):
            update.validate(b"not json")
        with self.assertRaises(update.UpdateError):
            update.validate(b'{"models": []}')

    def test_fallback_url(self):
        seen = []

        def dl(url):
            seen.append(url)
            if url == update.PRIMARY_URL:
                raise urllib.error.URLError("offline")
            return SAMPLE

        data, items, url = update.fetch(downloader=dl)
        self.assertEqual(url, update.FALLBACK_URL)
        self.assertEqual(seen, [update.PRIMARY_URL, update.FALLBACK_URL])
        self.assertEqual(update.PRIMARY_URL,
                         "https://raw.githubusercontent.com/51bodila/all-uncensored-ai/main/data/models.json")
        self.assertEqual(update.FALLBACK_URL, "https://0xcodila.com/uncensored-ai/models.json")

    def test_bad_primary_then_bad_fallback(self):
        with self.assertRaises(update.UpdateError):
            update.fetch(downloader=lambda url: b"[]")

    def test_save(self):
        p = update.save(SAMPLE)
        self.assertEqual(p, state.HOME / "models.json")
        self.assertEqual(p.read_bytes(), SAMPLE)


class DiffTests(unittest.TestCase):
    def test_ref_parsing(self):
        self.assertEqual(update.repo_of_ref("hf.co/org/repo-GGUF:Q4_K_M"), "org/repo-GGUF")
        self.assertEqual(update.quant_of_ref("hf.co/org/repo-GGUF:Q4_K_M"), "Q4_K_M")
        self.assertIsNone(update.quant_of_ref("my-ai"))

    def test_installed_from_state(self):
        st = {"model": {"id": "old-8b"}, "my_ai": {"ref": "hf.co/test-org/old-8b-GGUF:Q4_K_M"}}
        self.assertEqual(update.installed_model(st, [OLD, NEW]), (OLD, "hf.co/test-org/old-8b-GGUF:Q4_K_M"))
        st = {"pulled": ["hf.co/Test-Org/Old-8B-GGUF:Q4_K_M"]}
        self.assertIs(update.installed_model(st, [OLD, NEW])[0], OLD)
        self.assertEqual(update.installed_model({}, [OLD]), (None, None))

    def test_offers_switch(self):
        r = update.diff(OLD, "hf.co/test-org/old-8b-GGUF:Q4_K_M", (NEW, "Q4_K_M", 7.5, 0.9), ranked((NEW, 0.9), (OLD, 0.4)))
        self.assertTrue(r["switch"])
        self.assertEqual(r["message"], "A stronger model for your computer came out: Old 8B -> New 12B. Switch?")
        self.assertEqual(r["best"]["ref"], "hf.co/test-org/new-12b-GGUF:Q4_K_M")

    def test_same_model_no_switch(self):
        r = update.diff(NEW, "hf.co/test-org/new-12b-GGUF:Q4_K_M", (NEW, "Q4_K_M", 7.5, 0.9), ranked((NEW, 0.9)))
        self.assertFalse(r["switch"])
        self.assertIn("already have the best", r["message"])

    def test_current_scores_higher_no_switch(self):
        r = update.diff(OLD, None, (NEW, "Q4_K_M", 7.5, None), ranked((NEW, 0.5), (OLD, 0.7)))
        self.assertFalse(r["switch"])

    def test_nothing_installed(self):
        r = update.diff(None, None, (NEW, "Q4_K_M", 7.5, 0.9), [])
        self.assertFalse(r["switch"])
        self.assertIn("uai install new-12b", r["message"])

    def test_current_removed_from_list(self):
        r = update.diff(None, "hf.co/gone/model:Q4_K_M", (NEW, "Q4_K_M", 7.5, 0.9), ranked((NEW, 0.9)))
        self.assertTrue(r["switch"])
        self.assertIn("hf.co/gone/model:Q4_K_M -> New 12B", r["message"])

    def test_nothing_fits(self):
        r = update.diff(OLD, None, (None, None, None, None), [])
        self.assertFalse(r["switch"])


class CmdTests(FeatureTest):
    def test_json_update_and_plan(self):
        state.save({"model": {"id": "old-8b"}, "my_ai": {"ref": "hf.co/test-org/old-8b-GGUF:Q4_K_M"}})
        items = update.validate(SAMPLE)
        pick = {"pick": {"model": items[0], "quant": "Q4_K_M", "size_gb": 7.5, "label": "fits", "composite": 0.9},
                "backups": [], "reasons": []}
        with mock.patch.object(update, "_download", return_value=SAMPLE), \
                mock.patch.object(fit, "pick", return_value=pick), \
                mock.patch.object(fit, "rank", return_value=[pick["pick"]]):
            code, data, _ = self.run_json(update.cmd, Args(json=True), {"budget_gb": 12}, [])
        self.assertEqual(code, 0)
        self.assertEqual(data["count"], 2)
        self.assertEqual(data["phone"], 1)
        self.assertTrue(data["switch"])
        self.assertEqual(data["switch_command"], "uai install new-12b --yes")
        self.assertTrue((state.HOME / "models.json").exists())

    def test_download_failure_keeps_old(self):
        (state.HOME / "models.json").write_bytes(b"old")
        with mock.patch.object(update, "_download", side_effect=urllib.error.URLError("offline")):
            code, data, _ = self.run_json(update.cmd, Args(json=True), {"budget_gb": 12}, [])
        self.assertEqual(code, 1)
        self.assertEqual((state.HOME / "models.json").read_bytes(), b"old")

    def test_interactive_switch_declined(self):
        state.save({"model": {"id": "old-8b", "ref": "hf.co/test-org/old-8b-GGUF:Q4_K_M"}})
        items = update.validate(SAMPLE)
        pick = {"pick": {"model": items[0], "quant": "Q4_K_M", "size_gb": 7.5, "label": "fits", "composite": 0.9}}
        with mock.patch.object(update, "_download", return_value=SAMPLE), \
                mock.patch.object(fit, "pick", return_value=pick), \
                mock.patch.object(fit, "rank", return_value=[pick["pick"]]), \
                mock.patch.object(update.ui, "ask_yes_no", return_value=False) as ask, \
                mock.patch.object(update, "switch") as sw:
            code, out, _ = self.run_cmd(update.cmd, Args(), {"budget_gb": 12}, [])
        self.assertEqual(code, 0)
        sw.assert_not_called()
        self.assertIn("A stronger model for your computer came out", ask.call_args[0][0])

    def test_switch_flow(self):
        hw = {"budget_gb": 12}
        with mock.patch.object(ollama, "ensure_installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "pull", return_value=True) as pull, \
                mock.patch.object(fit, "num_ctx_for", return_value=16384), \
                mock.patch.object(update.modelfile, "create_my_ai", return_value=True) as create, \
                mock.patch.object(ollama, "speed_test", return_value=12.5), \
                mock.patch.object(ollama, "has_local", return_value=False):
            ok = self.run_cmd(update.switch, (NEW, "Q4_K_M", 7.5, 0.9), hw, False, None)[0]
        self.assertTrue(ok)
        pull.assert_called_once_with("hf.co/test-org/new-12b-GGUF:Q4_K_M", 7.5, False)
        create.assert_called_once_with("hf.co/test-org/new-12b-GGUF:Q4_K_M", 16384)
        self.assertEqual(state.load()["model"]["id"], "new-12b")


if __name__ == "__main__":
    unittest.main()
