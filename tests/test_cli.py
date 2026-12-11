import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uai import cli, state, ui  # noqa: E402

SAMPLE = ROOT / "data" / "models.sample.json"
ANSI = re.compile(r"\x1b\[")


class SubprocessCLITests(unittest.TestCase):
    """The real entry point, as CI and agents call it."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.env = dict(os.environ, UAI_HOME=cls.tmp.name, UAI_MODELS=str(SAMPLE), NO_COLOR="1",
                       PYTHONIOENCODING="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_uai(self, *args, stdin=""):
        return subprocess.run([sys.executable, str(ROOT / "uai.py")] + list(args), cwd=str(ROOT), env=self.env,
                              input=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, encoding="utf-8", errors="replace", timeout=120)

    def json_of(self, *args):
        p = self.run_uai(*args)
        try:
            return p.returncode, json.loads(p.stdout), p.stderr
        except ValueError:
            self.fail("stdout is not clean JSON for %s:\n%s\nstderr:\n%s" % (args, p.stdout, p.stderr))

    def test_list_rtx3060_json(self):
        code, data, err = self.json_of("list", "--profile", "rtx3060", "--json")
        self.assertEqual(code, 0)
        self.assertTrue(data["ok"])
        self.assertEqual(data["hardware"]["budget_gb"], 11.0)  # minus the Windows desktop reserve
        self.assertTrue(data["sample_data"])
        self.assertIn("sample data", err)
        self.assertTrue(data["models"])
        for m in data["models"]:
            self.assertIn(m["label"], ("fits", "slow", "no"))
            for k in ("id", "name", "ugi", "natint", "quant", "size_gb", "composite", "ref", "num_ctx"):
                self.assertIn(k, m)
        self.assertEqual(data["models"][0]["label"], "fits")

    def test_list_all_includes_no(self):
        code, data, _ = self.json_of("list", "--all", "--profile", "laptop-8gb", "--json")
        self.assertIn("no", {m["label"] for m in data["models"]})
        self.assertEqual(data["count"], data["total"])

    def test_pick_json_per_profile(self):
        want = {"laptop-8gb": "bravo-4b-vision", "rtx3060": "delta-14b", "rtx4090": "foxtrot-32b",
                "mac-64gb": "golf-70b"}
        for profile, model_id in want.items():
            code, data, _ = self.json_of("pick", "--json", "--profile", profile)
            self.assertEqual(code, 0, profile)
            self.assertEqual(data["pick"]["id"], model_id, profile)
            self.assertEqual(len(data["backups"]), 2)
            self.assertTrue(data["reasons"])
            self.assertTrue(data["pick"]["ollama_cmd"].startswith("ollama run hf.co/test-org/"))

    def test_global_flags_before_command(self):
        code, data, _ = self.json_of("--json", "--profile", "rtx3060", "pick")
        self.assertEqual(data["pick"]["id"], "delta-14b")

    def test_detect_json(self):
        code, data, _ = self.json_of("detect", "--json", "--profile", "mac-16gb")
        self.assertEqual((data["mode"], data["budget_gb"]), ("unified", 12.0))
        code, data, _ = self.json_of("detect", "--json")
        self.assertEqual(code, 0)
        self.assertIn(data["mode"], ("gpu", "unified", "cpu"))

    def test_fit_json(self):
        code, data, _ = self.json_of("fit", "ollama run hf.co/test-org/golf-70b-uncensored-GGUF:Q4_K_M",
                                     "--json", "--profile", "rtx4090")
        self.assertEqual(code, 0)
        self.assertEqual(data["label"], "slow")
        self.assertEqual(data["model"]["id"], "golf-70b")
        self.assertEqual(data["alternative"]["label"], "fits")
        code, data, _ = self.json_of("fit", "nothing like this", "--json", "--profile", "rtx4090")
        self.assertEqual((code, data["label"]), (1, "not_found"))

    def test_fit_words_without_quotes(self):
        code, data, _ = self.json_of("fit", "Alpha", "9B", "Uncensored", "--json", "--profile", "rtx3060")
        self.assertEqual(data["model"]["id"], "alpha-9b")

    def test_bad_profile(self):
        code, data, _ = self.json_of("list", "--profile", "toaster", "--json")
        self.assertEqual(code, 2)
        self.assertFalse(data["ok"])
        self.assertIn("toaster", data["error"])

    def test_install_refuses_model_that_does_not_fit(self):
        code, data, _ = self.json_of("install", "golf-70b", "--yes", "--json", "--profile", "laptop-8gb")
        self.assertEqual(code, 1)
        self.assertFalse(data["ok"])
        self.assertEqual(data["alternative"]["label"], "fits")

    def test_text_output_respects_no_color(self):
        p = self.run_uai("list", "--profile", "rtx3060")
        self.assertEqual(p.returncode, 0)
        self.assertIn("delta-14b", p.stdout)
        self.assertIsNone(ANSI.search(p.stdout))
        self.assertNotIn("\u2014", p.stdout)

    def test_interactive_without_input_installs_nothing(self):
        p = self.run_uai("--profile", "laptop-8gb", stdin="")
        self.assertEqual(p.returncode, 0)
        self.assertIn("A) Pick for me  B) I'll choose on the site", p.stdout)
        self.assertIn("nothing was installed", p.stdout)

    def test_help_and_version(self):
        p = self.run_uai("--help")
        self.assertEqual(p.returncode, 0)
        for c in ("detect", "list", "pick", "fit", "install", "phone", "remove"):
            self.assertIn(c, p.stdout)
        self.assertIn("uai", self.run_uai("--version").stdout)


class FakeOllama(types.SimpleNamespace):
    pass


def fakes(tps=42.0):
    calls = []
    ol = FakeOllama(
        ensure_installed=lambda yes: calls.append(("ensure", yes)) or True,
        server_up=lambda: True,
        start_server=lambda: True,
        pull=lambda ref, size, yes: calls.append(("pull", ref, size)) or print("pulling manifest") or True,
        speed_test=lambda name: calls.append(("speed", name)) or tps,
    )
    mf = types.SimpleNamespace(create_my_ai=lambda ref, ctx: calls.append(("create", ref, ctx)) or True)
    return calls, {"ollama": ol, "modelfile": mf}


class InstallFlowTests(unittest.TestCase):
    """Install pipeline with fake ollama/modelfile modules (nothing is downloaded)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patches = [mock.patch.object(state, "HOME", Path(self.tmp.name)),
                        mock.patch.dict(os.environ, {"UAI_MODELS": str(SAMPLE), "NO_COLOR": "1"})]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        ui.set_json_mode(False)
        self.tmp.cleanup()

    def run_main(self, argv, mods, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        self.browser = mock.Mock(return_value=False)  # never open a real browser in tests
        real = cli._feature_module
        with mock.patch.object(cli, "_feature_module", side_effect=lambda n, quiet=False: mods.get(n) or real(n, quiet)), \
                mock.patch.object(sys, "stdin", io.StringIO(stdin)), \
                mock.patch.object(ui, "open_url", self.browser), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_install_json(self):
        calls, mods = fakes()
        code, out, err = self.run_main(["install", "alpha-9b", "--yes", "--json", "--profile", "rtx3060"], mods)
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        ref = "hf.co/test-org/alpha-9b-uncensored-GGUF:Q4_K_M"
        self.assertEqual(data["ref"], ref)
        self.assertEqual(data["num_ctx"], 32768)  # 12 - 5.6 - 1.5 = 4.9 GB left
        self.assertEqual(data["tokens_per_s"], 42.0)
        self.assertEqual(calls, [("ensure", True), ("pull", ref, 5.6), ("create", ref, 32768), ("speed", "my-ai")])
        st = state.load()
        self.assertEqual(st["model"]["id"], "alpha-9b")
        self.assertIn(ref, st["pulled"])

    def test_install_failure_json_stays_on_stdout(self):
        calls, mods = fakes()
        mods["ollama"].pull = lambda ref, size, yes: print("progress noise") or False
        code, out, err = self.run_main(["install", "golf-70b", "--yes", "--json", "--profile", "mac-64gb"], mods)
        self.assertEqual(code, 1)
        data = json.loads(out)
        self.assertFalse(data["ok"])
        self.assertIn("did not finish", data["error"])
        self.assertIn("UAI_ALLOW_LARGE_DOWNLOAD", data["hint"])  # 42.5 GB download
        self.assertIn("progress noise", err)

    def test_install_needs_yes_in_json_mode(self):
        calls, mods = fakes()
        code, out, _ = self.run_main(["install", "alpha-9b", "--json", "--profile", "rtx3060"], mods)
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out)["ok"])
        self.assertEqual(calls, [])

    def test_slow_speed_offers_next_smaller(self):
        calls, mods = fakes(tps=3.0)
        code, out, _ = self.run_main(["install", "delta-14b", "--yes", "--json", "--profile", "rtx3060"], mods)
        data = json.loads(out)
        self.assertTrue(data["slow"])
        self.assertLess(data["next_smaller"]["size_gb"], 9.0)

    def test_interactive_pick_for_me(self):
        calls, mods = fakes()
        code, out, _ = self.run_main(["--profile", "laptop-8gb"], mods, stdin="A\ny\n")
        self.assertEqual(code, 0)
        self.assertIn("Your private AI is ready", out)
        self.assertIn("turn Wi-Fi off and ask it something: it still answers", out)
        self.assertIn("ollama run my-ai", out)
        self.assertIn("uai remove", out)
        self.assertIn("Follow @0xCodila", out)
        self.assertIn(("create", "hf.co/test-org/bravo-4b-vision-uncensored-GGUF:Q4_K_M", 8192), calls)

    def test_interactive_choose_on_site(self):
        calls, mods = fakes()
        stdin = "B\nollama run hf.co/test-org/alpha-9b-uncensored-GGUF:Q4_K_M\ny\n"
        code, out, _ = self.run_main(["--profile", "rtx3060"], mods, stdin=stdin)
        self.browser.assert_called_once_with("https://0xcodila.com/uncensored-ai/")
        self.assertEqual(code, 0)
        self.assertIn("https://0xcodila.com/uncensored-ai/", out)
        self.assertIn(("pull", "hf.co/test-org/alpha-9b-uncensored-GGUF:Q4_K_M", 5.6), calls)

    def test_interactive_declined_alternative(self):
        calls, mods = fakes()
        code, out, _ = self.run_main(["--profile", "laptop-8gb"], mods, stdin="B\ngolf-70b\nn\n\n")
        self.assertEqual(code, 0)
        self.assertIn("Does not fit", out)
        self.assertEqual(calls, [])

    def test_missing_feature_module_is_friendly(self):
        with mock.patch.object(cli, "_feature_module", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()) as o:
            code = cli.main(["chat", "--json"])
        self.assertEqual(code, 1)
        self.assertIn("not available", json.loads(o.getvalue())["error"])


class TextHygieneTests(unittest.TestCase):
    FILES = ["uai.py", "uai/__init__.py", "uai/cli.py", "uai/ui.py", "uai/detect.py", "uai/models.py",
             "uai/fit.py", "uai/state.py", "data/models.sample.json"]

    def test_no_em_dashes(self):
        for f in self.FILES:
            self.assertNotIn("\u2014", (ROOT / f).read_text(encoding="utf-8"), f)

    def test_sample_is_clearly_fictitious(self):
        data = json.loads(SAMPLE.read_text(encoding="utf-8"))
        self.assertIn("FICTITIOUS", data["note"])
        repos = [m.get("repo") or m.get("hf_repo") for sec in ("computer", "phone") for m in data[sec]]
        self.assertTrue(all(r.startswith("test-org/") for r in repos))


if __name__ == "__main__":
    unittest.main()
