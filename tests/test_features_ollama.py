import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import FeatureTest, state

from uai import ollama


class FakeOllama(BaseHTTPRequestHandler):
    """A tiny local stand-in for the Ollama HTTP API."""
    calls = []

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n).decode()) if n else None

    def do_GET(self):
        FakeOllama.calls.append(("GET", self.path, None))
        if self.path == "/api/version":
            self._send(200, {"version": "0.40.21"})
        elif self.path == "/api/tags":
            self._send(200, {"models": [{"name": "my-ai:latest"}, {"name": "hf.co/Org/Repo-GGUF:Q4_K_M"}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = self._body()
        FakeOllama.calls.append(("POST", self.path, body))
        if self.path == "/api/generate":
            if body.get("model") == "missing":
                self._send(404, {"error": "model 'missing' not found"})
            else:
                self._send(200, {"response": "ok", "eval_count": 120, "eval_duration": 4000000000, "done": True})
        elif self.path == "/api/chat":
            self._send(200, {"message": {"role": "assistant", "content": "hi"}, "eval_count": 10,
                             "eval_duration": 1000000000})
        else:
            self._send(404, {"error": "not found"})

    def do_DELETE(self):
        FakeOllama.calls.append(("DELETE", self.path, self._body()))
        self._send(200, {})


class HostTests(FeatureTest):
    def test_default(self):
        self.assertEqual(ollama.base_url(), "http://127.0.0.1:11434")

    def test_forms(self):
        cases = {
            "0.0.0.0": "http://127.0.0.1:11434",
            "127.0.0.1:5000": "http://127.0.0.1:5000",
            ":11500": "http://127.0.0.1:11500",
            "localhost": "http://localhost:11434",
            "http://box.lan:8080": "http://box.lan:8080",
            "http://box.lan": "http://box.lan:80",
            "https://box.lan": "https://box.lan:443",
            "[::1]:11434": "http://[::1]:11434",
            "0.0.0.0:11434": "http://127.0.0.1:11434",
        }
        for raw, want in cases.items():
            with mock.patch.dict(os.environ, {"OLLAMA_HOST": raw}):
                self.assertEqual(ollama.base_url(), want, raw)


class VersionTests(FeatureTest):
    def test_parse(self):
        self.assertEqual(ollama.parse_version("ollama version is 0.15.2"), (0, 15, 2))
        self.assertEqual(ollama.parse_version("0.40.21"), (0, 40, 21))
        self.assertEqual(ollama.parse_version("0.15.0-rc1"), (0, 15, 0))
        self.assertEqual(ollama.parse_version("1.2"), (1, 2, 0))
        self.assertIsNone(ollama.parse_version("no version here"))
        self.assertIsNone(ollama.parse_version(None))

    def test_at_least(self):
        self.assertTrue(ollama.version_at_least("0.15.0"))
        self.assertTrue(ollama.version_at_least("0.40.21"))
        self.assertTrue(ollama.version_at_least("1.0.0"))
        self.assertFalse(ollama.version_at_least("0.14.9"))
        self.assertFalse(ollama.version_at_least("0.9.99"))
        self.assertFalse(ollama.version_at_least(None))

    def test_version_from_cli_when_server_down(self):
        out = mock.Mock(stdout="", stderr="Warning: could not connect to a running Ollama instance\n"
                                         "Warning: client version is 0.14.3\n")
        with mock.patch.object(ollama, "_request", side_effect=ollama.OllamaError("down")), \
                mock.patch.object(ollama, "exe", return_value="/usr/bin/ollama"), \
                mock.patch("subprocess.run", return_value=out) as run:
            self.assertEqual(ollama.version(), "0.14.3")
        self.assertEqual(run.call_args[0][0], ["/usr/bin/ollama", "--version"])


class HttpTests(FeatureTest):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeOllama)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        super().setUp()
        os.environ["OLLAMA_HOST"] = "127.0.0.1:%d" % self.server.server_address[1]
        FakeOllama.calls = []

    def test_server_up_and_version(self):
        self.assertTrue(ollama.server_up())
        self.assertEqual(ollama.version(), "0.40.21")

    def test_list_local(self):
        self.assertEqual(ollama.list_local(), ["my-ai:latest", "hf.co/Org/Repo-GGUF:Q4_K_M"])

    def test_speed_test(self):
        self.assertEqual(ollama.speed_test("my-ai"), 30.0)
        method, path, body = FakeOllama.calls[-1]
        self.assertEqual((method, path), ("POST", "/api/generate"))
        # think=False and a token cap: a reasoning model must not think for minutes on the speed test.
        self.assertEqual(body, {"model": "my-ai", "prompt": "Explain in 3 sentences how a car engine works",
                                "stream": False, "think": False, "options": {"num_predict": 256}})

    def test_generate_error_is_returned_not_raised(self):
        r = ollama.generate("missing", "hi")
        self.assertIn("not found", r["error"])

    def test_chat(self):
        r = ollama.chat("my-ai", [{"role": "user", "content": "hello"}])
        self.assertEqual(ollama.response_text(r), "hi")
        self.assertEqual(FakeOllama.calls[-1][2]["stream"], False)

    def test_remove_model_http_fallback(self):
        with mock.patch.object(ollama, "exe", return_value=None):
            self.assertTrue(ollama.remove_model("my-ai:latest"))
        self.assertEqual(FakeOllama.calls[-1], ("DELETE", "/api/delete", {"model": "my-ai:latest"}))

    def test_server_down(self):
        os.environ["OLLAMA_HOST"] = "127.0.0.1:9"
        self.assertFalse(ollama.server_up())
        self.assertIn("error", ollama.generate("x", "y", timeout=2))


class HelpersTests(FeatureTest):
    def test_tokens_per_second(self):
        self.assertEqual(ollama.tokens_per_second({"eval_count": 100, "eval_duration": 2e9}), 50.0)
        self.assertEqual(ollama.tokens_per_second({"eval_count": 0, "eval_duration": 0}), 0.0)
        self.assertEqual(ollama.tokens_per_second({}), 0.0)

    def test_same_model(self):
        self.assertTrue(ollama.same_model("my-ai", "my-ai:latest"))
        self.assertTrue(ollama.same_model("hf.co/org/Repo:Q4_K_M", "hf.co/Org/repo:Q4_K_M"))
        self.assertFalse(ollama.same_model("hf.co/org/repo:Q4_K_M", "hf.co/org/repo:Q3_K_M"))
        local = ["my-ai:latest", "llama3:8b"]
        self.assertEqual(ollama.local_name("my-ai", local), "my-ai:latest")
        self.assertIsNone(ollama.local_name("llama3", local))

    def test_local_refs_for_repo(self):
        local = ["hf.co/Org/Repo-GGUF:Q4_K_M", "hf.co/org/other:Q4_K_M", "my-ai:latest"]
        self.assertEqual(ollama.local_refs_for_repo("org/repo-gguf", local), ["hf.co/Org/Repo-GGUF:Q4_K_M"])


class PullTests(FeatureTest):
    def setUp(self):
        super().setUp()
        for name, value in (("exe", "/usr/bin/ollama"), ("start_server", True)):
            p = mock.patch.object(ollama, name, return_value=value)
            p.start()
            self.addCleanup(p.stop)

    def test_big_download_asks_even_with_yes(self):
        with mock.patch.object(ollama.ui, "ask_yes_no", return_value=False) as ask, \
                mock.patch("subprocess.call") as call:
            ok = self.run_cmd(ollama.pull, "hf.co/a/b:Q4_K_M", 25.0, True)[0]
        self.assertFalse(ok)
        call.assert_not_called()
        self.assertFalse(ask.call_args[1].get("assume_yes", False))

    def test_big_download_yes_answer(self):
        with mock.patch.object(ollama.ui, "ask_yes_no", return_value=True), \
                mock.patch("subprocess.call", return_value=0) as call:
            ok = self.run_cmd(ollama.pull, "hf.co/a/b:Q4_K_M", 25.0, True)[0]
        self.assertTrue(ok)
        self.assertEqual(call.call_args[0][0], ["/usr/bin/ollama", "pull", "hf.co/a/b:Q4_K_M"])

    def test_small_download_no_question_and_state(self):
        with mock.patch.object(ollama.ui, "ask_yes_no") as ask, \
                mock.patch("subprocess.call", return_value=0):
            ok = self.run_cmd(ollama.pull, "hf.co/a/b:Q4_K_M", 5.0, False)[0]
        self.assertTrue(ok)
        ask.assert_not_called()
        self.assertEqual(state.load()["pulled"], ["hf.co/a/b:Q4_K_M"])

    def test_unknown_size_asks(self):
        with mock.patch.object(ollama.ui, "ask_yes_no", return_value=False) as ask, \
                mock.patch("subprocess.call") as call:
            self.assertFalse(self.run_cmd(ollama.pull, "hf.co/a/b:Q4_K_M", None, True)[0])
        call.assert_not_called()
        self.assertIn("unknown", ask.call_args[0][0])

    def test_env_confirmation_for_agents(self):
        os.environ["UAI_ALLOW_LARGE_DOWNLOAD"] = "1"
        with mock.patch.object(ollama.ui, "ask_yes_no") as ask, \
                mock.patch("subprocess.call", return_value=0):
            self.assertTrue(self.run_cmd(ollama.pull, "hf.co/a/b:Q4_K_M", 40.0, False)[0])
        ask.assert_not_called()

    def test_failed_pull_not_recorded(self):
        with mock.patch("subprocess.call", return_value=1):
            self.assertFalse(self.run_cmd(ollama.pull, "hf.co/a/b:Q4_K_M", 5.0, True)[0])
        self.assertFalse(state.load().get("pulled"))


class InstallTests(FeatureTest):
    def plan(self, system, which):
        with mock.patch("platform.system", return_value=system), \
                mock.patch("shutil.which", side_effect=lambda n: which.get(n)):
            return ollama.install_plan()

    def test_plans(self):
        self.assertEqual(self.plan("Linux", {})[0], "script")
        m, _, argv = self.plan("Darwin", {"brew": "/opt/homebrew/bin/brew"})
        self.assertEqual(argv, ["brew", "install", "--cask", "ollama-app"])
        self.assertEqual(self.plan("Darwin", {})[0], "script")
        m, _, argv = self.plan("Windows", {"winget": "C:/winget.exe"})
        self.assertEqual(argv[:5], ["winget", "install", "--id", "Ollama.Ollama", "-e"])
        self.assertEqual(self.plan("Windows", {})[0], "setup")

    def test_already_installed(self):
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama.ui, "ask_yes_no") as ask:
            self.assertTrue(ollama.ensure_installed(False))
        ask.assert_not_called()

    def test_declined(self):
        with mock.patch.object(ollama, "installed", return_value=False), \
                mock.patch.object(ollama.ui, "ask_yes_no", return_value=False), \
                mock.patch("subprocess.call") as call:
            self.assertFalse(self.run_cmd(ollama.ensure_installed, False)[0])
        call.assert_not_called()
        self.assertFalse(state.load().get("ollama_installed_by_us"))

    def test_brew_install_records_state(self):
        seq = iter([False, True, True, True])
        with mock.patch.object(ollama, "installed", side_effect=lambda: next(seq)), \
                mock.patch.object(ollama, "install_plan", return_value=("brew", "Homebrew", ["brew", "install", "--cask", "ollama-app"])), \
                mock.patch.object(ollama.ui, "ask_yes_no", return_value=True), \
                mock.patch("subprocess.call", return_value=0) as call:
            self.assertTrue(self.run_cmd(ollama.ensure_installed, True)[0])
        self.assertEqual(call.call_args[0][0], ["brew", "install", "--cask", "ollama-app"])
        st = state.load()
        self.assertTrue(st["ollama_installed_by_us"])
        self.assertEqual(st["ollama_install_method"], "brew")

    def test_update_hint_mentions_official_way(self):
        with mock.patch("platform.system", return_value="Linux"):
            self.assertIn("https://ollama.com/install.sh", ollama.update_hint())


class StartServerTests(FeatureTest):
    def start(self, app_brings_server_up):
        up = {"now": False}

        def fake_call(argv):
            if app_brings_server_up:
                up["now"] = True
            return 0

        def fake_popen(argv, **kwargs):
            up["now"] = True
            return mock.Mock()

        with mock.patch("platform.system", return_value="Darwin"), \
                mock.patch("os.path.isdir", return_value=True), \
                mock.patch.object(ollama, "exe", return_value="/opt/homebrew/bin/ollama"), \
                mock.patch.object(ollama, "server_up", side_effect=lambda: up["now"]), \
                mock.patch.object(ollama, "APP_WAIT_S", 0.2), \
                mock.patch("subprocess.call", side_effect=fake_call) as call, \
                mock.patch("subprocess.Popen", side_effect=fake_popen) as popen:
            ok = ollama.start_server(wait_s=1)
        return ok, call, popen

    def test_mac_app_starts_the_server(self):
        ok, call, popen = self.start(app_brings_server_up=True)
        self.assertTrue(ok)
        self.assertEqual(call.call_args[0][0], ["open", "-a", "Ollama"])
        popen.assert_not_called()

    def test_mac_falls_back_to_ollama_serve(self):
        ok, call, popen = self.start(app_brings_server_up=False)
        self.assertTrue(ok)
        self.assertEqual(popen.call_args[0][0], ["/opt/homebrew/bin/ollama", "serve"])



class ThinkFlagTests(unittest.TestCase):
    def test_retry_without_think_when_model_rejects_it(self):
        calls = []

        def fake_request(path, body, timeout=0, method="POST"):
            calls.append(dict(body))
            if "think" in body:
                raise ollama.OllamaError('"my-ai" does not support thinking')
            return {"response": "ok"}

        with mock.patch.object(ollama, "_request", side_effect=fake_request):
            self.assertEqual(ollama.generate("my-ai", "hi", think=False), {"response": "ok"})
        self.assertEqual(len(calls), 2)
        self.assertNotIn("think", calls[1])

    def test_other_errors_are_returned(self):
        with mock.patch.object(ollama, "_request", side_effect=ollama.OllamaError("boom")):
            self.assertEqual(ollama.chat("my-ai", [], think=False), {"error": "boom"})


if __name__ == "__main__":
    unittest.main()
