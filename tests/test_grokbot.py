import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from uai import grokbot, ollama, state


def _post(port, payload, key=None, path="/ask"):
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path),
                                 data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8") or "{}")


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.inbox = Path(self.tmp.name) / "inbox"
        self.inbox.mkdir()
        self.home = mock.patch.object(state, "HOME", Path(self.tmp.name) / "home")
        self.home.start()
        self.seen = []

        def asker(model, messages):
            self.seen.append(messages)
            return "OK", {"eval_count": 2, "eval_duration": 1e8, "prompt_eval_count": 9}, False

        self.key = "k" * 43
        self.srv = grokbot.Bridge(("127.0.0.1", 0), self.key, inbox=self.inbox, asker=asker)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.home.stop()
        self.tmp.cleanup()

    def test_answer_with_key(self):
        code, body = _post(self.port, {"text": "Say OK", "stats": True}, self.key)
        self.assertEqual(code, 200)
        self.assertEqual(body["answer"], "OK")
        self.assertIn("2 tokens, 20.0 tok/s", body["stats"])
        self.assertEqual(self.seen[0][0]["content"], grokbot.SYSTEM)

    def test_no_or_wrong_key_is_401(self):
        self.assertEqual(_post(self.port, {"text": "hi"})[0], 401)
        self.assertEqual(_post(self.port, {"text": "hi"}, "wrong")[0], 401)
        self.assertEqual(self.seen, [])

    def test_other_paths_are_404(self):
        self.assertEqual(_post(self.port, {"text": "hi"}, self.key, path="/")[0], 404)
        self.assertEqual(_post(self.port, {"text": "hi"}, self.key, path="/api/chat")[0], 404)

    def test_inbox_file_goes_before_the_task(self):
        (self.inbox / "notes.md").write_text("secret plan", encoding="utf-8")
        code, _ = _post(self.port, {"text": "Summarize", "inbox": True, "name": "notes.md"}, self.key)
        self.assertEqual(code, 200)
        user = self.seen[0][1]["content"]
        self.assertLess(user.index("secret plan"), user.index("Task: Summarize"))

    def test_inbox_refuses_paths_and_types(self):
        (Path(self.tmp.name) / "home").mkdir(parents=True, exist_ok=True)
        for name in ("../key.txt", "a/b.txt", "..\\x.txt", "/etc/passwd", "run.exe", ".hidden.txt", ""):
            code, body = _post(self.port, {"text": "x", "inbox": True, "name": name}, self.key)
            self.assertEqual(code, 400, name)
        self.assertEqual(self.seen, [])

    def test_long_file_is_cut_and_says_so(self):
        (self.inbox / "big.txt").write_text("a" * (grokbot.MAX_FILE_CHARS + 500), encoding="utf-8")
        code, _ = _post(self.port, {"text": "x", "inbox": True, "name": "big.txt"}, self.key)
        self.assertEqual(code, 200)
        self.assertIn("cut to the first", self.seen[0][1]["content"])

    def test_busy_answers_busy(self):
        self.srv.busy.acquire()
        try:
            with mock.patch.object(grokbot, "BUSY_WAIT_S", 0.2):
                code, body = _post(self.port, {"text": "x"}, self.key)
        finally:
            self.srv.busy.release()
        self.assertEqual(code, 503)
        self.assertEqual(body["answer"], "busy, retry")

    def test_usage_log_has_no_text(self):
        _post(self.port, {"text": "very private question"}, self.key)
        log = (Path(self.tmp.name) / "home" / "grokbot" / "savings.log")
        if log.exists():
            self.assertNotIn("private", log.read_text(encoding="utf-8"))


class FakeOllama(BaseHTTPRequestHandler):
    reject_think = False

    def log_message(self, *a):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if "think" in data and FakeOllama.reject_think:
            body = json.dumps({"error": "model does not support thinking"}).encode()
            self.send_response(400)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.server.last = data
        self.send_response(200)
        self.end_headers()
        try:
            for word in ("Hello", " there"):
                self.wfile.write((json.dumps({"message": {"content": word}, "done": False}) + "\n").encode())
                self.wfile.flush()
                time.sleep(0.3)
            self.wfile.write((json.dumps({"done": True, "eval_count": 2, "eval_duration": 5e8}) + "\n").encode())
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client stopped reading at its time limit


class AskModelTests(unittest.TestCase):
    def setUp(self):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.env = mock.patch.dict(os.environ, {"OLLAMA_HOST": "127.0.0.1:%d" % self.srv.server_address[1]})
        self.env.start()

    def tearDown(self):
        FakeOllama.reject_think = False
        self.env.stop()
        self.srv.shutdown()
        self.srv.server_close()

    def test_streams_and_sets_options(self):
        text, final, cut = grokbot.ask_model("my-ai", grokbot.build_messages("hi"))
        self.assertEqual(text, "Hello there")
        self.assertFalse(cut)
        self.assertEqual(final["eval_count"], 2)
        sent = self.srv.last
        self.assertIs(sent["think"], False)
        self.assertEqual(sent["keep_alive"], -1)
        self.assertEqual(sent["options"]["num_predict"], grokbot.NUM_PREDICT)
        self.assertTrue(sent["stream"])

    def test_drops_think_when_model_rejects_it(self):
        FakeOllama.reject_think = True
        text, _, _ = grokbot.ask_model("my-ai", grokbot.build_messages("hi"))
        self.assertEqual(text, "Hello there")
        self.assertNotIn("think", self.srv.last)

    def test_stops_at_the_time_limit(self):
        text, _, cut = grokbot.ask_model("my-ai", grokbot.build_messages("hi"), limit_s=0.15)
        self.assertTrue(cut)
        self.assertTrue(text.startswith("Hello"))


class HelperTests(unittest.TestCase):
    def test_key_is_private_and_stable(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(state, "HOME", Path(d)):
            k1 = grokbot.ensure_key()
            k2 = grokbot.ensure_key()
            self.assertEqual(k1, k2)
            self.assertGreaterEqual(len(k1), 43)
            if os.name != "nt":
                self.assertEqual(os.stat(str(grokbot.key_path())).st_mode & 0o777, 0o600)

    def test_url_is_found_in_the_tunnel_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "tunnel.log"
            log.write_text("INF |  https://quiet-fox-12-ab.trycloudflare.com  |\n", encoding="utf-8")
            self.assertEqual(grokbot.wait_for_url(log, seconds=1), "https://quiet-fox-12-ab.trycloudflare.com")

    def test_skill_has_the_address_but_never_a_key(self):
        text = grokbot.skill_text("https://a-b.trycloudflare.com")
        self.assertIn("POST https://a-b.trycloudflare.com/ask", text)
        self.assertIn("$LOCAL_AI_TOKEN", text)

    def test_release_asset_names(self):
        with mock.patch("platform.system", return_value="Windows"), mock.patch("platform.machine", return_value="AMD64"):
            self.assertEqual(grokbot.cloudflared_asset(), "cloudflared-windows-amd64.exe")
        with mock.patch("platform.system", return_value="Darwin"), mock.patch("platform.machine", return_value="arm64"):
            self.assertEqual(grokbot.cloudflared_asset(), "cloudflared-darwin-arm64.tgz")
        with mock.patch("platform.system", return_value="Linux"), mock.patch("platform.machine", return_value="x86_64"):
            self.assertEqual(grokbot.cloudflared_asset(), "cloudflared-linux-amd64")

    def test_free_port_skips_a_busy_one(self):
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        busy = s.getsockname()[1]
        try:
            self.assertNotEqual(grokbot.free_port(busy, tries=5), busy)
        finally:
            s.close()



class SpawnTests(unittest.TestCase):
    """Windows: start through WMI so an agent's shell cannot take the bridge down with it."""

    def test_wmi_command_line_and_pid(self):
        from unittest import mock
        seen = {}

        def fake_run(cmd, **kw):
            seen["env"] = kw.get("env") or {}
            return mock.Mock(returncode=0, stdout="4242\n", stderr="")

        with mock.patch.object(grokbot.subprocess, "run", side_effect=fake_run):
            pid = grokbot._spawn_wmi(["C:/py.exe", "uai.py", "grokbot", "serve"], Path("C:/x/bridge.log"))
        self.assertEqual(pid, 4242)
        cmd = seen["env"]["UAI_SPAWN_CMD"]
        self.assertTrue(cmd.startswith('cmd.exe /d /c "'))
        self.assertIn('grokbot serve >> "C:', cmd)
        self.assertIn("2>&1", cmd)

    def test_wmi_failure_returns_none(self):
        from unittest import mock
        with mock.patch.object(grokbot.subprocess, "run",
                               return_value=mock.Mock(returncode=1, stdout="", stderr="denied")):
            self.assertIsNone(grokbot._spawn_wmi(["a"], Path("log")))


if __name__ == "__main__":
    unittest.main()
