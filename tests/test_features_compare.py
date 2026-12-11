import os
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import Args, FeatureTest, make_model  # noqa: E402

from uai import chat, compare, ollama  # noqa: E402

A = make_model("alpha-9b", name="Alpha 9B", hf_repo="test-org/alpha-9b-uncensored-GGUF",
               quants={"Q4_K_M": 5.5, "Q3_K_M": 4.4}, ugi=40, natint=30)
B = make_model("beta-4b", name="Beta 4B", hf_repo="test-org/beta-4b-GGUF", quants={"Q4_K_M": 2.5})


class RenderTests(unittest.TestCase):
    def test_side_by_side_fits_width(self):
        lines = compare.render("left", "word " * 80, "right", "other " * 50, 100)
        self.assertTrue(all(len(l) <= 100 for l in lines))
        self.assertTrue(all(" | " in l or l.endswith(" |") for l in lines[2:]))
        self.assertTrue(lines[0].startswith("left"))
        self.assertIn("right", lines[0])

    def test_narrow_is_stacked(self):
        lines = compare.render("left", "aaa bbb", "right", "ccc ddd", 50)
        self.assertNotIn(" | ", "\n".join(lines))
        self.assertEqual(lines[0], "left")
        self.assertIn("right", lines)
        self.assertTrue(all(len(l) <= 50 for l in lines))

    def test_keeps_paragraphs(self):
        lines = compare.render("a", "one\n\ntwo", "b", "x", 120)
        left = [l.split("|")[0].strip() for l in lines]
        self.assertEqual(left[2:5], ["one", "", "two"])


class ResolveTests(unittest.TestCase):
    def test_installed_name(self):
        self.assertEqual(compare.resolve("llama3:8b", [A], ["llama3:8b"]), ("llama3:8b", None))
        self.assertEqual(compare.resolve("my-ai", [A], ["my-ai:latest"]), ("my-ai:latest", None))

    def test_list_id_to_local_ref(self):
        local = ["hf.co/test-org/alpha-9b-uncensored-GGUF:Q3_K_M", "hf.co/test-org/alpha-9b-uncensored-GGUF:Q4_K_M"]
        name, m = compare.resolve("alpha-9b", [A, B], local)
        self.assertEqual(name, "hf.co/test-org/alpha-9b-uncensored-GGUF:Q4_K_M")
        self.assertIs(m, A)

    def test_pasted_command(self):
        local = ["hf.co/test-org/beta-4b-GGUF:Q4_K_M"]
        self.assertEqual(compare.resolve("ollama run hf.co/test-org/beta-4b-GGUF:Q4_K_M", [A, B], local)[0], local[0])

    def test_not_downloaded(self):
        self.assertEqual(compare.resolve("beta-4b", [A, B], []), (None, B))
        self.assertEqual(compare.resolve("nothing-like-this", [A, B], []), (None, None))


class ConcurrencyTests(FeatureTest):
    def test_both_answer_at_once(self):
        def slow_chat(model, messages, timeout=900, **kw):
            time.sleep(0.4)
            return {"message": {"content": "answer from " + model}, "eval_count": 20, "eval_duration": 1e9}

        with mock.patch.object(ollama, "chat", side_effect=slow_chat):
            t0 = time.time()
            ra, rb = compare.ask_both("m1", "m2", "q?")
            elapsed = time.time() - t0
        self.assertLess(elapsed, 0.75)
        self.assertEqual(ra["answer"], "answer from m1")
        self.assertEqual(rb["answer"], "answer from m2")
        self.assertEqual(ra["tokens_per_s"], 20.0)

    def test_cmd_json(self):
        def fake_chat(model, messages, timeout=900, **kw):
            return {"message": {"content": model + " says hi"}, "eval_count": 30, "eval_duration": 2e9}

        local = ["my-ai:latest", "hf.co/test-org/beta-4b-GGUF:Q4_K_M"]
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=local), \
                mock.patch.object(ollama, "chat", side_effect=fake_chat):
            code, data, _ = self.run_json(compare.cmd, Args(json=True, a="my-ai", b="beta-4b",
                                                            question=["Why", "is", "the", "sky", "blue?"]),
                                          {"budget_gb": 8}, [A, B])
        self.assertEqual(code, 0)
        self.assertEqual(data["question"], "Why is the sky blue?")
        self.assertEqual(data["a"]["answer"], "my-ai:latest says hi")
        self.assertEqual(data["b"]["model"], "hf.co/test-org/beta-4b-GGUF:Q4_K_M")
        self.assertEqual(data["b"]["tokens_per_s"], 15.0)

    def test_cmd_positional_list_and_missing_model(self):
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=["my-ai:latest"]):
            code, data, _ = self.run_json(compare.cmd, Args(json=True, args=["my-ai", "alpha-9b", "hello", "there"]),
                                          {"budget_gb": 8}, [A, B])
        self.assertEqual(code, 1)
        self.assertIn("uai install alpha-9b", data["error"])

    def test_cmd_usage(self):
        code, data, _ = self.run_json(compare.cmd, Args(json=True, a="x"), {}, [])
        self.assertEqual(code, 2)


class ChatTests(FeatureTest):
    def test_json_gives_command(self):
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=["my-ai:latest"]):
            code, data, _ = self.run_json(chat.cmd, Args(json=True), {}, [])
        self.assertEqual(code, 0)
        self.assertEqual(data["command"], ["ollama", "run", "my-ai:latest"])

    def test_runs_ollama_run(self):
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "exe", return_value="/usr/bin/ollama"), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=["my-ai:latest"]), \
                mock.patch("subprocess.call", return_value=0) as call:
            code, _, _ = self.run_cmd(chat.cmd, Args(), {}, [])
        self.assertEqual(code, 0)
        self.assertEqual(call.call_args[0][0], ["/usr/bin/ollama", "run", "my-ai:latest"])

    def test_no_my_ai(self):
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=[]), \
                mock.patch("subprocess.call") as call:
            code, _, err = self.run_cmd(chat.cmd, Args(), {}, [])
        self.assertEqual(code, 1)
        call.assert_not_called()


@unittest.skipIf(os.name == "nt", "SIGINT to the process group is a macOS/Linux behavior")
class CtrlCTests(unittest.TestCase):
    """Ctrl+C in `ollama run` stops the current answer; it must not end `uai chat` on macOS/Linux."""

    def test_ctrl_c_reaches_child_and_does_not_kill_it(self):
        import signal
        from uai import ui
        # The child plays the terminal: it sends SIGINT to its parent (as Ctrl+C does to the whole
        # foreground group), then reports whether its own SIGINT is still live (not SIG_IGN).
        child = ("import os, signal, time; os.kill(os.getppid(), signal.SIGINT); time.sleep(0.3); "
                 "raise SystemExit(7 if signal.getsignal(signal.SIGINT) is signal.SIG_IGN else 3)")
        before = signal.getsignal(signal.SIGINT)
        code = ui.run_interactive([sys.executable, "-c", child])
        self.assertEqual(code, 3)  # the child finished on its own and could still get Ctrl+C
        self.assertIs(signal.getsignal(signal.SIGINT), before)


if __name__ == "__main__":
    unittest.main()
