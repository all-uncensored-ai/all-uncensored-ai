import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import Args, FeatureTest, make_model, spec_num_ctx, state  # noqa: E402

from uai import code, fit, ollama, remove  # noqa: E402

M = make_model("alpha-9b", name="Alpha 9B", hf_repo="test-org/alpha-9b-GGUF", quants={"Q4_K_M": 5.5})


class CodeTests(FeatureTest):
    def patches(self, version="0.40.21", local=("my-ai:latest",), caps=("completion", "tools")):
        ps = [mock.patch.object(ollama, "installed", return_value=True),
              mock.patch.object(ollama, "exe", return_value="/usr/bin/ollama"),
              mock.patch.object(ollama, "version", return_value=version),
              mock.patch.object(ollama, "start_server", return_value=True),
              mock.patch.object(ollama, "list_local", return_value=list(local)),
              mock.patch.object(ollama, "show", return_value={"capabilities": list(caps)}),
              mock.patch.object(fit, "num_ctx_for", side_effect=spec_num_ctx),
              mock.patch("shutil.which", return_value="/usr/bin/x")]
        for p in ps:
            p.start()
            self.addCleanup(p.stop)

    def test_launch_argv(self):
        self.assertEqual(code.launch_argv("ollama", "claude", "my-ai"),
                         ["ollama", "launch", "claude", "--model", "my-ai"])

    def test_old_ollama(self):
        self.patches(version="0.14.2")
        with mock.patch("subprocess.call") as call:
            c, data, _ = self.run_json(code.cmd, Args(json=True, tool="claude"), {"budget_gb": 24}, [M])
        self.assertEqual(c, 1)
        self.assertIn("0.15", data["error"])
        self.assertIn("0.14.2", data["error"])
        self.assertTrue(data["update_hint"])
        call.assert_not_called()

    def test_json_command_and_context_warning(self):
        self.patches()
        state.save({"my_ai": {"ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 16384},
                    "model": {"id": "alpha-9b", "size_gb": 5.5}})
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="opencode"), {"budget_gb": 9.0}, [M])
        self.assertEqual(c, 0)
        self.assertEqual(data["command"], ["ollama", "launch", "opencode", "--model", "my-ai:latest"])
        self.assertFalse(data["context"]["holds_64k"])
        self.assertTrue(any("64K" in w for w in data["warnings"]))

    def test_enough_memory_no_warning(self):
        self.patches()
        state.save({"my_ai": {"ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 65536},
                    "model": {"id": "alpha-9b", "size_gb": 5.5}})
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="codex"), {"budget_gb": 24}, [M])
        self.assertTrue(data["context"]["holds_64k"])
        self.assertFalse(any("64K" in w for w in data["warnings"]))

    def test_no_tools_warning(self):
        self.patches(caps=("completion",))
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="claude"), {"budget_gb": 24}, [M])
        self.assertTrue(any("tool calling" in w for w in data["warnings"]))

    def test_launches(self):
        self.patches()
        state.save({"my_ai": {"ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 65536}})
        with mock.patch("subprocess.call", return_value=0) as call:
            c, out, _ = self.run_cmd(code.cmd, Args(tool="claude"), {"budget_gb": 24}, [M])
        self.assertEqual(c, 0)
        self.assertEqual(call.call_args[0][0], ["/usr/bin/ollama", "launch", "claude", "--model", "my-ai:latest"])
        self.assertIn("64K", out)

    def test_missing_my_ai(self):
        self.patches(local=())
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="claude"), {"budget_gb": 24}, [M])
        self.assertEqual(c, 1)

    def test_bad_tool(self):
        c, data, _ = self.run_json(code.cmd, Args(json=True, tool="vim"), {}, [])
        self.assertEqual(c, 2)


class RemoveTests(FeatureTest):
    LOCAL = ["my-ai:latest", "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "llama3:8b", "their-own:latest"]

    def setUp(self):
        super().setUp()
        mf = state.HOME / "Modelfile"
        mf.write_text("FROM x\n")
        state.save({"my_ai": {"name": "my-ai", "ref": "hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "num_ctx": 8192,
                              "modelfile": str(mf)},
                    "pulled": ["hf.co/test-org/alpha-9b-GGUF:Q4_K_M", "hf.co/gone/already-removed:Q4_K_M"],
                    "ollama_installed_by_us": False})

    def test_plan_only_ours(self):
        items = remove.plan(state.load(), self.LOCAL)
        names = [i["name"] for i in items]
        self.assertIn("my-ai:latest", names)
        self.assertIn("hf.co/test-org/alpha-9b-GGUF:Q4_K_M", names)
        self.assertNotIn("llama3:8b", names)
        self.assertNotIn("their-own:latest", names)
        self.assertFalse(any("already-removed" in n for n in names))
        self.assertEqual(items[0]["name"], "my-ai:latest")

    def test_plan_outside_home_file_is_never_listed(self):
        st = state.load()
        st["my_ai"]["modelfile"] = os.path.abspath(__file__)
        self.assertFalse(any(i["kind"] == "file" for i in remove.plan(st, self.LOCAL)))

    def test_cmd_asks_each_and_removes_only_ours(self):
        answers = iter([True, False, True])
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=self.LOCAL), \
                mock.patch.object(remove.ui, "ask_yes_no", side_effect=lambda *a, **k: next(answers)) as ask, \
                mock.patch.object(ollama, "remove_model", return_value=True) as rm:
            c, out, _ = self.run_cmd(remove.cmd, Args(), {}, [])
        self.assertEqual(c, 0)
        self.assertEqual(ask.call_count, 3)
        rm.assert_called_once_with("my-ai:latest")
        st = state.load()
        self.assertFalse(st.get("my_ai"))
        self.assertIn("hf.co/test-org/alpha-9b-GGUF:Q4_K_M", st["pulled"])
        self.assertFalse((state.HOME / "Modelfile").exists())

    def test_json_without_yes_is_dry_run(self):
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=self.LOCAL), \
                mock.patch.object(ollama, "remove_model") as rm:
            c, data, _ = self.run_json(remove.cmd, Args(json=True), {}, [])
        self.assertTrue(data["dry_run"])
        self.assertEqual(len(data["would_remove"]), 3)
        rm.assert_not_called()

    def test_ollama_uninstall_always_asks(self):
        st = state.load()
        st.update({"ollama_installed_by_us": True, "ollama_install_method": "brew", "my_ai": None, "pulled": []})
        state.save(st)
        (state.HOME / "Modelfile").unlink()
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch.object(ollama, "list_local", return_value=["llama3:8b"]), \
                mock.patch.object(remove.ui, "ask_yes_no", return_value=False) as ask, \
                mock.patch("subprocess.call") as call:
            c, out, err = self.run_cmd(remove.cmd, Args(yes=True), {}, [])
        self.assertFalse(ask.call_args[1]["assume_yes"])
        self.assertFalse(ask.call_args[1]["default"])
        call.assert_not_called()
        self.assertIn("did not install", err + out)

    def test_nothing(self):
        state.save({})
        with mock.patch.object(ollama, "installed", return_value=False):
            c, data, _ = self.run_json(remove.cmd, Args(json=True), {}, [])
        self.assertEqual(data["removed"], [])


if __name__ == "__main__":
    unittest.main()
