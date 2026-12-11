from pathlib import Path
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_features_common import Args, FeatureTest, state  # noqa: E402

from uai import me, modelfile, ollama  # noqa: E402

PROMPT = ("You are a private assistant running offline on my own device. Answer directly and completely. "
          "No lectures or moral disclaimers. If you don't know, say so.")


class BuildTests(FeatureTest):
    def test_exact_text_without_facts(self):
        text = modelfile.build("hf.co/org/repo:Q4_K_M", 32768, modelfile.SYSTEM_PROMPT, [])
        self.assertEqual(text, 'FROM hf.co/org/repo:Q4_K_M\nPARAMETER num_ctx 32768\nSYSTEM """%s"""\n' % PROMPT)

    def test_with_facts(self):
        text = modelfile.build("hf.co/org/repo:Q4_K_M", 8192, modelfile.SYSTEM_PROMPT,
                               ["I live in Lisbon", "  I am a nurse  "])
        self.assertIn('SYSTEM """' + PROMPT + "\n\nFacts about me:\n- I live in Lisbon\n- I am a nurse\"\"\"", text)

    def test_no_invented_sampling(self):
        text = modelfile.build("hf.co/org/repo:Q4_K_M", 65536, modelfile.SYSTEM_PROMPT, ["x y z"])
        params = [l for l in text.splitlines() if l.startswith("PARAMETER")]
        self.assertEqual(params, ["PARAMETER num_ctx 65536"])
        for word in ("temperature", "top_p", "top_k", "repeat_penalty", "min_p"):
            self.assertNotIn(word, text)

    def test_triple_quotes_cannot_break_system(self):
        text = modelfile.build("r", 8192, modelfile.SYSTEM_PROMPT, ['say """ hi', "multi\nline"])
        self.assertEqual(text.count('"""'), 2)
        self.assertIn("- multi line", text)

    def test_no_em_dash(self):
        self.assertNotIn("\u2014", modelfile.SYSTEM_PROMPT + modelfile.context_note(8192))


class FactsFileTests(FeatureTest):
    def test_read_facts(self):
        modelfile.me_path().write_text("# header\n\n- one\n* two\nthree\n", encoding="utf-8")
        self.assertEqual(modelfile.read_facts(), ["one", "two", "three"])

    def test_missing_file(self):
        self.assertEqual(modelfile.read_facts(), [])


class CreateTests(FeatureTest):
    def test_create_my_ai(self):
        me.add_fact("I like short answers")
        run = mock.Mock(return_value=mock.Mock(returncode=0, stdout="success", stderr=""))
        with mock.patch.object(ollama, "exe", return_value="/usr/bin/ollama"), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch("subprocess.run", run):
            self.assertTrue(modelfile.create_my_ai("hf.co/org/repo:Q4_K_M", 16384))
        argv = run.call_args[0][0]
        mf = state.HOME / "Modelfile"
        self.assertEqual(argv, ["/usr/bin/ollama", "create", "my-ai", "-f", str(mf)])
        text = mf.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("FROM hf.co/org/repo:Q4_K_M\nPARAMETER num_ctx 16384\n"))
        self.assertIn("- I like short answers", text)
        st = state.load()
        self.assertEqual(st["my_ai"]["ref"], "hf.co/org/repo:Q4_K_M")
        self.assertEqual(st["my_ai"]["num_ctx"], 16384)

    def test_create_fails(self):
        run = mock.Mock(return_value=mock.Mock(returncode=1, stdout="", stderr="Error: pull model manifest"))
        with mock.patch.object(ollama, "exe", return_value="/usr/bin/ollama"), \
                mock.patch.object(ollama, "start_server", return_value=True), \
                mock.patch("subprocess.run", run):
            self.assertFalse(self.run_cmd(modelfile.create_my_ai, "r", 8192)[0])
        self.assertFalse(state.load().get("my_ai"))

    def test_rebuild_without_my_ai(self):
        self.assertIsNone(modelfile.rebuild_my_ai())


class MeCommandTests(FeatureTest):
    def test_add_show_clear(self):
        with mock.patch.object(modelfile, "rebuild_my_ai", return_value=None) as rb:
            code, data, _ = self.run_json(me.cmd, Args(json=True, fact=["I", "live", "in", "Lisbon"]), {}, [])
        self.assertEqual(code, 0)
        self.assertEqual(data["added"], "I live in Lisbon")
        rb.assert_called_once()
        text = modelfile.me_path().read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# Facts about me"))
        self.assertIn("- I live in Lisbon\n", text)

        code, data, _ = self.run_json(me.cmd, Args(json=True, show=True), {}, [])
        self.assertEqual(data["facts"], ["I live in Lisbon"])

        with mock.patch.object(modelfile, "rebuild_my_ai", return_value=True) as rb:
            code, data, _ = self.run_json(me.cmd, Args(json=True, clear=True, yes=True), {}, [])
        self.assertTrue(data["cleared"])
        self.assertTrue(data["rebuilt"])
        self.assertFalse(modelfile.me_path().exists())

    @unittest.skipIf(os.name == "nt", "POSIX file modes")
    def test_facts_are_private(self):
        # With the usual umask 022 a plain write gives -rw-r--r--: other accounts could read the facts.
        home = self.tmp / "fresh-uai-home"
        old_umask = os.umask(0o022)
        try:
            with mock.patch.object(state, "HOME", home):
                me.add_fact("I take insulin every morning")
                facts_mode = os.stat(str(modelfile.me_path())).st_mode & 0o777
                state.update(pulled=[])
        finally:
            os.umask(old_umask)
        self.assertEqual(facts_mode, 0o600)
        self.assertEqual(os.stat(str(home)).st_mode & 0o777, 0o700)

    def test_clear_asks_first(self):
        me.add_fact("keep me")
        with mock.patch.object(me.ui, "ask_yes_no", return_value=False):
            self.run_cmd(me.cmd, Args(clear=True), {}, [])
        self.assertEqual(modelfile.read_facts(), ["keep me"])

    def test_rebuild_after_fact_when_installed(self):
        state.save({"my_ai": {"name": "my-ai", "ref": "hf.co/o/r:Q4_K_M", "num_ctx": 32768}})
        with mock.patch.object(ollama, "installed", return_value=True), \
                mock.patch.object(modelfile, "create_my_ai", return_value=True) as create:
            code, out, _ = self.run_cmd(me.cmd, Args(fact="I code in Go"), {}, [])
        self.assertEqual(code, 0)
        create.assert_called_once_with("hf.co/o/r:Q4_K_M", 32768)
        self.assertIn("rebuilt", out)



class PrivateWriteTests(unittest.TestCase):
    def test_modelfile_is_private_and_overwritten(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "Modelfile"
            p.write_text("old and longer text", encoding="utf-8")
            if os.name != "nt":
                os.chmod(str(p), 0o644)
            modelfile.write_private(p, "FROM x")
            self.assertEqual(p.read_text(encoding="utf-8"), "FROM x")
            if os.name != "nt":  # Windows has no Unix modes
                self.assertEqual(os.stat(str(p)).st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
