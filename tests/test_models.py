import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uai import models, state  # noqa: E402
from uai.models import Model, normalize  # noqa: E402

SAMPLE = ROOT / "data" / "models.sample.json"


def by_id(ms):
    return {m.id: m for m in ms}


class NormalizeShapeTests(unittest.TestCase):
    ITEM = {"name": "Alpha 9B", "repo": "test-org/alpha-9b-GGUF", "ugi": 30, "natint": 20,
            "qs": {"Q4_K_M": 5.6, "Q3_K_M": 4.6}}

    def test_plain_list(self):
        ms = normalize([self.ITEM])
        self.assertEqual(len(ms), 1)
        m = ms[0]
        self.assertEqual(m.hf_repo, "test-org/alpha-9b-GGUF")
        self.assertEqual(m.quants, {"Q4_K_M": 5.6, "Q3_K_M": 4.6})
        self.assertEqual(m.id, "alpha-9b")
        self.assertEqual(m.params_b, 9.0)
        self.assertEqual(m.device, "computer")

    def test_models_wrapper_and_json_string(self):
        ms = normalize(json.dumps({"updated": "x", "models": [self.ITEM]}))
        self.assertEqual(len(ms), 1)
        self.assertEqual(normalize(json.dumps([self.ITEM]).encode())[0].name, "Alpha 9B")

    def test_computer_phone_sections(self):
        raw = {"computer": [self.ITEM], "phone": [dict(self.ITEM, name="Pocket 1B", repo="test-org/pocket-1b")]}
        ms = normalize(raw)
        self.assertEqual({m.device for m in ms}, {"computer", "phone"})

    def test_nested_sections(self):
        raw = {"data": {"mobile": [self.ITEM], "desktop": [dict(self.ITEM, name="Big", repo="o/big")]}}
        devs = {m.name: m.device for m in normalize(raw)}
        self.assertEqual(devs, {"Alpha 9B": "phone", "Big": "computer"})

    def test_dict_keyed_by_id(self):
        raw = {"models": {"alpha": {"name": "Alpha", "repo": "o/alpha-GGUF"}, "beta": {"name": "Beta"}}}
        ms = normalize(raw)
        self.assertEqual(sorted(m.id for m in ms), ["alpha", "beta"])

    def test_junk_is_skipped(self):
        ms = normalize([1, "x", None, {"foo": "bar"}, {"name": "Ok", "repo": "o/ok"}, [], {}])
        self.assertEqual([m.name for m in ms], ["Ok"])

    def test_same_id_kept_once_per_device(self):
        raw = {"computer": [self.ITEM, dict(self.ITEM)], "phone": [self.ITEM]}
        ms = normalize(raw)
        self.assertEqual(sorted(m.device for m in ms), ["computer", "phone"])

    def test_sample_file(self):
        ms = normalize(SAMPLE.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(ms), 10)
        self.assertTrue(all(m.hf_repo.startswith("test-org/") for m in ms))
        self.assertEqual({m.device for m in ms}, {"computer", "phone"})
        ids = [(m.device, m.id) for m in ms]
        self.assertEqual(len(ids), len(set(ids)))


class NormalizeKeyTests(unittest.TestCase):
    def test_key_spelling_and_nested_scores(self):
        m = normalize([{"Title": "X 12B", "HF_Repo": "o/x-12b-GGUF",
                        "scores": {"UGI": "41.5", "Nat_Int": 20}, "Size_GB": 7.5}])[0]
        self.assertEqual(m.ugi, 41.5)
        self.assertEqual(m.natint, 20.0)
        self.assertEqual(m.quants, {"Q4_K_M": 7.5})  # single size, no quant given: Q4_K_M

    def test_ollama_command_gives_repo_and_quant(self):
        m = normalize([{"name": "Y", "ollama": "ollama run hf.co/o/y-GGUF:Q3_K_M", "size": "4.6 GB"}])[0]
        self.assertEqual(m.hf_repo, "o/y-GGUF")
        self.assertEqual(m.quants, {"Q3_K_M": 4.6})

    def test_cmd_only_entry(self):
        m = normalize([{"cmd": "ollama run hf.co/test-org/zeta-7b-uncensored-GGUF:Q4_K_M"}])[0]
        self.assertEqual(m.name, "zeta-7b-uncensored")
        self.assertEqual(m.id, "zeta-7b-uncensored")
        self.assertEqual(m.params_b, 7.0)

    def test_quant_list_with_bytes_and_files(self):
        m = normalize([{"name": "Z", "repo": "o/z", "files": [
            {"quant": "q4_k_m", "size_bytes": 4400000000, "file": "z.Q4_K_M.gguf"},
            {"rfilename": "sub/z.IQ3_M.gguf", "size": 3300000000}]}])[0]
        self.assertEqual(m.quants, {"Q4_K_M": 4.4, "IQ3_M": 3.3})
        self.assertEqual(m.files["Q4_K_M"], "z.Q4_K_M.gguf")
        self.assertEqual(m.files["IQ3_M"], "z.IQ3_M.gguf")

    def test_quant_pairs_strings_and_mb(self):
        m = normalize([{"name": "P", "repo": "o/p", "quants": [["Q4_K_M", "5.4 GB"], ["Q2_K", "3100 MB"]]}])[0]
        self.assertEqual(m.quants, {"Q4_K_M": 5.4, "Q2_K": 3.1})
        m = normalize([{"name": "M", "repo": "o/m", "size_mb": 4900}])[0]
        self.assertEqual(m.quants, {"Q4_K_M": 4.9})
        m = normalize([{"name": "S", "repo": "o/s", "qs": "Q4_K_M: 5.0 GB, Q3_K_M: 4.0 GB"}])[0]
        self.assertEqual(m.quants, {"Q4_K_M": 5.0, "Q3_K_M": 4.0})

    def test_quant_dict_of_dicts(self):
        m = normalize([{"name": "D", "repo": "o/d", "qs": {"Q4_K_M": {"gb": 0.8, "file": "d.Q4_K_M.gguf"}}}])[0]
        self.assertEqual(m.quants, {"Q4_K_M": 0.8})
        self.assertEqual(m.files, {"Q4_K_M": "d.Q4_K_M.gguf"})

    def test_vision_variants(self):
        ms = normalize([
            {"name": "A", "repo": "o/a", "tags": ["vision", "uncensored"]},
            {"name": "B", "repo": "o/b", "tags": "Uncensored, Vision"},
            {"name": "C", "repo": "o/c", "vision": True},
            {"name": "D", "repo": "o/d", "multimodal": "yes"},
            {"name": "E", "repo": "o/e", "tags": ["uncensored"]},
        ])
        self.assertEqual([m.vision for m in ms], [True, True, True, True, False])

    def test_device_field_and_params(self):
        ms = normalize([
            {"name": "A", "repo": "o/a", "device": "Mobile", "params": "8x7B"},
            {"name": "B 3.8B", "repo": "o/b", "platform": "Desktop"},
            {"name": "C", "repo": "o/c", "phone": True, "parameters": 1500000000},
        ])
        self.assertEqual([m.device for m in ms], ["phone", "computer", "phone"])
        self.assertEqual([m.params_b for m in ms], [56.0, 3.8, 1.5])

    def test_huggingface_url_as_repo(self):
        m = normalize([{"name": "U", "url": "https://huggingface.co/o/u-GGUF/tree/main"}])[0]
        self.assertEqual(m.hf_repo, "o/u-GGUF")

    def test_last_resort_guessing(self):
        ms = normalize([
            {"name": "Q", "hf": "o/q-GGUF", "q": {"Q4_K_M": {"size": 5.6}, "Q3_K_M": {"size": 4.4}}},
            {"name": "R", "cmd": {"computer": "ollama run hf.co/o/r-GGUF:Q4_K_M"}, "by_quant": {"Q4_K_M": "5 GB"}},
            {"name": "S", "how": "Copy: ollama run hf.co/o/s-GGUF:Q2_K", "size": 3.1, "desktop": False},
            {"name": "T", "links": {"hf": "https://huggingface.co/o/t-GGUF"},
             "UGI \U0001F3C6": 40.1, "NatInt \U0001F4A1": "22.5"},
        ])
        got = [(m.hf_repo, m.quants, m.device) for m in ms]
        self.assertEqual(got, [("o/q-GGUF", {"Q4_K_M": 5.6, "Q3_K_M": 4.4}, "computer"),
                               ("o/r-GGUF", {"Q4_K_M": 5.0}, "computer"),
                               ("o/s-GGUF", {"Q2_K": 3.1}, "phone"),
                               ("o/t-GGUF", {}, "computer")])
        self.assertEqual((ms[3].ugi, ms[3].natint), (40.1, 22.5))

    def test_missing_scores_are_none(self):
        m = normalize([{"name": "N", "repo": "o/n", "ugi": "-", "natint": None}])[0]
        self.assertIsNone(m.ugi)
        self.assertIsNone(m.natint)


class RefTests(unittest.TestCase):
    def test_parse_ref(self):
        cases = {
            "ollama run hf.co/org/repo-GGUF:Q4_K_M": ("org/repo-GGUF", "Q4_K_M"),
            "ollama pull hf.co/org/repo-GGUF:q3_k_m": ("org/repo-GGUF", "Q3_K_M"),
            "hf.co/org/repo-GGUF:IQ3_M": ("org/repo-GGUF", "IQ3_M"),
            "https://huggingface.co/org/repo-GGUF": ("org/repo-GGUF", None),
            "https://huggingface.co/org/repo-GGUF/blob/main/repo.Q2_K.gguf": ("org/repo-GGUF", "Q2_K"),
            "org/repo-GGUF": ("org/repo-GGUF", None),
            "  `ollama run hf.co/org/repo:Q4_K_M`  ": ("org/repo", "Q4_K_M"),
            "Alpha 9B": (None, None),
            "alpha-9b": (None, None),
            "": (None, None),
        }
        for text, want in cases.items():
            self.assertEqual(models.parse_ref(text), want, text)

    def test_quant_from_text(self):
        self.assertEqual(models.quant_from_text("x.Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(models.quant_from_text("x-UD-Q4_K_XL-00001-of-00002.gguf"), "Q4_K_XL")
        self.assertEqual(models.quant_from_text("x.i1-IQ3_M.gguf"), "IQ3_M")
        self.assertIsNone(models.quant_from_text("README.md"))

    def test_model_ref(self):
        m = Model(id="a", name="A", hf_repo="o/a")
        self.assertEqual(m.ref("Q4_K_M"), "hf.co/o/a:Q4_K_M")
        self.assertEqual(Model(id="b", name="B").ref("Q4_K_M"), "")


class FindTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ms = normalize(SAMPLE.read_text(encoding="utf-8"))

    def test_find_variants(self):
        f = lambda q: (models.find(q, self.ms) or Model(id="-", name="-")).id  # noqa: E731
        self.assertEqual(f("alpha-9b"), "alpha-9b")
        self.assertEqual(f("ALPHA 9B UNCENSORED"), "alpha-9b")
        self.assertEqual(f("test-org/alpha-9b-uncensored-GGUF"), "alpha-9b")
        self.assertEqual(f("ollama run hf.co/test-org/alpha-9b-uncensored-GGUF:Q3_K_M"), "alpha-9b")
        self.assertEqual(f("hf.co/test-org/delta-14b-uncensored-GGUF:Q4_K_M"), "delta-14b")
        self.assertEqual(f("alpha 9b"), "alpha-9b")
        self.assertEqual(f("golf"), "golf-70b")            # unique substring
        self.assertEqual(f("pocket"), "-")                  # ambiguous
        self.assertEqual(f("test-org/unknown-GGUF"), "-")   # repo not in list
        self.assertEqual(f(""), "-")

    def test_suggestions(self):
        self.assertIn("Alpha 9B Uncensored", models.suggestions("alpha 9b uncensord", self.ms))


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = Path(self.tmp.name, "home")
        self.data = Path(self.tmp.name, "data")
        self.home.mkdir()
        self.data.mkdir()
        (self.data / "models.sample.json").write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != "UAI_MODELS"}
        self.patches = [mock.patch.object(state, "HOME", self.home),
                        mock.patch.object(models, "DATA_DIR", self.data),
                        mock.patch.dict(os.environ, env, clear=True)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def test_falls_back_to_sample_and_warns(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            ms, src = models.load_models()
        self.assertTrue(models.is_sample(src))
        self.assertIn("sample data", err.getvalue())
        self.assertTrue(ms)

    def test_order_home_then_repo(self):
        (self.data / "models.json").write_text(json.dumps([{"name": "Repo", "repo": "o/repo"}]))
        ms, src = models.load_models(quiet=True)
        self.assertEqual(Path(src), self.data / "models.json")
        (self.home / "models.json").write_text(json.dumps({"models": [{"name": "Home", "repo": "o/home"}]}))
        ms, src = models.load_models(quiet=True)
        self.assertEqual(Path(src), self.home / "models.json")
        self.assertEqual(ms[0].name, "Home")

    def test_broken_file_is_skipped(self):
        (self.home / "models.json").write_text("{not json")
        with contextlib.redirect_stderr(io.StringIO()):
            ms, src = models.load_models()
        self.assertTrue(models.is_sample(src))

    def test_env_override(self):
        p = Path(self.tmp.name, "custom.json")
        p.write_text(json.dumps([{"name": "Env", "repo": "o/env"}]))
        with mock.patch.dict(os.environ, {"UAI_MODELS": str(p)}):
            ms, src = models.load_models(quiet=True)
        self.assertEqual(ms[0].name, "Env")


# Five real entries copied from https://0xcodila.com/uncensored-ai/models.json (Dec 2026, trimmed keys).
# On the site "hf" is the original model page and "gguf" is the repo Ollama pulls from;
# computer sizes are [size_gb, number of files], phone sizes are plain numbers.
REAL_SITE = json.loads("""
{
        "page": {
            "stats": [
                "189 models"
            ]
        },
        "uses": {
            "computer": [],
            "phone": []
        },
        "models": [
            {
                "id": "c-gemma-4-31b-it-heretic",
                "platform": "computer",
                "name": "gemma-4-31B-it-heretic",
                "author": "coder3101",
                "base": "Gemma 4 31B",
                "params": "31B",
                "vision": true,
                "ugi": 65.69,
                "natint": 36.53,
                "size": 18.7,
                "qs": {
                    "Q2_K": [
                        11.9,
                        1
                    ],
                    "Q3_K_M": [
                        15.3,
                        1
                    ],
                    "Q4_K_M": [
                        18.7,
                        1
                    ]
                },
                "cmd": "ollama run hf.co/mradermacher/gemma-4-31B-it-heretic-GGUF:Q4_K_M",
                "gguf": "mradermacher/gemma-4-31B-it-heretic-GGUF",
                "hf": "https://huggingface.co/coder3101/gemma-4-31B-it-heretic"
            },
            {
                "id": "c-behemoth-x-123b-v2-1",
                "platform": "computer",
                "name": "Behemoth-X-123B-v2.1",
                "author": "TheDrummer",
                "base": null,
                "params": "123B",
                "vision": false,
                "ugi": 49.92,
                "natint": 32.75,
                "size": 73.2,
                "qs": {
                    "Q4_K_M": [
                        73.2,
                        2
                    ]
                },
                "cmd": "llama-server -hf TheDrummer/Behemoth-X-123B-v2.1-GGUF:Q4_K_M",
                "gguf": "TheDrummer/Behemoth-X-123B-v2.1-GGUF",
                "hf": "https://huggingface.co/TheDrummer/Behemoth-X-123B-v2.1"
            },
            {
                "id": "c-qwen3-5-4b-sompoa-heresy-v2",
                "platform": "computer",
                "name": "Qwen3.5-4B-SOMPOA-heresy-v2",
                "author": "MuXodious",
                "base": "Qwen3.5 4B",
                "params": "4B",
                "vision": true,
                "ugi": 44.73,
                "natint": 22.35,
                "size": 2.7,
                "qs": {
                    "Q2_K": [
                        1.8,
                        1
                    ],
                    "Q3_K_M": [
                        2.3,
                        1
                    ],
                    "Q4_K_M": [
                        2.7,
                        1
                    ]
                },
                "cmd": "ollama run hf.co/mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF:Q4_K_M",
                "gguf": "mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF",
                "hf": "https://huggingface.co/MuXodious/Qwen3.5-4B-SOMPOA-heresy-v2"
            },
            {
                "id": "p-qwen3-5-4b-sompoa-heresy-v2",
                "platform": "phone",
                "name": "Qwen3.5-4B-SOMPOA-heresy-v2",
                "author": "MuXodious",
                "base": "Qwen3.5 4B",
                "params": "4B",
                "vision": true,
                "ugi": 44.73,
                "natint": 22.35,
                "size": 2.71,
                "qs": {
                    "Q4_K_M": 2.71,
                    "Q4_K_S": 2.56,
                    "IQ4_XS": 2.45,
                    "Q3_K_M": 2.26,
                    "Q3_K_S": 2.07,
                    "Q2_K": 1.8
                },
                "cmd": "mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF",
                "gguf": "mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF",
                "hf": "https://huggingface.co/MuXodious/Qwen3.5-4B-SOMPOA-heresy-v2"
            },
            {
                "id": "p-qwen3-5-9b-the-defiant-fable-uncensored-heretic-neo-imatrix-max-mtp",
                "platform": "phone",
                "name": "Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP",
                "author": "DavidAU",
                "base": "Qwen3.5 9B",
                "params": "9B",
                "vision": true,
                "ugi": null,
                "natint": null,
                "size": 6.83,
                "qs": {
                    "Q4_K_M": 6.83,
                    "Q4_K_S": 6.55,
                    "IQ4_XS": 6.4,
                    "IQ3_M": 5.62
                },
                "cmd": "DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF",
                "gguf": "DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF",
                "hf": "https://huggingface.co/DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP-GGUF"
            }
        ]
    }
""")


class RealSiteSchemaTests(unittest.TestCase):
    def setUp(self):
        self.ms = {(m.device, m.name): m for m in normalize(REAL_SITE)}

    def test_all_entries_and_devices(self):
        self.assertEqual(len(self.ms), 5)
        self.assertEqual(sorted(d for d, _ in self.ms), ["computer"] * 3 + ["phone"] * 2)

    def test_repo_is_the_gguf_repo_not_the_original(self):
        m = self.ms[("computer", "gemma-4-31B-it-heretic")]
        self.assertEqual(m.hf_repo, "mradermacher/gemma-4-31B-it-heretic-GGUF")
        self.assertEqual(m.ref("Q4_K_M"), "hf.co/mradermacher/gemma-4-31B-it-heretic-GGUF:Q4_K_M")
        self.assertEqual(self.ms[("phone", "Qwen3.5-4B-SOMPOA-heresy-v2")].hf_repo,
                         "mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF")

    def test_quant_sizes_from_size_and_file_count_pairs(self):
        self.assertEqual(self.ms[("computer", "gemma-4-31B-it-heretic")].quants,
                         {"Q2_K": 11.9, "Q3_K_M": 15.3, "Q4_K_M": 18.7})
        self.assertEqual(self.ms[("computer", "Behemoth-X-123B-v2.1")].quants, {"Q4_K_M": 73.2})

    def test_phone_plain_sizes(self):
        self.assertEqual(self.ms[("phone", "Qwen3.5-4B-SOMPOA-heresy-v2")].quants,
                         {"Q4_K_M": 2.71, "Q4_K_S": 2.56, "IQ4_XS": 2.45, "Q3_K_M": 2.26, "Q3_K_S": 2.07,
                          "Q2_K": 1.8})

    def test_scores_vision_params(self):
        m = self.ms[("computer", "gemma-4-31B-it-heretic")]
        self.assertEqual((m.ugi, m.natint, m.vision, m.params_b), (65.69, 36.53, True, 31.0))
        u = self.ms[("phone", "Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP")]
        self.assertIsNone(u.ugi)
        self.assertIsNone(u.natint)


if __name__ == "__main__":
    unittest.main()


class DropMissingTest(unittest.TestCase):
    def test_skips_repos_marked_missing(self):
        import json, tempfile
        from pathlib import Path
        from uai import models as M
        with tempfile.TemporaryDirectory() as d:
            lst = Path(d) / "models.json"
            lst.write_text("[]", encoding="utf-8")
            (Path(d) / "models-status.json").write_text(json.dumps({"missing": ["Org/Gone-GGUF"]}), encoding="utf-8")
            keep = M.Model(id="a", name="A", hf_repo="org/kept-GGUF")
            gone = M.Model(id="b", name="B", hf_repo="org/gone-GGUF")
            self.assertEqual([m.id for m in M.drop_missing([keep, gone], lst)], ["a"])

    def test_no_status_file_keeps_all(self):
        import tempfile
        from pathlib import Path
        from uai import models as M
        with tempfile.TemporaryDirectory() as d:
            keep = M.Model(id="a", name="A", hf_repo="org/kept-GGUF")
            self.assertEqual(len(M.drop_missing([keep], Path(d) / "models.json")), 1)
