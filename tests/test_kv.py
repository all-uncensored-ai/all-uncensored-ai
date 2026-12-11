import struct
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from uai import fit, kv  # noqa: E402
from uai.models import Model  # noqa: E402


def gguf(meta):
    """A minimal GGUF v3 header with these key/values (ints, strings, lists of ints/bools)."""
    out = [b"GGUF", struct.pack("<I", 3), struct.pack("<Q", 0), struct.pack("<Q", len(meta))]

    def s(x):
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    for k, v in meta.items():
        out.append(s(k))
        if isinstance(v, str):
            out += [struct.pack("<I", 8), s(v)]
        elif isinstance(v, list) and v and isinstance(v[0], bool):
            out += [struct.pack("<I", 9), struct.pack("<I", 7), struct.pack("<Q", len(v))]
            out += [struct.pack("<?", x) for x in v]
        elif isinstance(v, list):
            out += [struct.pack("<I", 9), struct.pack("<I", 4), struct.pack("<Q", len(v))]
            out += [struct.pack("<I", x) for x in v]
        else:
            out += [struct.pack("<I", 4), struct.pack("<I", v)]
    return b"".join(out)


# Values copied from the real GGUF headers on Hugging Face (Dec 2026).
MISTRAL_24B = {"general.architecture": "llama", "llama.block_count": 40, "llama.attention.head_count": 32,
               "llama.attention.head_count_kv": 8, "llama.embedding_length": 5120,
               "llama.attention.key_length": 128, "llama.attention.value_length": 128}
QWEN35_27B = {"general.architecture": "qwen35", "qwen35.block_count": 64, "qwen35.attention.head_count": 24,
              "qwen35.attention.head_count_kv": 4, "qwen35.embedding_length": 5120,
              "qwen35.attention.key_length": 256, "qwen35.attention.value_length": 256,
              "qwen35.full_attention_interval": 4}
GEMMA3_27B = {"general.architecture": "gemma3", "gemma3.block_count": 62, "gemma3.attention.head_count": 32,
              "gemma3.attention.head_count_kv": 16, "gemma3.embedding_length": 5376,
              "gemma3.attention.key_length": 128, "gemma3.attention.value_length": 128,
              "gemma3.attention.sliding_window": 1024}


class ParseTests(unittest.TestCase):
    def test_header_roundtrip(self):
        meta = kv.parse_gguf_metadata(gguf(MISTRAL_24B))
        self.assertEqual(meta["llama.block_count"], 40)
        self.assertEqual(meta["general.architecture"], "llama")

    def test_short_buffer_and_not_gguf(self):
        with self.assertRaises(kv._Short):
            kv.parse_gguf_metadata(gguf(MISTRAL_24B)[:40])
        with self.assertRaises(ValueError):
            kv.parse_gguf_metadata(b"PK\x03\x04" + b"\0" * 40)


class CostTests(unittest.TestCase):
    def test_plain_gqa(self):  # 40 layers * 8 heads * (128 + 128) * 2 bytes = 160 KB per token
        self.assertEqual(kv.kv_cost(MISTRAL_24B), (163840, 0))

    def test_hybrid_every_fourth_layer(self):  # 16 attention layers * 4 * 512 * 2 = 64 KB
        self.assertEqual(kv.kv_cost(QWEN35_27B), (65536, 0))

    def test_gemma3_sliding_window(self):
        per_token, fixed = kv.kv_cost(GEMMA3_27B)
        self.assertEqual(per_token, 10 * 16 * 256 * 2)               # 10 global layers
        self.assertEqual(fixed, 52 * 16 * 256 * 2 * 1024)            # 52 sliding layers, 1024 tokens

    def test_per_layer_heads_and_pattern(self):
        meta = {"general.architecture": "g", "g.block_count": 4, "g.attention.head_count": 8,
                "g.attention.head_count_kv": [2, 2, 0, 4], "g.attention.key_length": 128,
                "g.attention.value_length": 128, "g.attention.sliding_window": 512,
                "g.attention.sliding_window_pattern": [True, True, False, False]}
        self.assertEqual(kv.kv_cost(meta), (4 * 256 * 2, 4 * 256 * 2 * 512))


class FitWithRealKvTests(unittest.TestCase):
    def setUp(self):
        kv.reset_cache({})
        self.addCleanup(kv.reset_cache, None)
        self.big = Model(id="q27", name="Q 27B", params_b=27, hf_repo="o/q27-GGUF", ugi=50, natint=30,
                         quants={"Q4_K_M": 16.5, "Q3_K_M": 13.3, "Q2_K": 10.1})
        self.hw = {"mode": "gpu", "budget_gb": 10.6, "vram_gb": 12.0, "ram_gb": 16.0, "free_disk_gb": 100.0}

    def test_unknown_kv_keeps_old_rule(self):
        self.assertEqual(fit.need_gb(10.1, self.big, "Q2_K"), 10.1 + fit.OVERHEAD_GB)
        self.assertEqual(fit.best_quant(self.big, dict(self.hw, budget_gb=11.6))[:2], ("Q2_K", 10.1))

    def test_real_kv_and_desktop_reserve_drop_the_27b(self):
        # The real case on an RTX 3060 under Windows: 1.4 GB taken by the desktop, so 10.6 GB left.
        kv.reset_cache({"o/q27-gguf:Q2_K": [65536, 0], "o/q27-gguf:": [65536, 0]})
        self.assertAlmostEqual(fit.need_gb(10.1, self.big, "Q2_K"), 10.1 + 1.0 + 65536 * 8192 / 1e9)
        self.assertEqual(fit.best_quant(self.big, self.hw)[2], "slow")

    def test_context_shrinks_before_the_model_is_dropped(self):
        kv.reset_cache({"o/q27-gguf:": [163840, 0]})
        m = Model(id="r", name="R 24B", params_b=24, hf_repo="o/q27-GGUF", quants={"Q2_K": 8.0})
        self.assertEqual(fit.num_ctx_for(12.0, 8.0, m, "Q2_K"), 16384)   # 8 + 1 + 2.7 GB
        self.assertEqual(fit.num_ctx_for(10.4, 8.0, m, "Q2_K"), 8192)    # 8 + 1 + 1.3 GB
        self.assertEqual(fit.best_quant(m, dict(self.hw, budget_gb=10.4))[2], "fits")
        self.assertEqual(fit.best_quant(m, dict(self.hw, budget_gb=10.2))[2], "slow")

    def test_lookup_reads_header_and_caches(self):
        with mock.patch.object(kv, "_file_for", return_value="q27.Q2_K.gguf"), \
                mock.patch.object(kv, "_fetch_header", return_value=QWEN35_27B), \
                mock.patch.object(kv, "_save"):
            self.assertEqual(kv.lookup(self.big, "Q2_K"), (65536, 0))
        self.assertTrue(kv.is_known(self.big, "Q3_K_M"))  # same architecture for every quant

    def test_lookup_offline_leaves_estimate(self):
        with mock.patch.object(kv, "_file_for", side_effect=OSError("offline")):
            self.assertIsNone(kv.lookup(self.big, "Q2_K"))
        self.assertFalse(kv.is_known(self.big, "Q2_K"))


class ReviewFixTests(unittest.TestCase):
    def setUp(self):
        kv.reset_cache({})
        self.addCleanup(kv.reset_cache, None)

    def test_no_sharing_between_models_of_one_family(self):
        # A hybrid Qwen3.5 9B must not lend its tiny KV cost to a dense "qwen 9b" fine-tune.
        hybrid = Model(id="h", name="H 9B", family="qwen", params_b=9, hf_repo="o/hybrid-9b-GGUF")
        dense = Model(id="d", name="D 9B", family="qwen", params_b=9, hf_repo="o/dense-9b-GGUF")
        with mock.patch.object(kv, "_file_for", return_value="h.Q4_K_M.gguf"),                 mock.patch.object(kv, "_fetch_header", return_value=QWEN35_27B),                 mock.patch.object(kv, "_save"):
            kv.lookup(hybrid, "Q4_K_M")
        self.assertTrue(kv.is_known(hybrid, "Q4_K_M"))
        self.assertFalse(kv.is_known(dense, "Q4_K_M"))

    def test_failed_read_is_not_retried_in_one_run(self):
        m = Model(id="x", name="X 9B", params_b=9, hf_repo="o/x-GGUF")
        calls = []
        with mock.patch.object(kv, "_file_for", side_effect=lambda r, q: calls.append(1)):
            self.assertIsNone(kv.lookup(m, "Q4_K_M"))
            self.assertIsNone(kv.lookup(m, "Q4_K_M"))
        self.assertEqual(len(calls), 1)
        self.assertTrue(kv.failed(m, "Q4_K_M"))

    def test_broken_header_never_raises(self):
        m = Model(id="x", name="X 9B", params_b=9, hf_repo="o/x-GGUF")
        with mock.patch.object(kv, "_file_for", return_value="x.gguf"),                 mock.patch.object(kv, "_fetch_header", side_effect=RuntimeError("boom")):
            self.assertIsNone(kv.lookup(m, "Q4_K_M"))


if __name__ == "__main__":
    unittest.main()
