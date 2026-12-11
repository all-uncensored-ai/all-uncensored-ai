import os
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uai import detect  # noqa: E402


class ProfileTests(unittest.TestCase):
    EXPECTED = {
        "laptop-8gb": ("cpu", 4.8),
        "laptop-16gb": ("cpu", 9.6),
        "rtx3060": ("gpu", 11.0),   # 12 GB minus the 1 GB Windows desktop floor
        "rtx4090": ("gpu", 23.0),
        "mac-16gb": ("unified", 12.0),
        "mac-32gb": ("unified", 24.0),
        "mac-64gb": ("unified", 48.0),
    }
    KEYS = ("os", "arch", "cpu", "cores", "ram_gb", "free_disk_gb", "gpus", "mode", "budget_gb")

    def test_all_profiles_present(self):
        self.assertEqual(set(detect.PROFILES), set(self.EXPECTED))

    def test_profile_mode_and_budget(self):
        for name, (mode, budget) in self.EXPECTED.items():
            hw = detect.detect(name)
            self.assertEqual(hw["mode"], mode, name)
            self.assertAlmostEqual(hw["budget_gb"], budget, places=3, msg=name)
            self.assertEqual(hw["free_disk_gb"], 500.0)
            self.assertEqual(hw["profile"], name)
            for k in self.KEYS:
                self.assertIn(k, hw)

    def test_rtx_profiles_ram_and_vram(self):
        hw = detect.detect("rtx3060")
        self.assertEqual(hw["ram_gb"], 32.0)
        self.assertEqual(hw["vram_gb"], 12.0)
        self.assertEqual(hw["gpus"][0]["vendor"], "nvidia")
        self.assertEqual(detect.detect("rtx4090")["ram_gb"], 64.0)

    def test_unknown_profile(self):
        with self.assertRaises(ValueError):
            detect.detect("toaster")

    def test_profiles_are_not_mutated(self):
        detect.detect("rtx3060")["gpus"].append({"vendor": "x"})
        self.assertEqual(len(detect.detect("rtx3060")["gpus"]), 1)


class BudgetRuleTests(unittest.TestCase):
    def test_small_gpu_counts_as_cpu(self):
        hw = detect.finish({"ram_gb": 16.0, "gpus": [{"vendor": "nvidia", "name": "GT 1030", "vram_gb": 2.0}]})
        self.assertEqual(hw["mode"], "cpu")
        self.assertAlmostEqual(hw["budget_gb"], 9.6)
        self.assertTrue(any("under 4 GB" in n for n in hw["notes"]))

    def test_gpu_exactly_4gb_is_gpu(self):
        hw = detect.finish({"ram_gb": 16.0, "gpus": [{"vendor": "nvidia", "name": "x", "vram_gb": 4.0}]})
        self.assertEqual(hw["mode"], "gpu")
        self.assertEqual(hw["budget_gb"], 4.0)

    def test_multi_gpu_sums_and_notes(self):
        g = {"vendor": "nvidia", "name": "RTX 3060", "vram_gb": 12.0}
        hw = detect.finish({"ram_gb": 64.0, "gpus": [dict(g), dict(g)]})
        self.assertEqual(hw["budget_gb"], 24.0)
        self.assertTrue(any("2 GPUs" in n for n in hw["notes"]))

    def test_mixed_vendors_counts_biggest_vendor(self):
        hw = detect.finish({"ram_gb": 32.0, "gpus": [
            {"vendor": "nvidia", "name": "RTX 4070", "vram_gb": 12.0},
            {"vendor": "amd", "name": "RX 6600", "vram_gb": 8.0}]})
        self.assertEqual(hw["budget_gb"], 12.0)

    def test_intel_mac_is_cpu_only(self):
        # docs.ollama.com/macos: "Apple M series (CPU and GPU support) or x86 (CPU only)".
        # An Intel MacBook Pro with a Radeon Pro 5500M: _gpus() gives [] on Intel Macs.
        hw = detect.finish({"os": "macos", "ram_gb": 16.0, "gpus": [], "apple_silicon": False})
        self.assertEqual(hw["mode"], "cpu")
        self.assertAlmostEqual(hw["budget_gb"], 9.6)
        self.assertTrue(any("Intel Mac" in n for n in hw["notes"]))
        self.assertIn("Intel Macs", detect.describe_gpu(hw))
        self.assertEqual(detect._gpus("macos", False, "Intel(R) Core(TM) i9-9880H CPU @ 2.30GHz"), [])

    def test_apple_silicon_75_percent(self):
        hw = detect.finish({"ram_gb": 24.0, "gpus": [], "apple_silicon": True})
        self.assertEqual(hw["mode"], "unified")
        self.assertEqual(hw["budget_gb"], 18.0)
        self.assertNotIn("apple_silicon", hw)


class ParserTests(unittest.TestCase):
    def test_nvidia_smi(self):
        out = "NVIDIA GeForce RTX 3060, 12288\nNVIDIA GeForce RTX 3090, 24576\nNVIDIA GB10, [N/A]\n\n"
        gpus = detect.parse_nvidia_smi(out)
        self.assertEqual([g["vram_gb"] for g in gpus], [12.0, 24.0])
        self.assertEqual(gpus[0]["name"], "NVIDIA GeForce RTX 3060")
        self.assertEqual(detect.parse_nvidia_smi(None), [])

    def test_windows_registry_entries(self):
        entries = [
            {"name": "NVIDIA GeForce RTX 4080", "qw": 17171480576, "dw": 4293918720},
            {"name": "AMD Radeon RX 7900 XTX", "qw": None, "dw": [0, 0, 0, 0, 6, 0, 0, 0]},
            {"name": "Microsoft Basic Display Adapter", "qw": None, "dw": None},
            {"name": None, "qw": 123},
        ]
        gpus = detect.parse_windows_adapters(entries)
        self.assertEqual(len(gpus), 2)
        self.assertEqual(gpus[0]["vendor"], "nvidia")
        self.assertAlmostEqual(gpus[0]["vram_gb"], 16.0, places=1)
        self.assertEqual(gpus[1]["vendor"], "amd")
        self.assertAlmostEqual(gpus[1]["vram_gb"], 24.0, places=1)

    def test_amd_sysfs(self):
        with tempfile.TemporaryDirectory() as d:
            dev = Path(d, "card0", "device")
            dev.mkdir(parents=True)
            (dev / "mem_info_vram_total").write_text(str(16 * 1024 ** 3))
            (dev / "vendor").write_text("0x1002\n")
            Path(d, "card0-DP-1").mkdir()
            other = Path(d, "card1", "device")
            other.mkdir(parents=True)
            (other / "vendor").write_text("0x8086\n")
            gpus = detect._amd_linux(d)
        self.assertEqual(gpus, [{"vendor": "amd", "name": "AMD Radeon GPU", "vram_gb": 16.0}])

    def test_vendor_of(self):
        self.assertEqual(detect.vendor_of("NVIDIA GeForce RTX 3060"), "nvidia")
        self.assertEqual(detect.vendor_of("AMD Radeon RX 6800"), "amd")
        self.assertEqual(detect.vendor_of("Intel(R) Arc(TM) A770"), "intel")


class RealDetectTests(unittest.TestCase):
    def test_real_detect_never_raises(self):
        hw = detect.detect()
        self.assertIn(hw["mode"], ("gpu", "unified", "cpu"))
        self.assertIsInstance(hw["gpus"], list)
        self.assertGreaterEqual(hw["budget_gb"], 0)
        self.assertIsNone(hw["profile"])

    def test_models_dir_env(self):
        old = os.environ.get("OLLAMA_MODELS")
        os.environ["OLLAMA_MODELS"] = os.path.join(tempfile.gettempdir(), "uai-test-models")
        try:
            self.assertEqual(str(detect.models_dir()), os.environ["OLLAMA_MODELS"])
            self.assertIsNotNone(detect.free_disk_gb())
        finally:
            if old is None:
                del os.environ["OLLAMA_MODELS"]
            else:
                os.environ["OLLAMA_MODELS"] = old


class LinuxModelsDirTests(unittest.TestCase):
    """docs.ollama.com/faq: Linux models live in /usr/share/ollama/.ollama/models (systemd service)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.home = root / "home"
        self.home.mkdir()
        self.service_home = root / "usr-share-ollama"
        self.unit = root / "ollama.service"
        self.systemd = root / "run-systemd-system"
        patches = [
            mock.patch.object(detect.sys, "platform", "linux"),
            mock.patch.object(detect.Path, "home", classmethod(lambda cls: self.home)),
            mock.patch.object(detect, "LINUX_SERVICE_MODELS", str(self.service_home / ".ollama" / "models")),
            mock.patch.object(detect, "LINUX_SERVICE_UNIT", str(self.unit)),
            mock.patch.object(detect, "SYSTEMD_RUNNING", str(self.systemd)),
            mock.patch.dict(os.environ, {}, clear=False),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("OLLAMA_MODELS", None)

    def test_service_unit_wins(self):
        self.unit.write_text("[Service]\nExecStart=/usr/local/bin/ollama serve\nUser=ollama\n")
        (self.home / ".ollama" / "models").mkdir(parents=True)
        self.assertEqual(str(detect.models_dir()), detect.LINUX_SERVICE_MODELS)

    def test_before_install_with_systemd_points_at_service_disk(self):
        self.systemd.mkdir()
        self.assertEqual(str(detect.models_dir()), detect.LINUX_SERVICE_MODELS)
        self.assertIsNotNone(detect.free_disk_gb(detect.models_dir()))

    def test_own_ollama_serve_uses_home(self):
        (self.home / ".ollama" / "models").mkdir(parents=True)
        self.assertEqual(detect.models_dir(), self.home / ".ollama" / "models")

    def test_no_systemd_uses_home(self):
        self.assertEqual(detect.models_dir(), self.home / ".ollama" / "models")

    def test_private_service_folder_never_raises(self):
        # Right after the official install the person is not in the "ollama" group yet, so
        # stat() fails: PermissionError: [Errno 13] Permission denied: '/usr/share/ollama/.ollama/models'
        self.unit.write_text("[Service]\nUser=ollama\n")
        service = Path(detect.LINUX_SERVICE_MODELS)
        real_exists = Path.exists

        def exists(p):
            if str(p).startswith(str(self.service_home)):
                raise PermissionError(13, "Permission denied", str(p))
            return real_exists(p)

        with mock.patch.object(detect.Path, "exists", exists):
            self.assertEqual(detect.models_dir(), service)
            self.assertIsNotNone(detect.free_disk_gb(service))


class DesktopReserveTests(unittest.TestCase):
    def test_measured_use_minus_ollama(self):
        gpus = [{"vendor": "nvidia", "vram_gb": 12.0, "vram_used_gb": 8.3}]
        # 8.3 GB in use, 6.6 GB of it is a model Ollama loaded: 1.7 GB is the desktop and apps.
        self.assertEqual(detect.desktop_reserve("windows", gpus, 6.6), 1.7)

    def test_floor_when_little_is_used(self):
        gpus = [{"vendor": "nvidia", "vram_gb": 12.0, "vram_used_gb": 0.3}]
        self.assertEqual(detect.desktop_reserve("windows", gpus), 1.0)
        self.assertEqual(detect.desktop_reserve("linux", gpus), 0.5)
        self.assertEqual(detect.desktop_reserve("linux", [{"vendor": "nvidia", "vram_gb": 24.0}]), 0.5)

    def test_budget_subtracts_reserve(self):
        hw = detect.finish({"os": "windows", "ram_gb": 16.0, "apple_silicon": False, "ollama_vram_gb": 0.0,
                            "gpus": [{"vendor": "nvidia", "name": "RTX 3060", "vram_gb": 12.0, "vram_used_gb": 1.43}]})
        self.assertEqual(hw["vram_gb"], 12.0)
        self.assertEqual(hw["vram_reserved_gb"], 1.4)
        self.assertEqual(hw["budget_gb"], 10.6)
        self.assertNotIn("ollama_vram_gb", hw)

    def test_parse_nvidia_smi_with_used(self):
        self.assertEqual(detect.parse_nvidia_smi("NVIDIA GeForce RTX 3060, 12288, 1464\n"),
                         [{"vendor": "nvidia", "name": "NVIDIA GeForce RTX 3060", "vram_gb": 12.0, "vram_used_gb": 1.43}])
        self.assertEqual(detect.parse_nvidia_smi("RTX 4090, 24564\n")[0]["vram_gb"], 24.0)

    # /api/ps reply from the Ollama API docs (docs/api.md, "List Running Models"); size_vram is bytes.
    PS_SAMPLE = {"models": [{"name": "mistral:latest", "model": "mistral:latest", "size": 5137025024,
                             "details": {"format": "gguf", "quantization_level": "Q4_0"},
                             "expires_at": "2024-06-04T14:38:31.83753-07:00", "size_vram": 5137025024}]}

    def test_ollama_vram_same_unit_as_nvidia_smi(self):
        # nvidia-smi MiB / 1024 is GiB, so Ollama's bytes must be divided by 1024**3, not 1e9.
        self.assertAlmostEqual(detect.ollama_vram_from_ps(self.PS_SAMPLE), 4.78, places=2)
        gpus = detect.parse_nvidia_smi("NVIDIA GeForce RTX 3060, 12288, 6400\n")  # 6.25 GiB in use
        ollama_gb = detect.ollama_vram_from_ps(self.PS_SAMPLE)
        self.assertEqual(detect.desktop_reserve("windows", gpus, ollama_gb), 1.5)
        self.assertEqual(detect.ollama_vram_from_ps({"models": None}), 0.0)
        self.assertEqual(detect.ollama_vram_from_ps(None), 0.0)

    def test_ollama_ps_skips_http_proxy(self):
        import http.server
        import json as _json
        import threading
        body = _json.dumps(self.PS_SAMPLE).encode("utf-8")

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200 if self.path == "/api/ps" else 404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        env = {"OLLAMA_HOST": "127.0.0.1:%d" % srv.server_port,
               "http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"}
        with mock.patch.dict(os.environ, env):
            os.environ.pop("no_proxy", None)
            os.environ.pop("NO_PROXY", None)
            self.assertAlmostEqual(detect._ollama_vram_gb(timeout=5), 4.78, places=2)


if __name__ == "__main__":
    unittest.main()
