"""Hardware detection -> one dict the rest of uai works from.

Keys: os, os_version, arch, cpu, cores, ram_gb, free_disk_gb, models_dir,
gpus [{vendor, name, vram_gb}], mode ("gpu" | "unified" | "cpu"), budget_gb,
vram_gb (usable GPU memory in gpu mode, else 0), notes [str], profile (name or None).

Budget rules: dGPU = total VRAM (several GPUs of one vendor are added up);
Apple Silicon = 75% of RAM; CPU = 60% of RAM. A GPU under 4 GB counts as CPU mode.
Every probe has a timeout and falls back quietly: detection never raises.
"""

import copy
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

TIMEOUT = 10
MIN_GPU_GB = 4.0
UNIFIED_SHARE = 0.75
# VRAM the desktop keeps for itself on a graphics card that also drives the screen. We use what
# nvidia-smi says other programs use right now (not counting Ollama's own models), but never less
# than this. On Windows the desktop and open apps easily take 1 to 2 GB.
DESKTOP_RESERVE_GB = {"windows": 1.0, "linux": 0.5}
CPU_SHARE = 0.60
GIB = 1024 ** 3

# Simulated machines for tests, CI and the README table (disk: 500 GB free).
PROFILES = {
    "laptop-8gb": {"os": "linux", "os_version": "simulated", "arch": "x86_64",
                   "cpu": "Laptop CPU (simulated)", "cores": 8, "ram_gb": 8.0, "gpus": [],
                   "apple_silicon": False},
    "laptop-16gb": {"os": "linux", "os_version": "simulated", "arch": "x86_64",
                    "cpu": "Laptop CPU (simulated)", "cores": 12, "ram_gb": 16.0, "gpus": [],
                    "apple_silicon": False},
    "rtx3060": {"os": "windows", "os_version": "simulated", "arch": "x86_64",
                "cpu": "Desktop CPU (simulated)", "cores": 12, "ram_gb": 32.0,
                "gpus": [{"vendor": "nvidia", "name": "NVIDIA GeForce RTX 3060", "vram_gb": 12.0}],
                "apple_silicon": False},
    "rtx4090": {"os": "windows", "os_version": "simulated", "arch": "x86_64",
                "cpu": "Desktop CPU (simulated)", "cores": 24, "ram_gb": 64.0,
                "gpus": [{"vendor": "nvidia", "name": "NVIDIA GeForce RTX 4090", "vram_gb": 24.0}],
                "apple_silicon": False},
    "mac-16gb": {"os": "macos", "os_version": "simulated", "arch": "arm64",
                 "cpu": "Apple M-series (simulated)", "cores": 8, "ram_gb": 16.0, "gpus": [],
                 "apple_silicon": True},
    "mac-32gb": {"os": "macos", "os_version": "simulated", "arch": "arm64",
                 "cpu": "Apple M-series Pro (simulated)", "cores": 12, "ram_gb": 32.0, "gpus": [],
                 "apple_silicon": True},
    "mac-64gb": {"os": "macos", "os_version": "simulated", "arch": "arm64",
                 "cpu": "Apple M-series Max (simulated)", "cores": 16, "ram_gb": 64.0, "gpus": [],
                 "apple_silicon": True},
}
PROFILE_DISK_GB = 500.0


# ---------------------------------------------------------------- small helpers

def _run(cmd, timeout=TIMEOUT):
    """Run a command (list form). stdout text, or None on any failure."""
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                           timeout=timeout, universal_newlines=True, encoding="utf-8", errors="replace",
                           **kwargs)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout


def _read(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _sysctl(name):
    out = _run(["sysctl", "-n", name], timeout=5)
    return out.strip() if out else None


def vendor_of(name):
    n = (name or "").lower()
    if any(k in n for k in ("nvidia", "geforce", "quadro", "tesla", "rtx", "gtx")):
        return "nvidia"
    if any(k in n for k in ("amd", "radeon", "ati ")):
        return "amd"
    if "intel" in n or " arc" in n:
        return "intel"
    if "apple" in n:
        return "apple"
    return "other"


# ---------------------------------------------------------------- OS, CPU, RAM, disk

def _os_info():
    system = platform.system()
    if system == "Darwin":
        return "macos", platform.mac_ver()[0] or platform.release()
    if system == "Windows":
        ver = platform.version()
        try:
            build = int(ver.split(".")[2])
        except (IndexError, ValueError):
            build = 0
        name = "11" if (platform.release() == "10" and build >= 22000) else platform.release()
        return "windows", "Windows %s (build %s)" % (name, build or ver)
    if system == "Linux":
        rel = _read("/etc/os-release") or ""
        m = re.search(r'^PRETTY_NAME="?([^"\n]+)"?', rel, re.M)
        return "linux", m.group(1) if m else platform.release()
    return system.lower() or "unknown", platform.release()


def _cpu_name(osname):
    try:
        if osname == "macos":
            name = _sysctl("machdep.cpu.brand_string")
            if name:
                return name
        elif osname == "windows":
            import winreg  # stdlib, Windows only
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            try:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
            finally:
                winreg.CloseKey(key)
        elif osname == "linux":
            txt = _read("/proc/cpuinfo") or ""
            for field in ("model name", "Hardware", "Model", "cpu model"):
                m = re.search(r"^%s\s*:\s*(.+)$" % re.escape(field), txt, re.M)
                if m:
                    return m.group(1).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown CPU"


def _ram_bytes(osname):
    try:
        if osname == "linux":
            m = re.search(r"^MemTotal:\s+(\d+)\s*kB", _read("/proc/meminfo") or "", re.M)
            if m:
                return int(m.group(1)) * 1024
        elif osname == "macos":
            v = _sysctl("hw.memsize")
            if v and v.isdigit():
                return int(v)
        elif osname == "windows":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullTotalPhys)
    except Exception:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return 0


LINUX_SERVICE_MODELS = "/usr/share/ollama/.ollama/models"
LINUX_SERVICE_UNIT = "/etc/systemd/system/ollama.service"
SYSTEMD_RUNNING = "/run/systemd/system"


def _exists(path):
    """Path.exists() that never raises. Path.exists() raises PermissionError when a parent folder
    is private, e.g. /usr/share/ollama right after the Linux install (the person is not yet in
    the ollama group, that needs a new login)."""
    try:
        return Path(path).exists()
    except (OSError, ValueError):
        return False


def models_dir():
    """Folder Ollama keeps models in (docs.ollama.com/faq, "Where are models stored?").

    OLLAMA_MODELS if set. Linux: the official installer runs Ollama as a systemd service as the
    user "ollama", so models go to /usr/share/ollama/.ollama/models, often on another disk than
    /home. ~/.ollama/models is used only without that service (the person runs `ollama serve`).
    """
    env = os.environ.get("OLLAMA_MODELS")
    if env:
        return Path(env).expanduser()
    home = Path.home() / ".ollama" / "models"
    if sys.platform.startswith("linux"):
        service = Path(LINUX_SERVICE_MODELS)
        if _exists(LINUX_SERVICE_UNIT):
            return service
        if not _exists(home) and (_exists(service.parent.parent) or _exists(SYSTEMD_RUNNING)):
            return service  # installed, or the official installer will set up the service
    return home


def free_disk_gb(path=None):
    p = Path(path) if path else models_dir()
    for candidate in [p] + list(p.parents):
        try:
            if candidate.exists():
                return round(shutil.disk_usage(str(candidate)).free / GIB, 1)
        except OSError:
            continue
    return None


# ---------------------------------------------------------------- GPUs

def parse_nvidia_smi(text):
    """Lines 'name, total MiB[, used MiB]' from nvidia-smi csv,noheader,nounits -> GPU dicts."""
    gpus = []
    for line in (text or "").splitlines():
        if "," not in line:
            continue
        parts = [p.strip() for p in line.split(",")]
        used = None
        if len(parts) >= 3:
            try:
                used = round(float(parts[-1]) / 1024.0, 2)
                parts = parts[:-1]
            except ValueError:
                parts = parts[:-1]
        name, mem = ",".join(parts[:-1]), parts[-1]
        try:
            vram = round(float(mem) / 1024.0, 1)
        except ValueError:
            continue  # "[N/A]" on some unified memory systems
        g = {"vendor": "nvidia", "name": name.strip(), "vram_gb": vram}
        if used is not None:
            g["vram_used_gb"] = used
        gpus.append(g)
    return gpus


def _nvidia():
    exe = shutil.which("nvidia-smi")
    if not exe and os.name == "nt":
        guess = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe"
        exe = str(guess) if guess.exists() else None
    if not exe:
        return []
    out = _run([exe, "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"])
    return parse_nvidia_smi(out)


def _amd_linux(drm="/sys/class/drm"):
    """AMD cards from sysfs mem_info_vram_total (amdgpu driver)."""
    gpus = []
    try:
        cards = sorted(p for p in Path(drm).glob("card*") if re.fullmatch(r"card\d+", p.name))
    except OSError:
        return gpus
    for card in cards:
        dev = card / "device"
        raw = _read(dev / "mem_info_vram_total")
        if not raw or not raw.isdigit():
            continue
        vendor_id = (_read(dev / "vendor") or "").lower()
        if vendor_id and vendor_id != "0x1002":
            continue
        name = _read(dev / "product_name") or "AMD Radeon GPU"
        gpus.append({"vendor": "amd", "name": name, "vram_gb": round(int(raw) / GIB, 1)})
    return gpus


_WIN_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
_PS_SCRIPT = (
    "$ErrorActionPreference='SilentlyContinue';"
    "Get-ItemProperty -Path 'HKLM:\\" + _WIN_CLASS + "\\0*' | ForEach-Object {"
    "[PSCustomObject]@{name=$_.DriverDesc;qw=$_.'HardwareInformation.qwMemorySize';"
    "dw=$_.'HardwareInformation.MemorySize'}} | ConvertTo-Json -Compress"
)


def _mem_value(v):
    """Registry memory value: int, or REG_BINARY bytes / list of byte ints (little endian)."""
    if isinstance(v, bool) or v is None:
        return 0
    if isinstance(v, int):
        return v
    if isinstance(v, (bytes, bytearray)):
        return int.from_bytes(bytes(v), "little")
    if isinstance(v, list) and all(isinstance(x, int) for x in v):
        return int.from_bytes(bytes(x & 0xFF for x in v), "little")
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def parse_windows_adapters(entries):
    """[{name, qw, dw}] -> GPU dicts. qwMemorySize is trusted; the old 32-bit MemorySize caps at 4 GB."""
    gpus = []
    for e in entries or []:
        if not isinstance(e, dict) or not e.get("name"):
            continue
        size = _mem_value(e.get("qw")) or _mem_value(e.get("dw"))
        if size <= 0:
            continue
        name = str(e["name"]).strip()
        gpus.append({"vendor": vendor_of(name), "name": name, "vram_gb": round(size / GIB, 1)})
    return gpus


def _windows_adapters():
    for shell in ("powershell", "pwsh"):
        exe = shutil.which(shell)
        if not exe:
            continue
        out = _run([exe, "-NoProfile", "-NonInteractive", "-Command", _PS_SCRIPT], timeout=15)
        if not out or not out.strip():
            continue
        try:
            data = json.loads(out)
        except ValueError:
            continue
        return parse_windows_adapters(data if isinstance(data, list) else [data])
    # Fallback without PowerShell: read the same registry values directly.
    entries = []
    try:
        import winreg
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _WIN_CLASS)
        i = 0
        while True:
            try:
                sub = winreg.EnumKey(root, i)
            except OSError:
                break
            i += 1
            if not sub.isdigit():
                continue
            try:
                k = winreg.OpenKey(root, sub)
            except OSError:
                continue
            e = {}
            for field, value_name in (("name", "DriverDesc"), ("qw", "HardwareInformation.qwMemorySize"),
                                      ("dw", "HardwareInformation.MemorySize")):
                try:
                    e[field] = winreg.QueryValueEx(k, value_name)[0]
                except OSError:
                    pass
            winreg.CloseKey(k)
            entries.append(e)
        winreg.CloseKey(root)
    except Exception:
        return []
    return parse_windows_adapters(entries)


def _gpus(osname, apple_silicon, cpu):
    if osname == "macos":
        if apple_silicon:
            return [{"vendor": "apple", "name": "%s GPU (unified memory)" % cpu, "vram_gb": None}]
        return []  # Intel Mac: CPU mode
    gpus = _nvidia()
    if osname == "linux":
        gpus += _amd_linux()
    elif osname == "windows":
        others = _windows_adapters()
        if gpus:  # nvidia-smi already gave exact NVIDIA numbers
            others = [g for g in others if g["vendor"] != "nvidia"]
        gpus += others
    return gpus


def _is_apple_silicon():
    if platform.system() != "Darwin":
        return False
    if platform.machine().lower() in ("arm64", "aarch64"):
        return True
    return _sysctl("hw.optional.arm64") == "1"  # Python running under Rosetta


# ---------------------------------------------------------------- budget

def finish(info):
    """Add mode, budget_gb, vram_gb and notes from os/ram/gpus. Works on real and simulated data."""
    hw = copy.deepcopy(info)
    ram = float(hw.get("ram_gb") or 0)
    gpus = hw.setdefault("gpus", [])
    notes = hw.setdefault("notes", [])
    apple = hw.pop("apple_silicon", False)
    if apple:
        hw["mode"] = "unified"
        hw["vram_gb"] = 0.0
        hw["budget_gb"] = round(ram * UNIFIED_SHARE, 1)
    else:
        usable = [g for g in gpus if g.get("vendor") != "apple" and (g.get("vram_gb") or 0) >= MIN_GPU_GB]
        if usable:
            top = max(usable, key=lambda g: g["vram_gb"])["vendor"]
            same = [g for g in usable if g.get("vendor") == top]
            vram = round(sum(g["vram_gb"] for g in same), 1)
            hw["mode"] = "gpu"
            hw["vram_gb"] = vram
            reserve = desktop_reserve(hw.get("os"), same, hw.pop("ollama_vram_gb", 0.0))
            hw["vram_reserved_gb"] = reserve
            hw["budget_gb"] = round(max(0.0, vram - reserve), 1)
            if reserve:
                notes.append("%s GB of the GPU is kept free for the screen and open programs." % _num(reserve))
            if len(same) > 1:
                notes.append("%d GPUs: their VRAM is added up to %s GB (Ollama splits the model across them)."
                             % (len(same), _num(vram)))
            if len(same) < len(usable):
                notes.append("Only the %s GPUs are counted: Ollama does not split one model across GPU brands."
                             % top.upper())
        else:
            hw["mode"] = "cpu"
            hw["vram_gb"] = 0.0
            hw["budget_gb"] = round(ram * CPU_SHARE, 1)
            if hw.get("os") == "macos":
                # docs.ollama.com/macos: "Apple M series (CPU and GPU support) or x86 (CPU only)"
                notes.append("Intel Mac: Ollama runs models on the CPU only, its graphics chip is not used.")
            elif any((g.get("vram_gb") or 0) > 0 for g in gpus):
                notes.append("GPU has under %d GB of memory, so the model runs on the CPU." % MIN_GPU_GB)
            else:
                notes.append("No usable GPU found, so the model runs on the CPU (slower).")
    return hw


def _num(x):
    return ("%.1f" % x).rstrip("0").rstrip(".")


def desktop_reserve(osname, gpus, ollama_gb=0.0):
    """GB of VRAM other programs hold (measured, minus Ollama's own models), at least the OS floor."""
    floor = DESKTOP_RESERVE_GB.get(osname or "", 0.0)
    used = [g.get("vram_used_gb") for g in gpus if g.get("vram_used_gb") is not None]
    measured = max(0.0, sum(used) - float(ollama_gb or 0)) if used else 0.0
    return round(max(floor, measured), 1)


def ollama_vram_from_ps(data):
    """GB (GiB, like nvidia-smi's MiB / 1024) held in VRAM by models in an /api/ps reply.

    size_vram is in bytes (docs/api.md, "List Running Models"): 5137025024 -> 4.78.
    """
    try:
        total = sum(float(m.get("size_vram") or 0) for m in (data or {}).get("models") or [])
    except (TypeError, ValueError, AttributeError):
        return 0.0
    return total / GIB


def _ollama_vram_gb(timeout=1.5):
    """VRAM held by models Ollama has loaded now (they are ours to unload, not the desktop's)."""
    import urllib.request
    try:
        from uai import ollama
        url = ollama.base_url().rstrip("/") + "/api/ps"
        # no HTTP proxy for the local server (http_proxy is common on company Linux machines)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=timeout) as r:
            return ollama_vram_from_ps(json.loads(r.read().decode("utf-8")))
    except Exception:
        return 0.0


def detect(profile=None):
    """Hardware dict for this machine, or for a built-in profile name (raises ValueError if unknown)."""
    if profile:
        if profile not in PROFILES:
            raise ValueError("unknown profile %r (choose from: %s)" % (profile, ", ".join(PROFILES)))
        base = copy.deepcopy(PROFILES[profile])
        base.update({"free_disk_gb": PROFILE_DISK_GB, "models_dir": None, "profile": profile, "notes": []})
        return finish(base)

    osname, osver = _os_info()
    apple = _is_apple_silicon()
    cpu = _cpu_name(osname)
    mdir = models_dir()
    info = {
        "os": osname,
        "os_version": osver,
        "arch": platform.machine().lower() if not apple else "arm64",
        "cpu": cpu,
        "cores": os.cpu_count() or 1,
        "ram_gb": round(_ram_bytes(osname) / GIB, 1),
        "free_disk_gb": free_disk_gb(mdir),
        "models_dir": str(mdir),
        "gpus": [],
        "apple_silicon": apple,
        "profile": None,
        "notes": [],
    }
    try:
        info["gpus"] = _gpus(osname, apple, cpu)
    except Exception:
        info["gpus"] = []
    if any(g.get("vram_used_gb") for g in info["gpus"]):
        info["ollama_vram_gb"] = _ollama_vram_gb()
    hw = finish(info)
    if apple and hw["gpus"]:
        hw["gpus"][0]["vram_gb"] = hw["ram_gb"]
    return hw


def describe_gpu(hw):
    """Short GPU text for humans."""
    if hw.get("mode") == "unified":
        return "Apple Silicon GPU, %s GB unified memory" % _num(hw.get("ram_gb") or 0)
    gpus = [g for g in hw.get("gpus") or [] if g.get("vendor") != "apple"]
    if hw.get("mode") == "gpu":  # leave out small integrated GPUs that do not count
        gpus = [g for g in gpus if (g.get("vram_gb") or 0) >= MIN_GPU_GB] or gpus
    if not gpus and hw.get("os") == "macos":
        return "not used by Ollama on Intel Macs (runs on CPU)"
    if not gpus:
        return "none found (runs on CPU)"
    return ", ".join("%s %s GB" % (g.get("name"), _num(g.get("vram_gb") or 0)) for g in gpus)


def describe_budget(hw):
    mode = hw.get("mode")
    b = _num(hw.get("budget_gb") or 0)
    if mode == "gpu":
        return "%s GB for the model (GPU memory)" % b
    if mode == "unified":
        return "%s GB for the model (75%% of unified memory)" % b
    return "%s GB for the model (60%% of RAM, runs on CPU)" % b


def os_label(hw):
    names = {"linux": "Linux", "macos": "macOS", "windows": "Windows"}
    base = names.get(hw.get("os"), str(hw.get("os") or "?"))
    ver = hw.get("os_version")
    if hw.get("profile"):
        return "%s, simulated (%s)" % (base, hw["profile"])
    if ver and hw.get("os") == "linux":
        return str(ver)
    if ver and hw.get("os") == "windows":
        return str(ver)
    return ("%s %s" % (base, ver)).strip() if ver else base


def spec_lines(hw):
    """Lines for the specs box: OS, CPU, RAM, GPU + VRAM, free disk, budget."""
    disk = hw.get("free_disk_gb")
    lines = [
        "OS:        %s, %s" % (os_label(hw), hw.get("arch") or "?"),
        "CPU:       %s (%s threads)" % (hw.get("cpu") or "?", hw.get("cores") or "?"),
        "RAM:       %s GB" % _num(hw.get("ram_gb") or 0),
        "GPU:       %s" % describe_gpu(hw),
        "Free disk: %s" % ("%s GB" % _num(disk) if disk is not None else "unknown"),
        "Budget:    %s" % describe_budget(hw),
    ]
    return lines


if __name__ == "__main__":
    print(json.dumps(detect(sys.argv[1] if len(sys.argv) > 1 else None), indent=2))
