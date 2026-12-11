"""Ollama helpers: install, server, pull, HTTP API (urllib) and CLI (subprocess lists).

State keys written here (in HOME/state.json via uai.state):
  ollama_installed_by_us: bool      set only when we ran the official installer
  ollama_install_method:  str       "brew" | "script" | "winget" | "setup"
  pulled:                 [ref]     model refs that `uai` downloaded
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from uai import state, ui

DEFAULT_HOST = "http://127.0.0.1:11434"
LINUX_MAC_SCRIPT = "https://ollama.com/install.sh"
WINDOWS_SETUP = "https://ollama.com/download/OllamaSetup.exe"
DOWNLOAD_PAGE = "https://ollama.com/download"
BREW_CASK = "ollama-app"          # Homebrew renamed the "ollama" cask to "ollama-app"
WINGET_ID = "Ollama.Ollama"
LARGE_DOWNLOAD_GB = 20.0
LARGE_OK_ENV = "UAI_ALLOW_LARGE_DOWNLOAD"  # set to 1 only after the person said yes
SPEED_PROMPT = "Explain in 3 sentences how a car engine works"
SPEED_MAX_TOKENS = 256
ANSWER_MAX_TOKENS = 1024
LAUNCH_MIN_VERSION = (0, 15, 0)

_LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}


# ---------------------------------------------------------------- host + http

def base_url():
    """Ollama base URL from OLLAMA_HOST (same rules as the Ollama client), default 127.0.0.1:11434."""
    raw = (os.environ.get("OLLAMA_HOST") or "").strip()
    if not raw:
        return DEFAULT_HOST
    default_port = "11434"
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        scheme = scheme.lower() or "http"
        if scheme == "https":
            default_port = "443"
        elif scheme == "http":
            default_port = "80"
    else:
        scheme, rest = "http", raw
    hostport, _, path = rest.partition("/")
    host, port = hostport, ""
    if hostport.startswith("["):
        end = hostport.find("]")
        host = hostport[: end + 1]
        port = hostport[end + 2:] if hostport[end + 1: end + 2] == ":" else ""
    elif hostport.count(":") == 1:
        host, port = hostport.split(":", 1)
    if not port:
        port = default_port
    if host in ("", "0.0.0.0", "[::]", "::"):
        host = "127.0.0.1"
    elif ":" in host and not host.startswith("["):
        host = "[%s]" % host
    url = "%s://%s:%s" % (scheme, host, port)
    if path:
        url += "/" + path.strip("/")
    return url


def _is_loopback(url):
    host = urllib.parse.urlparse(url).hostname or ""
    return host in _LOOPBACK or host.startswith("127.")


def _opener(url):
    if _is_loopback(url):
        # never send local Ollama traffic through an HTTP proxy
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


class OllamaError(RuntimeError):
    pass


def _request(path, payload=None, timeout=30, method=None):
    """Call the Ollama HTTP API and return parsed JSON. Raises OllamaError."""
    url = base_url().rstrip("/") + path
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method=method or ("POST" if data is not None else "GET"))
    try:
        with _opener(url).open(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode("utf-8", "replace")).get("error") or str(e)
        except Exception:
            msg = str(e)
        raise OllamaError(msg)
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise OllamaError("cannot reach Ollama at %s (%s)" % (base_url(), getattr(e, "reason", e)))
    if not body.strip():
        return {}
    try:
        return json.loads(body)
    except ValueError:
        # a streamed reply: keep the last JSON line
        last = {}
        for line in body.splitlines():
            line = line.strip()
            if line:
                try:
                    last = json.loads(line)
                except ValueError:
                    pass
        return last


# ---------------------------------------------------------------- binary + version

def _known_paths():
    system = platform.system()
    if system == "Darwin":
        return ["/Applications/Ollama.app/Contents/Resources/ollama", "/usr/local/bin/ollama",
                "/opt/homebrew/bin/ollama"]
    if system == "Windows":
        local = os.environ.get("LOCALAPPDATA") or os.path.expanduser(r"~\AppData\Local")
        return [os.path.join(local, "Programs", "Ollama", "ollama.exe")]
    return ["/usr/local/bin/ollama", "/usr/bin/ollama", "/bin/ollama"]


def exe():
    """Path of the ollama binary or None."""
    found = shutil.which("ollama")
    if found:
        return found
    for p in _known_paths():
        if os.path.isfile(p):
            return p
    return None


def installed():
    return exe() is not None


def parse_version(text):
    """'ollama version is 0.15.2' -> (0, 15, 2). None if no version found."""
    if not text:
        return None
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", str(text))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def version_at_least(v, minimum=LAUNCH_MIN_VERSION):
    pv = parse_version(v) if not isinstance(v, tuple) else v
    if pv is None:
        return False
    return tuple(pv) >= tuple(minimum)


def version():
    """Ollama version string like '0.15.2', or None."""
    try:
        v = _request("/api/version", timeout=3).get("version")
        if v:
            return str(v)
    except OllamaError:
        pass
    path = exe()
    if not path:
        return None
    try:
        out = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    text = (out.stdout or "") + "\n" + (out.stderr or "")
    # prefer the "client version is X" line when the server is down
    m = re.search(r"client version is\s+(\S+)", text) or re.search(r"version is\s+(\S+)", text)
    if m and parse_version(m.group(1)):
        return m.group(1)
    pv = parse_version(text)
    return "%d.%d.%d" % pv if pv else None


def update_hint():
    """How to update Ollama on this OS (official ways only)."""
    system = platform.system()
    if system == "Linux":
        return "Run the official installer again: curl -fsSL %s | sh" % LINUX_MAC_SCRIPT
    if system == "Darwin":
        if shutil.which("brew") and _brew_has_cask():
            return "Run: brew upgrade --cask %s  (or open the Ollama app and use its update)" % BREW_CASK
        return "Open the Ollama app and install its update, or download it again from %s" % DOWNLOAD_PAGE
    if system == "Windows":
        if shutil.which("winget"):
            return "Run: winget upgrade --id %s -e  (or download %s)" % (WINGET_ID, WINDOWS_SETUP)
        return "Download and run %s" % WINDOWS_SETUP
    return "See %s" % DOWNLOAD_PAGE


def _brew_has_cask():
    try:
        r = subprocess.run(["brew", "list", "--cask", BREW_CASK], capture_output=True, timeout=30)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# ---------------------------------------------------------------- state helpers

def _load_state():
    try:
        return state.load() or {}
    except Exception:
        return {}


def _update_state(fn):
    st = _load_state()
    fn(st)
    state.save(st)
    return st


def _record_pulled(ref):
    def f(st):
        pulled = list(st.get("pulled") or [])
        if ref not in pulled:
            pulled.append(ref)
        st["pulled"] = pulled
    _update_state(f)


# ---------------------------------------------------------------- install

def install_plan():
    """(method, human description, argv or None) for the official install on this OS."""
    system = platform.system()
    if system == "Linux":
        return ("script", "the official script from %s" % LINUX_MAC_SCRIPT, None)
    if system == "Darwin":
        if shutil.which("brew"):
            return ("brew", "Homebrew: brew install --cask %s" % BREW_CASK,
                    ["brew", "install", "--cask", BREW_CASK])
        return ("script", "the official script from %s (installs Ollama.app in /Applications)"
                % LINUX_MAC_SCRIPT, None)
    if system == "Windows":
        if shutil.which("winget"):
            return ("winget", "winget: winget install --id %s -e" % WINGET_ID,
                    ["winget", "install", "--id", WINGET_ID, "-e", "--source", "winget",
                     "--accept-package-agreements", "--accept-source-agreements"])
        return ("setup", "the official installer %s" % WINDOWS_SETUP, None)
    return (None, "no automatic method for %s" % system, None)


def _download(url, dest, timeout=120):
    req = urllib.request.Request(url, headers={"User-Agent": "uncensored-ai"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as f:
        shutil.copyfileobj(resp, f)
    return dest


def _run(argv):
    try:
        return subprocess.call(argv)
    except (OSError, subprocess.SubprocessError) as e:
        ui.err("Could not run %s: %s" % (argv[0], e))
        return 1


def ensure_installed(assume_yes=False):
    """Install Ollama with the official method for this OS, after asking. True if installed."""
    if installed():
        return True
    method, desc, argv = install_plan()
    if method is None:
        ui.err("Ollama is not installed and this system has no automatic install. Get it at %s"
               % DOWNLOAD_PAGE)
        return False
    ui.info("Ollama is not installed. It runs the AI model on your computer.")
    if not ui.ask_yes_no("Install Ollama now with %s?" % desc, default=True, assume_yes=assume_yes):
        ui.warn("Skipped. Install it yourself from %s and run uai again." % DOWNLOAD_PAGE)
        return False
    code = 1
    tmpdir = tempfile.mkdtemp(prefix="uai-ollama-")
    try:
        if method == "script":
            script = _download(LINUX_MAC_SCRIPT, os.path.join(tmpdir, "install.sh"))
            code = _run(["sh", script])
        elif method == "setup":
            setup = _download(WINDOWS_SETUP, os.path.join(tmpdir, "OllamaSetup.exe"), timeout=600)
            ui.info("The Ollama installer window opens now. Finish it, then come back here.")
            code = _run([setup])
        else:
            code = _run(argv)
    except (OSError, urllib.error.URLError) as e:
        ui.err("Download of the Ollama installer failed: %s" % e)
        code = 1
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    if code != 0 and not installed():
        ui.err("The Ollama install did not finish. Install it from %s and run uai again." % DOWNLOAD_PAGE)
        return False
    # Windows: winget/setup may need a moment before the binary shows up
    for _ in range(30):
        if installed():
            break
        time.sleep(1)
    if not installed():
        ui.warn("Ollama was installed but is not on PATH yet. Open a new terminal and run uai again.")
        return False

    def f(st):
        st["ollama_installed_by_us"] = True
        st["ollama_install_method"] = method
    _update_state(f)
    ui.ok("Ollama is installed.")
    return True


# ---------------------------------------------------------------- server

def server_up():
    try:
        _request("/api/version", timeout=2)
        return True
    except OllamaError:
        return False


APP_WAIT_S = 20


def _wait_up(seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if server_up():
            return True
        time.sleep(0.5)
    return server_up()


def _spawn_serve(path, system):
    """Run `ollama serve` in the background, its output in HOME/ollama-serve.log."""
    home = Path(state.HOME)
    home.mkdir(parents=True, exist_ok=True)
    log = open(str(home / "ollama-serve.log"), "ab")
    kwargs = {"stdout": log, "stderr": log, "stdin": subprocess.DEVNULL}
    if system == "Windows":
        kwargs["creationflags"] = 0x00000008 | 0x00000200  # DETACHED_PROCESS | NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([path, "serve"], **kwargs)


def start_server(wait_s=30):
    """Start Ollama if it is not running (app on macOS/Windows, `ollama serve` otherwise).

    On macOS the app may open without starting its server (for example on its first
    launch, or with no logged-in desktop), so after APP_WAIT_S it falls back to `ollama serve`.
    """
    if server_up():
        return True
    path = exe()
    if not path:
        return False
    system = platform.system()
    try:
        if system == "Darwin" and os.path.isdir("/Applications/Ollama.app"):
            if subprocess.call(["open", "-a", "Ollama"]) == 0 and _wait_up(min(APP_WAIT_S, wait_s)):
                return True
        _spawn_serve(path, system)
    except (OSError, subprocess.SubprocessError) as e:
        ui.err("Could not start Ollama: %s" % e)
        return False
    return _wait_up(wait_s)


# ---------------------------------------------------------------- models

def ref_for(hf_repo, quant):
    return "hf.co/%s:%s" % (hf_repo, quant)


def _norm_name(name):
    n = (name or "").strip().lower()
    if n.startswith("https://"):
        n = n[len("https://"):]
    if n.startswith("huggingface.co/"):
        n = "hf.co/" + n[len("huggingface.co/"):]
    if ":" not in n.rsplit("/", 1)[-1]:
        n += ":latest"
    return n


def same_model(a, b):
    return _norm_name(a) == _norm_name(b)


def list_local():
    """Names of models in the local Ollama (e.g. ['my-ai:latest', 'hf.co/org/repo:Q4_K_M'])."""
    try:
        data = _request("/api/tags", timeout=10)
        return [m.get("name") or m.get("model") for m in data.get("models", []) if m.get("name") or m.get("model")]
    except OllamaError:
        pass
    path = exe()
    if not path:
        return []
    try:
        out = subprocess.run([path, "list"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    names = []
    for line in (out.stdout or "").splitlines()[1:]:
        parts = line.split()
        if parts:
            names.append(parts[0])
    return names


def has_local(name, local=None):
    local = list_local() if local is None else local
    return any(same_model(name, n) for n in local)


def local_name(name, local=None):
    """The exact local name matching `name`, or None."""
    local = list_local() if local is None else local
    for n in local:
        if same_model(name, n):
            return n
    return None


def local_refs_for_repo(hf_repo, local=None):
    local = list_local() if local is None else local
    prefix = ("hf.co/%s:" % hf_repo).lower()
    return [n for n in local if n.lower().startswith(prefix)]


def _large_ok_from_env():
    return (os.environ.get(LARGE_OK_ENV) or "").strip().lower() in ("1", "yes", "true")


def pull(ref, size_gb=None, assume_yes=False):
    """`ollama pull <ref>`. Always asks before a single download over 20 GB (or of unknown size),
    even with --yes. Env UAI_ALLOW_LARGE_DOWNLOAD=1 means the person already said yes (agent flow)."""
    path = exe()
    if not path:
        ui.err("Ollama is not installed.")
        return False
    if not _large_ok_from_env() and (size_gb is None or float(size_gb) > LARGE_DOWNLOAD_GB):
        if size_gb is None:
            q = "The size of %s is unknown, so it may be over %d GB. Download it?" % (ref, int(LARGE_DOWNLOAD_GB))
        else:
            q = "This download is %.1f GB (over %d GB). Download it?" % (float(size_gb), int(LARGE_DOWNLOAD_GB))
        if not ui.ask_yes_no(q, default=False, assume_yes=False):
            ui.warn("Download skipped. Nothing was changed.")
            return False
    if not start_server():
        ui.err("Ollama is not running and could not be started.")
        return False
    ui.info("Downloading %s%s" % (ref, (" (%.1f GB)" % float(size_gb)) if size_gb else ""))
    try:
        # progress goes to stderr so `--json` stdout stays clean
        code = subprocess.call([path, "pull", ref], stdout=_stderr_target())
    except (OSError, subprocess.SubprocessError) as e:
        ui.err("ollama pull failed: %s" % e)
        return False
    if code != 0:
        ui.err("ollama pull %s failed (exit %s)." % (ref, code))
        return False
    _record_pulled(ref)
    return True


def _stderr_target():
    try:
        sys.stderr.fileno()
        return sys.stderr
    except (AttributeError, OSError, ValueError):
        return None


def response_text(resp):
    if not isinstance(resp, dict):
        return ""
    if "message" in resp and isinstance(resp["message"], dict):
        return resp["message"].get("content") or ""
    return resp.get("response") or ""


def tokens_per_second(resp):
    try:
        count = float(resp.get("eval_count") or 0)
        dur = float(resp.get("eval_duration") or 0)
    except (TypeError, ValueError, AttributeError):
        return 0.0
    if count <= 0 or dur <= 0:
        return 0.0
    return count / (dur / 1e9)


def _body(base, think, num_predict):
    body = dict(base, stream=False)
    if think is not None:
        body["think"] = think
    if num_predict:
        body["options"] = {"num_predict": num_predict}
    return body


def _post_llm(path, body, timeout):
    """POST with a retry without "think" for models that reject the flag."""
    try:
        return _request(path, body, timeout=timeout)
    except OllamaError as e:
        if "think" in body and "think" in str(e).lower():
            body = {k: v for k, v in body.items() if k != "think"}
            try:
                return _request(path, body, timeout=timeout)
            except OllamaError as e2:
                return {"error": str(e2)}
        return {"error": str(e)}


def generate(model, prompt, timeout=600, think=None, num_predict=None):
    """POST /api/generate (stream false). On failure returns {'error': msg}.

    think=False turns off the thinking phase of reasoning models (Qwen3.5 can think for minutes
    on a one-line question); num_predict caps the answer length.
    """
    return _post_llm("/api/generate", _body({"model": model, "prompt": prompt}, think, num_predict), timeout)


def chat(model, messages, timeout=600, think=None, num_predict=None):
    """POST /api/chat (stream false). On failure returns {'error': msg}."""
    return _post_llm("/api/chat", _body({"model": model, "messages": messages}, think, num_predict), timeout)


def show(model, timeout=15):
    try:
        return _request("/api/show", {"model": model}, timeout=timeout)
    except OllamaError:
        return {}


def speed_test(model, prompt=SPEED_PROMPT, timeout=600):
    """Tokens per second from eval_count / eval_duration. 0.0 if it failed."""
    resp = generate(model, prompt, timeout=timeout, think=False, num_predict=SPEED_MAX_TOKENS)
    if resp.get("error"):
        ui.warn("Speed test failed: %s" % resp["error"])
        return 0.0
    return round(tokens_per_second(resp), 1)


def remove_model(name):
    """Remove one model by exact name. Uses `ollama rm`, falls back to DELETE /api/delete."""
    path = exe()
    if path:
        try:
            r = subprocess.run([path, "rm", name], capture_output=True, text=True, timeout=120)
            if r.returncode == 0:
                return True
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        _request("/api/delete", {"model": name}, timeout=60, method="DELETE")
        return True
    except OllamaError:
        return False


def uninstall_plan(method):
    """(argv or None, instructions) to uninstall Ollama the way we installed it."""
    if method == "brew":
        return (["brew", "uninstall", "--cask", BREW_CASK], "brew uninstall --cask %s" % BREW_CASK)
    if method == "winget":
        return (["winget", "uninstall", "--id", WINGET_ID, "-e"], "winget uninstall --id %s -e" % WINGET_ID)
    if method == "setup":
        return (None, "Windows Settings > Apps > Installed apps > Ollama > Uninstall")
    system = platform.system()
    if system == "Darwin":
        return (None, "Follow the official steps: https://docs.ollama.com/macos#uninstall")
    return (None, "Follow the official steps: https://docs.ollama.com/linux#uninstall")


# ---------------------------------------------------------------- helpers for feature commands

def opt(args, *names, default=None):
    """First non-None attribute of argparse args among `names` (tolerates other CLI naming)."""
    for n in names:
        v = getattr(args, n, None)
        if v is not None and v != []:
            return v
    return default


def as_text(v):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        v = " ".join(str(x) for x in v)
    v = str(v).strip()
    return v or None


def is_json(args):
    return bool(getattr(args, "json", False))


def is_yes(args):
    return bool(getattr(args, "yes", False))


def mattr(model, name, default=None):
    """Attribute of a Model (or dict) without assuming the exact class."""
    if model is None:
        return default
    if isinstance(model, dict):
        return model.get(name, default)
    return getattr(model, name, default)


def fail(js, msg, code=1, **extra):
    """Report an error as JSON (with --json) or as a red line, and return the exit code."""
    if js:
        out = {"ok": False, "error": msg}
        out.update(extra)
        ui.print_json(out)
    else:
        ui.err(msg)
    return code
