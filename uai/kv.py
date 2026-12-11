"""Chat memory (KV cache) per token of context, from the model's real GGUF metadata.

The KV cache grows with the context: every token keeps keys and values for every attention layer.
Its size depends on the architecture, not just the file size:

    bytes per token = sum over attention layers of kv_heads * (key_length + value_length) * 2 (f16)

Hybrid models (Qwen3.5, Qwen3-Next) keep a KV cache only in every Nth layer, and per-layer
head counts of 0 mark layers without one. We read these numbers from, in order:

  1. our cache (~/.uncensored-ai/kv.json), keyed by "<repo>:<QUANT>"
  2. the GGUF header on Hugging Face (an HTTP range read of the first megabytes, online only)
  3. an estimate from the parameter count (16 KB per token per billion parameters), which is
     on the high side for most modern models, so a model that fits by the estimate really fits.
"""

import json
import os
import struct
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from uai import state

EST_KB_PER_TOKEN_PER_B = 16.0
DEFAULT_PARAMS_B = 8.0
FIRST_READ = 1 << 20          # 1 MiB; grows up to MAX_READ when the header is longer
MAX_READ = 32 << 20
HF_RESOLVE = "https://huggingface.co/%s/resolve/main/%s"
TIMEOUT = 15

_cache = None
_lock = threading.Lock()
_failed = set()   # (repo, quant) that could not be read in this run: do not ask again


# ---------------------------------------------------------------- cache

def _cache_path():
    return Path(state.HOME) / "kv.json"


def _load():
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(_cache_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _cache = {}
    return _cache


def _save():
    """Write the cache atomically (temp file + replace), one thread at a time."""
    with _lock:
        try:
            p = _cache_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name("kv.json.%d.%d.tmp" % (os.getpid(), threading.get_ident()))
            tmp.write_text(json.dumps(dict(_cache), indent=1, sort_keys=True), encoding="utf-8")
            os.replace(str(tmp), str(p))
        except OSError:
            pass


def _key(model, quant):
    return "%s:%s" % ((getattr(model, "hf_repo", "") or getattr(model, "name", "")).lower(), quant or "")


def _hit(model, quant):
    # Only the model's own repo: names like "qwen 9b" cover dense and hybrid models alike,
    # so sharing a cost between "family" members could make a dense model look tiny.
    c = _load()
    return c.get(_key(model, quant)) or c.get(_key(model, None))


def reset_cache(data=None):
    """Tests: replace the in-memory cache (None = read the file again)."""
    global _cache
    _cache = data
    _failed.clear()


def failed(model, quant):
    """True if reading this model's header already failed in this run."""
    return (getattr(model, "hf_repo", "").lower(), quant) in _failed


# ---------------------------------------------------------------- GGUF header

class _Short(Exception):
    """The buffer ended before the metadata did."""


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def parse_gguf_metadata(buf):
    """Key/value metadata from the start of a GGUF file. Raises _Short if buf is too short,
    ValueError if it is not GGUF. Big arrays (the tokenizer) are skipped, not kept."""
    if buf[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    pos = [4]

    def take(n):
        if pos[0] + n > len(buf):
            raise _Short()
        out = buf[pos[0]:pos[0] + n]
        pos[0] += n
        return out

    def scalar(t):
        fmt = _SCALAR[t]
        return struct.unpack(fmt, take(struct.calcsize(fmt)))[0]

    def string():
        n = struct.unpack("<Q", take(8))[0]
        return take(n).decode("utf-8", "replace")

    def value(t):
        if t == 8:
            return string()
        if t == 9:
            it = struct.unpack("<I", take(4))[0]
            n = struct.unpack("<Q", take(8))[0]
            if it in _SCALAR and n <= 4096:
                return [scalar(it) for _ in range(n)]
            if it in _SCALAR:  # long numeric array: skip it
                take(struct.calcsize(_SCALAR[it]) * n)
                return None
            for _ in range(n):
                value(it)
            return None
        if t in _SCALAR:
            return scalar(t)
        raise ValueError("unknown GGUF value type %d" % t)

    version = struct.unpack("<I", take(4))[0]
    if version < 2:
        raise ValueError("GGUF version %d is not supported" % version)
    take(8)  # tensor count
    n_kv = struct.unpack("<Q", take(8))[0]
    meta = {}
    for _ in range(n_kv):
        k = string()
        t = struct.unpack("<I", take(4))[0]
        v = value(t)
        if v is not None:
            meta[k] = v
    return meta


def kv_cost(meta):
    """(bytes per token of context, fixed bytes) of f16 KV cache from GGUF metadata, or None.

    Sliding-window layers (Gemma) keep only the last `sliding_window` tokens, so their cost is
    fixed: window * their bytes per token. Full attention layers grow with the context.
    """
    arch = meta.get("general.architecture")
    if not arch:
        return None

    def g(name):
        return meta.get("%s.%s" % (arch, name))

    layers = g("block_count")
    heads = g("attention.head_count")
    kv_heads = g("attention.head_count_kv")
    if kv_heads is None:
        kv_heads = heads
    if not layers or kv_heads is None:
        return None
    layers = int(layers)
    if isinstance(heads, list):
        heads = max(heads) if heads else None
    emb = g("embedding_length")
    head_dim = emb // heads if emb and heads else 128
    k_len = g("attention.key_length") or head_dim
    v_len = g("attention.value_length") or head_dim
    k_swa = g("attention.key_length_swa") or k_len
    v_swa = g("attention.value_length_swa") or v_len

    if isinstance(kv_heads, list):  # per layer; 0 = no KV cache in that layer
        per_layer = [int(h) for h in kv_heads[:layers]]
    else:
        per_layer = [int(kv_heads)] * layers
        every = g("full_attention_interval")
        if every and int(every) > 1:  # hybrid: only every Nth layer has attention
            per_layer = [h if (i + 1) % int(every) == 0 else 0 for i, h in enumerate(per_layer)]

    window = g("attention.sliding_window")
    pattern = g("attention.sliding_window_pattern")
    if window and not isinstance(pattern, list):
        if arch == "gemma3":  # 5 sliding layers, then 1 global
            pattern = [(i + 1) % 6 != 0 for i in range(layers)]
        elif isinstance(pattern, int) and pattern > 1:
            pattern = [(i + 1) % pattern != 0 for i in range(layers)]
        else:
            pattern = None
    full, swa = 0, 0
    for i, h in enumerate(per_layer):
        if window and pattern and i < len(pattern) and pattern[i]:
            swa += h * (k_swa + v_swa) * 2
        else:
            full += h * (k_len + v_len) * 2
    return int(full), int(swa * int(window or 0))


def bytes_per_token(meta):
    """Bytes per token of context of the growing part of the KV cache (see kv_cost), or None."""
    c = kv_cost(meta)
    return c[0] if c else None


def _fetch_header(repo, filename, timeout=TIMEOUT):
    url = HF_RESOLVE % (urllib.parse.quote(repo, safe="/"), urllib.parse.quote(filename))
    size = FIRST_READ
    while size <= MAX_READ:
        req = urllib.request.Request(url, headers={"User-Agent": "uncensored-ai", "Range": "bytes=0-%d" % (size - 1)})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            buf = resp.read(size)
        try:
            return parse_gguf_metadata(buf)
        except _Short:
            if len(buf) < size:  # whole file read and still short: broken
                return None
            size *= 4
    return None


def _file_for(repo, quant):
    """The GGUF file name: the usual "<repo name>.<QUANT>.gguf" if the repo has it, else from the file list."""
    import re
    guess = "%s.%s.gguf" % (re.sub(r"-GGUF$", "", repo.split("/")[-1], flags=re.I), quant)
    try:
        req = urllib.request.Request(HF_RESOLVE % (urllib.parse.quote(repo, safe="/"), urllib.parse.quote(guess)),
                                     headers={"User-Agent": "uncensored-ai", "Range": "bytes=0-3"})
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            if resp.read(4) == b"GGUF":
                return guess
    except (urllib.error.URLError, OSError, ValueError):
        pass
    from uai import phone  # lazy: phone imports a lot
    names = phone.hf_files(repo)
    if not names:
        return None
    return phone.gguf_file_for(quant, names)


# ---------------------------------------------------------------- public

def estimate(model):
    params = getattr(model, "params_b", None) or DEFAULT_PARAMS_B
    return int(EST_KB_PER_TOKEN_PER_B * float(params) * 1024)


def cost(model, quant=None):
    """(bytes per token, fixed bytes): cached real value if we have one, else the estimate. Never goes online."""
    hit = _hit(model, quant)
    if isinstance(hit, list) and len(hit) == 2:
        return int(hit[0]), int(hit[1])
    if isinstance(hit, (int, float)) and hit:
        return int(hit), 0
    return estimate(model), 0


def per_token(model, quant=None):
    return cost(model, quant)[0]


def is_known(model, quant=None):
    return bool(_hit(model, quant))


def lookup(model, quant):
    """Read the real cost from the GGUF header on Hugging Face and cache it.
    Returns (bytes per token, fixed bytes) or None."""
    if is_known(model, quant):
        return cost(model, quant)
    repo = getattr(model, "hf_repo", "")
    if not repo or not quant or failed(model, quant):
        return None
    try:
        fname = _file_for(repo, quant)
        meta = _fetch_header(repo, fname) if fname else None
        c = kv_cost(meta) if meta else None
    except Exception:  # network, a broken header: fall back to the old rule, never crash the pick
        c = None
    if c and (c[0] or c[1]):
        with _lock:
            cache = _load()
            cache[_key(model, quant)] = list(c)
            cache[_key(model, None)] = list(c)  # same architecture for every quant
        _save()
        return c
    _failed.add((repo.lower(), quant))
    return None


def gb_for(model, quant, num_ctx):
    """KV cache in GB for this context length."""
    bpt, fixed = cost(model, quant)
    return (bpt * int(num_ctx) + fixed) / 1e9
