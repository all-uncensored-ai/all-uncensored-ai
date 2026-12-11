"""The model list: Model dataclass, tolerant normalize(), loading and lookup.

All knowledge about the RAW site format lives in normalize() and its helpers below
(section "raw format guessing"). When the real schema of
https://0xcodila.com/uncensored-ai/models.json is known, adapt only that section.
"""

import json
import os
import re
from dataclasses import asdict, dataclass, field
from difflib import get_close_matches
from pathlib import Path
from typing import Dict, List, Optional

from uai import state

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLE_NAME = "models.sample.json"


@dataclass
class Model:
    id: str
    name: str
    family: str = ""
    device: str = "computer"          # "computer" | "phone"
    params_b: Optional[float] = None  # billions of parameters
    ugi: Optional[float] = None       # UGI Leaderboard: uncensored score
    natint: Optional[float] = None    # UGI Leaderboard: NatInt (general smarts)
    vision: bool = False
    hf_repo: str = ""                 # "org/repo" on Hugging Face
    quants: Dict[str, float] = field(default_factory=dict)  # {"Q4_K_M": size_gb}
    license: str = ""
    notes: str = ""
    files: Dict[str, str] = field(default_factory=dict)     # {"Q4_K_M": "x.Q4_K_M.gguf"} when known
    tags: List[str] = field(default_factory=list)
    kind: str = "uncensored"          # "uncensored" | "original" (the maker's own model, with its refusals)
    maker: str = ""                   # who made the original model (Google, Alibaba Qwen, ...)
    author: str = ""                  # who uploaded this build (for uncensored ones: who removed the refusals)
    base: str = ""                    # same string on an original and on its uncensored versions
    pair: str = ""                    # on an uncensored model: id of its original in the list
    w10: Optional[float] = None       # UGI Leaderboard: how many of 10 hard questions it answers

    @property
    def original(self):
        return self.kind == "original"

    def ref(self, quant=None):
        """Ollama ref: hf.co/<repo>:<QUANT> (empty string without a repo)."""
        if not self.hf_repo:
            return ""
        return "hf.co/%s:%s" % (self.hf_repo, quant) if quant else "hf.co/%s" % self.hf_repo

    def to_dict(self):
        return asdict(self)


# ====================================================================== refs + quants

# A GGUF quant label inside a file name or tag: Q4_K_M, IQ3_M, Q8_0, Q4_K_XL, BF16, F16 ...
_QUANT_RE = re.compile(r"(?<![A-Za-z0-9])(I?Q[1-8](?:_[A-Za-z0-9]{1,4}){0,3}|BF16|F16|F32)(?![A-Za-z0-9])",
                       re.I)
_REPO_RE = re.compile(r"^[A-Za-z0-9][\w.\-]*/[A-Za-z0-9][\w.\-]*$")


def quant_from_text(text):
    """'alpha-9b.Q4_K_M.gguf' -> 'Q4_K_M'. None if there is no quant label."""
    if not text:
        return None
    base = str(text).replace("\\", "/").rsplit("/", 1)[-1]
    base = re.sub(r"\.gguf$", "", base, flags=re.I)
    base = re.sub(r"-\d{5}-of-\d{5}$", "", base)
    found = _QUANT_RE.findall(base)
    return found[-1].upper() if found else None


def parse_ref(text):
    """Pull (repo, quant) out of what people paste. (None, None) if it is not a repo reference.

    Accepts: "ollama run hf.co/org/repo:Q4_K_M", "ollama pull ...", "hf.co/org/repo:Q4_K_M",
    "huggingface.co/org/repo", "https://huggingface.co/org/repo/blob/main/x.Q4_K_M.gguf", "org/repo".
    """
    s = (text or "").strip().strip("\"'`").strip()
    s = re.sub(r"^ollama\s+(?:run|pull)\s+", "", s, flags=re.I).strip()
    if not s:
        return None, None
    s = s.split()[0]
    m = re.match(r"^(?:https?://)?(?:www\.)?(?:hf\.co|huggingface\.co)/(.+)$", s, re.I)
    path = m.group(1) if m else s
    quant = None
    if ":" in path:
        path, quant = path.split(":", 1)
    parts = [p for p in path.split("?")[0].split("/") if p]
    if len(parts) < 2:
        return None, None
    if not m and len(parts) != 2:
        return None, None
    repo = "%s/%s" % (parts[0], parts[1])
    if not _REPO_RE.match(repo):
        return None, None
    if not quant and len(parts) > 2 and parts[-1].lower().endswith(".gguf"):
        quant = quant_from_text(parts[-1])
    if quant:
        quant = quant.strip().upper() or None
    return repo, quant


# ====================================================================== raw format guessing
#
# normalize(raw) accepts:
#   * a JSON string/bytes, a list of models, or a dict wrapping them under "models",
#     "items", "data", "results", "list" or "entries"
#   * sections "computer"/"phone" (also "desktop", "pc", "mobile", "ios", "android"),
#     at the top level or nested, which set the device of everything inside
#   * a dict keyed by model id: {"alpha-9b": {...}, ...}
# Per model, keys are compared lowercased with non letters/digits removed
# ("NatInt", "nat_int" and "nat-int" all become "natint"). Nested dicts (for example
# "scores": {"ugi": 40}) are flattened one level, both as "scoresugi" and as "ugi".

_CONTAINER_KEYS = {"models", "items", "data", "results", "list", "entries", "rows", "all"}

# Candidate raw keys per field, first match wins (normalized spelling).
K_ID = ("id", "slug", "key", "modelid", "uid")
K_NAME = ("name", "title", "displayname", "label", "modelname", "model")
# The GGUF repo comes first: on the site "hf" is the original (safetensors) model page and
# "gguf" is the repo Ollama can pull from.
K_REPO = ("ggufrepo", "gguf", "hfrepo", "repo", "repoid", "hf", "huggingface", "hfid", "huggingfacerepo",
          "hfurl", "huggingfaceurl", "url", "link", "href")
K_CMD = ("cmd", "command", "ollama", "ollamacmd", "ollamacommand", "ollamarun", "run", "copy",
         "copycommand", "copycmd", "pull", "install")
K_DEVICE = ("device", "platform", "target", "category", "section", "type", "group", "for")
K_PARAMS = ("paramsb", "params", "parameters", "parametersb", "paramcount", "nparams", "billions",
            "sizeb", "b")
K_UGI = ("ugi", "ugiscore", "ugitotal", "ugiavg", "uncensored", "uncensoredscore", "scoresugi",
         "ugileaderboard")
K_NATINT = ("natint", "natintscore", "naturalintelligence", "natintel", "intelligence", "scoresnatint",
            "smarts")
K_VISION = ("vision", "isvision", "hasvision", "multimodal", "vl", "images", "image")
K_TAGS = ("tags", "labels", "badges", "features", "flags", "capabilities", "modalities")
K_QUANTS = ("quants", "qs", "quantsizes", "sizes", "files", "ggufs", "gguffiles", "variants",
            "quantizations", "downloads", "sizesgb")
K_SIZE = ("sizegb", "gb", "size", "filesize", "sizebytes", "bytes", "download", "downloadgb",
          "filesizegb", "sizemb", "mb")
K_QUANT = ("quant", "quantization", "q", "defaultquant", "recommendedquant")
K_LICENSE = ("license", "licence", "lic")
K_NOTES = ("notes", "note", "description", "desc", "summary", "comment", "why", "about")
K_FAMILY = ("family", "base", "basemodel", "series", "modelfamily", "arch", "architecture")

# Inside one quant entry: quant name, size and file name.
K_QENTRY_QUANT = ("quant", "q", "quantization", "type", "name", "label", "tag")
K_QENTRY_FILE = ("file", "filename", "rfilename", "path", "gguf", "url", "download")

_KNOWN_FAMILIES = ("llama", "qwen", "mistral", "mixtral", "gemma", "phi", "deepseek", "command-r",
                   "yi", "glm", "granite", "falcon", "olmo", "nemotron", "hermes", "dolphin",
                   "smollm", "exaone", "internlm", "minicpm", "kimi", "gpt-oss")


def _nk(key):
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def _empty(v):
    return v is None or v == "" or v == [] or v == {} or (isinstance(v, str) and v.strip() in ("-", "?", "n/a", "N/A"))


def _flat(item):
    """Normalized key -> value, with nested dicts flattened one level."""
    flat = {}
    for k, v in item.items():
        flat.setdefault(_nk(k), v)
    for k, v in item.items():
        if isinstance(v, dict) and _nk(k) not in ("quants", "qs", "sizes", "files", "ggufs", "variants"):
            for k2, v2 in v.items():
                flat.setdefault(_nk(k) + _nk(k2), v2)
                flat.setdefault(_nk(k2), v2)
    return flat


def _get(flat, keys):
    for k in keys:
        v = flat.get(k)
        if not _empty(v):
            return v
    return None


def _num(v):
    """Number from 41.5, "41.5", "41.5%", {"score": 41.5}. None if missing."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, dict):
        v = _get({_nk(k): x for k, x in v.items()}, ("score", "value", "total", "avg", "mean"))
        return _num(v)
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:\.\d+)?", str(v).replace(",", "."))
    return float(m.group(0)) if m else None


def _bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "y", "vision", "image", "images")
    return bool(v)


def _str(v):
    if _empty(v):
        return ""
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v if not _empty(x))
    if isinstance(v, dict):
        return _str(_get({_nk(k): x for k, x in v.items()}, ("name", "id", "value", "text")))
    return str(v).strip()


def _tags(v):
    if _empty(v):
        return []
    if isinstance(v, str):
        return [t.strip() for t in re.split(r"[,;|]", v) if t.strip()]
    if isinstance(v, dict):
        return [str(k) for k, on in v.items() if on]
    if isinstance(v, (list, tuple)):
        return [_str(t) for t in v if _str(t)]
    return []


def _device_word(v):
    s = _nk(v) if not isinstance(v, bool) else ""
    if s in ("computer", "computers", "desktop", "pc", "laptop", "mac", "local", "gpu"):
        return "computer"
    if s in ("phone", "phones", "mobile", "ios", "android", "iphone", "smartphone"):
        return "phone"
    return None


def _gb(value, unit_hint=""):
    """Size in GB from a number or string. unit_hint is the raw key name ("size_mb", "bytes"...)."""
    hint = _nk(unit_hint)
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, dict):
        sub = {_nk(k): v for k, v in value.items()}
        for k in K_SIZE:
            if not _empty(sub.get(k)):
                return _gb(sub[k], k)
        return None
    if isinstance(value, str):
        m = re.search(r"(\d+(?:[.,]\d+)?)\s*(tib|tb|gib|gb|g|mib|mb|m|kib|kb|k|bytes|b)?\b", value.strip(), re.I)
        if not m:
            return None
        num = float(m.group(1).replace(",", "."))
        unit = (m.group(2) or "").lower()
        if unit:
            factor = {"tb": 1000, "tib": 1099.5, "gb": 1, "gib": 1.0737, "g": 1, "mb": 1e-3, "mib": 1.0486e-3,
                      "m": 1e-3, "kb": 1e-6, "kib": 1.024e-6, "k": 1e-6, "bytes": 1e-9, "b": 1e-9}[unit]
            return round(num * factor, 2)
        value = num
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if num <= 0:
        return None
    if "byte" in hint:
        return round(num / 1e9, 2)
    if hint.endswith("mb") or hint == "mb":
        return round(num / 1e3, 2)
    if num > 1e6:          # looks like bytes
        return round(num / 1e9, 2)
    if num > 2000:         # looks like MB
        return round(num / 1e3, 2)
    return round(num, 2)


def _parse_quants(value):
    """Quant sizes in any of these shapes -> ({QUANT: gb}, {QUANT: file}).

    {"Q4_K_M": 5.6} | {"Q4_K_M": "5.6 GB"} | {"Q4_K_M": [5.6, 1]} | {"Q4_K_M": {"gb": 5.6, "file": "..."}}
    [{"quant": "Q4_K_M", "size_gb": 5.6, "file": "..."}] | [["Q4_K_M", 5.6]] | ["x.Q4_K_M.gguf"]
    "Q4_K_M: 5.6 GB, Q3_K_M: 4.6 GB"
    """
    sizes, files = {}, {}

    def add(q, size, fname=None):
        q = quant_from_text(q) if q else None
        if not q and fname:
            q = quant_from_text(fname)
        if not q:
            return
        if size is not None and q not in sizes:
            sizes[q] = size
        if fname and q not in files:
            files[q] = str(fname).replace("\\", "/").rsplit("/", 1)[-1]

    def entry(q, v):
        if isinstance(v, dict):
            sub = {_nk(k): x for k, x in v.items()}
            q = q or _str(_get(sub, K_QENTRY_QUANT))
            fname = _get(sub, K_QENTRY_FILE)
            fname = fname if isinstance(fname, str) else None
            add(q, _gb(v), fname)
        elif isinstance(v, (list, tuple)) and v and q and not isinstance(v[0], (list, tuple, dict)):
            # Site shape {"Q4_K_M": [18.7, 1]}: [size_gb, number of files].
            add(q, _gb(v[0]))
        elif isinstance(v, (list, tuple)) and len(v) >= 2 and not q:
            add(str(v[0]), _gb(v[1]), v[2] if len(v) > 2 and isinstance(v[2], str) else None)
        elif isinstance(v, str) and not q and v.lower().endswith(".gguf"):
            add(None, None, v)
        else:
            add(q, _gb(v))

    if isinstance(value, dict):
        for k, v in value.items():
            entry(str(k), v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            entry(None, v)
    elif isinstance(value, str):
        for q, size in re.findall(r"([A-Za-z0-9_]+)\s*[:=]\s*([\d.,]+\s*[A-Za-z]*)", value):
            add(q, _gb(size))
    return sizes, files


def _params(v):
    """9, "9B", "8x7B" (56), "70b", 9000000000 -> billions."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) / 1e9 if v > 1e5 else float(v)
    s = str(v).lower()
    m = re.search(r"(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*b", s)
    if m:
        return float(m.group(1)) * float(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*([bm])?", s)
    if not m:
        return None
    num = float(m.group(1))
    return num / 1000 if m.group(2) == "m" else num


def _params_from_name(text):
    s = str(text or "").lower()
    m = re.search(r"(?<![a-z0-9.])(\d+)x(\d+(?:\.\d+)?)b(?![a-z])", s)
    if m:
        return float(m.group(1)) * float(m.group(2))
    m = re.search(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z])", s)
    if m:
        return float(m.group(1))
    m = re.search(r"(?<![a-z0-9.])(\d+)m(?![a-z])", s)
    return float(m.group(1)) / 1000 if m else None


def _family_from_name(text):
    s = str(text or "").lower()
    for fam in _KNOWN_FAMILIES:
        if fam in s:
            return fam
    tok = re.split(r"[-_ .]", s.split("/")[-1])[0]
    return tok


def _slug(text):
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return s or "model"


def _looks_like_model(d):
    if not isinstance(d, dict):
        return False
    f = {_nk(k): v for k, v in d.items()}
    if any(isinstance(f.get(k), list) for k in _CONTAINER_KEYS):
        return False
    has_name = any(isinstance(f.get(k), str) and f.get(k) for k in K_NAME)
    has_repo = any(isinstance(f.get(k), str) and "/" in f.get(k) for k in K_REPO + K_CMD)
    return has_name or has_repo


def _iter_items(node, hint=None, depth=0):
    """Yield (raw model dict, device hint) from any nesting of lists, sections and wrappers."""
    if depth > 6:
        return
    if isinstance(node, list):
        for el in node:
            if _looks_like_model(el):
                yield el, hint
            elif isinstance(el, (list, dict)):
                for x in _iter_items(el, hint, depth + 1):
                    yield x
        return
    if not isinstance(node, dict):
        return
    if _looks_like_model(node):
        yield node, hint
        return
    for key, value in node.items():
        dev = _device_word(key)
        if dev and isinstance(value, (list, dict)):
            for x in _iter_items(value, dev, depth + 1):
                yield x
        elif _nk(key) in _CONTAINER_KEYS and isinstance(value, (list, dict)):
            for x in _iter_items(value, hint, depth + 1):
                yield x
        elif isinstance(value, dict) and _looks_like_model(value):
            item = dict(value)
            item.setdefault("id", key)     # dict keyed by model id
            yield item, hint
        elif isinstance(value, list) and any(_looks_like_model(v) for v in value):
            for x in _iter_items(value, hint, depth + 1):
                yield x


def _strings(item, depth=0):
    """Every string value in an entry (nested one level), for last-resort guessing."""
    for v in item.values():
        if isinstance(v, str):
            yield v
        elif depth == 0 and isinstance(v, dict):
            for x in _strings(v, 1):
                yield x
        elif depth == 0 and isinstance(v, list):
            for x in v:
                if isinstance(x, str):
                    yield x


def _guess_quant_block(item):
    """Last resort: the dict/list value that parses into the most quant sizes."""
    best = ({}, {})
    for k, v in item.items():
        if _nk(k) in K_TAGS or not isinstance(v, (dict, list)):
            continue
        sizes, files = _parse_quants(v)
        if len(sizes) > len(best[0]):
            best = (sizes, files)
    return best


def _to_model(item, hint):
    """One raw dict -> Model, or None if it has neither a name nor a repo."""
    f = _flat(item)

    # Repo: a repo-ish key, else the Copy command, else the id, else any "hf.co/..." string.
    cmd = _get(f, K_CMD)
    if isinstance(cmd, dict):  # e.g. {"computer": "ollama run hf.co/...", "phone": "..."}
        cmd = next((v for v in cmd.values() if isinstance(v, str) and "/" in v), None)
    cmd_repo, cmd_quant = parse_ref(cmd) if isinstance(cmd, str) else (None, None)
    repo = None
    raw_repo = _get(f, K_REPO)
    if isinstance(raw_repo, str):
        repo = parse_ref(raw_repo)[0] or (raw_repo if _REPO_RE.match(raw_repo) else None)
    repo = repo or cmd_repo
    raw_id = _str(_get(f, K_ID))
    if not repo and "/" in raw_id:
        repo = parse_ref(raw_id)[0]
    if not repo:
        for text in _strings(item):
            if re.search(r"(?:hf\.co|huggingface\.co)/", text, re.I):
                r, q = parse_ref(re.sub(r"^.*?(?=(?:https?://)?(?:www\.)?(?:hf\.co|huggingface\.co)/)", "", text,
                                        flags=re.I))
                if r:
                    repo, cmd_quant = r, cmd_quant or q
                    break

    name = _str(_get(f, K_NAME))
    if not name and repo:
        name = re.sub(r"[-_.]gguf$", "", repo.split("/")[-1], flags=re.I)
    if not name:
        return None

    # Device: explicit field, then booleans like "phone": true, then the section, then computer.
    device = None
    raw_dev = _get(f, K_DEVICE)
    if isinstance(raw_dev, str):
        device = _device_word(raw_dev)
    if device is None:
        for k, when_true in (("phone", "phone"), ("mobile", "phone"), ("computer", "computer"),
                             ("desktop", "computer")):
            if isinstance(f.get(k), bool):
                device = when_true if f[k] else ("computer" if when_true == "phone" else "phone")
                break
    device = device or hint or "computer"

    tags = _tags(_get(f, K_TAGS))
    low_tags = {t.lower() for t in tags}
    vis = _get(f, K_VISION)
    vision = _bool(vis) if vis is not None else False
    vision = vision or bool(low_tags & {"vision", "image", "images", "multimodal", "vl"})

    sizes, files = {}, {}
    raw_q = _get(f, K_QUANTS)
    if raw_q is not None:
        sizes, files = _parse_quants(raw_q)
    if not sizes:
        sizes, files = _guess_quant_block(item)
    if not sizes:
        # One size for one quant: the quant from the Copy command or a "quant" key (else Q4_K_M).
        single = None
        for k in K_SIZE:
            if not _empty(f.get(k)):
                single = _gb(f[k], k)
                break
        q = cmd_quant or quant_from_text(_str(_get(f, K_QUANT))) or "Q4_K_M"
        if single:
            sizes[q] = single

    params = _params(_get(f, K_PARAMS))
    if params is None:
        params = _params_from_name(name) or _params_from_name(repo or "")

    family = _str(_get(f, K_FAMILY)) or _family_from_name(name if name else repo)

    return Model(
        id=raw_id if raw_id and "/" not in raw_id else "",
        name=name,
        family=family.lower(),
        device=device,
        params_b=round(params, 2) if params else None,
        ugi=_num(_get(f, K_UGI)),
        natint=_num(_get(f, K_NATINT)),
        vision=vision,
        hf_repo=repo or "",
        quants=sizes,
        license=_str(_get(f, K_LICENSE)),
        notes=_str(_get(f, K_NOTES)),
        files=files,
        tags=tags,
        kind=_kind(f.get("kind")),
        maker=_str(f.get("maker")),
        author=_str(f.get("author")),
        base=_str(f.get("base")),
        pair=_str(f.get("pair")),
        w10=_num(f.get("w10")),
    )


def _kind(v):
    """'original' for the maker's own model, else 'uncensored' (the default for every older list)."""
    word = _str(v).lower()
    return "original" if word in ("original", "official", "censored", "stock", "base") else "uncensored"


def normalize(raw):
    """Raw site JSON (any shape above) -> list[Model]. Unknown entries are skipped, ids are unique."""
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str):
        raw = json.loads(raw)
    out, seen = [], set()
    for item, hint in _iter_items(raw):
        try:
            m = _to_model(item, hint)
        except Exception:
            continue  # one broken entry must not break the whole list
        if m is None:
            continue
        # The same model may sit in both the computer and the phone list: keep one per device.
        repo_key = (m.device, "repo:" + m.hf_repo.lower()) if m.hf_repo else None
        if repo_key in seen:
            continue
        if not m.id:
            base = re.sub(r"-gguf$", "", _slug(m.hf_repo.split("/")[-1] if m.hf_repo else m.name))
            m.id = base if (m.device, base) not in seen else _slug(m.hf_repo or m.name)
        key = (m.device, m.id.lower())
        if key in seen:
            continue
        seen.add(key)
        if repo_key:
            seen.add(repo_key)
        out.append(m)
    return out


# ====================================================================== loading + lookup

def candidate_files():
    """Where the list is read from, in order: UAI_MODELS (tests), our home, repo data, sample."""
    files = []
    env = os.environ.get("UAI_MODELS")
    if env:
        files.append(Path(env).expanduser())
    files += [Path(state.HOME) / "models.json", DATA_DIR / "models.json", DATA_DIR / SAMPLE_NAME]
    return files


def is_sample(source):
    return bool(source) and Path(str(source)).name == SAMPLE_NAME


def load_models(quiet=False):
    """(models, source path). Falls through broken or empty files. Warns when using sample data."""
    from uai import ui
    for path in candidate_files():
        if not path.is_file():
            continue
        try:
            models = normalize(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            if not quiet:
                ui.warn("Could not read %s (%s). Trying the next list." % (path, e))
            continue
        if not models:
            continue
        if is_sample(path) and not quiet:
            ui.warn("Using sample data (fictitious test models). Run `uai update` to get the real list.")
        models = drop_missing(models, path)
        return models, str(path)
    return [], ""


def missing_repos(list_path):
    """Hugging Face repos the weekly check found deleted (models-status.json next to the list)."""
    status = Path(list_path).with_name("models-status.json")
    try:
        data = json.loads(status.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return set()
    return {str(r).lower() for r in (data.get("missing") or []) if r}


def drop_missing(models, list_path):
    """Skip models whose Hugging Face repo no longer exists. Keeps the list as is if the check is absent."""
    gone = missing_repos(list_path)
    if not gone:
        return models
    return [m for m in models if not (m.hf_repo and m.hf_repo.lower() in gone)]


def _nq(text):
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def _repo_short(m):
    return re.sub(r"[-_.]gguf$", "", (m.hf_repo or "").split("/")[-1], flags=re.I)


def find(query, models):
    """Model for a list id, name, repo or pasted Ollama command. None if not found or ambiguous."""
    q = (query or "").strip().strip("\"'`")
    if not q:
        return None
    repo, _quant = parse_ref(q)
    if repo:
        for m in models:
            if m.hf_repo and m.hf_repo.lower() == repo.lower():
                return m
    ql = q.lower()
    for m in models:
        if ql in (m.id.lower(), m.name.lower(), (m.hf_repo or "").lower()):
            return m
    nq = _nq(q)
    if not nq:
        return None
    for m in models:
        if nq in (_nq(m.id), _nq(m.name), _nq(_repo_short(m)), _nq(m.hf_repo.split("/")[-1] if m.hf_repo else "")):
            return m
    if repo:
        return None  # a repo that is not in the list: the caller may ask Hugging Face
    hits = [m for m in models if nq in _nq(m.name) or nq in _nq(m.id) or nq in _nq(_repo_short(m))]
    return hits[0] if len(hits) == 1 else None


def suggestions(query, models, n=3):
    """Closest names for a query that was not found."""
    names = {m.name.lower(): m.name for m in models}
    names.update({m.id.lower(): m.name for m in models})
    hits = get_close_matches((query or "").lower().strip(), list(names), n=n * 2, cutoff=0.55)
    out = []
    for h in hits:
        if names[h] not in out:
            out.append(names[h])
    nq = _nq(query)
    if nq:
        for m in models:
            if len(out) >= n:
                break
            if nq in _nq(m.name) and m.name not in out:
                out.append(m.name)
    return out[:n]
