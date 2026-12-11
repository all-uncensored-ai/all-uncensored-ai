"""Terminal output: colors, boxes, tables, prompts and JSON.

Colors respect NO_COLOR and are off when the output is not a terminal.
JSON mode (set_json_mode(True)) sends every human message to stderr, so stdout
carries only the JSON printed by print_json().
"""

import contextlib
import json
import os
import re
import shutil
import sys
import textwrap
import webbrowser

_JSON = False
_WIN_VT_DONE = False
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

_CODES = {
    "bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
    "blue": "34", "magenta": "35", "cyan": "36",
}


# ---------------------------------------------------------------- modes + streams

def set_json_mode(on):
    """In JSON mode human text goes to stderr and colors are off."""
    global _JSON
    _JSON = bool(on)


def json_mode():
    return _JSON


def _out():
    return sys.stderr if _JSON else sys.stdout


def _enable_windows_vt():
    global _WIN_VT_DONE
    if os.name == "nt" and not _WIN_VT_DONE:
        _WIN_VT_DONE = True
        try:
            os.system("")  # turns on ANSI escape handling in the Windows console
        except Exception:
            pass


def color_enabled(stream=None):
    stream = stream or _out()
    if _JSON or os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        return False
    try:
        if not stream.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    _enable_windows_vt()
    return True


def style(text, *names, stream=None):
    """Wrap text in ANSI codes (no-op when colors are off)."""
    if not names or not color_enabled(stream):
        return str(text)
    codes = ";".join(_CODES[n] for n in names if n in _CODES)
    return "\x1b[%sm%s\x1b[0m" % (codes, text) if codes else str(text)


def bold(text):
    return style(text, "bold")


def dim(text):
    return style(text, "dim")


def visible_len(text):
    return len(_ANSI_RE.sub("", str(text)))


def term_width(default=100):
    try:
        return max(40, shutil.get_terminal_size((default, 24)).columns)
    except (OSError, ValueError):
        return default


def _unicode_ok(stream):
    enc = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
    return enc.startswith("utf")


def _write(text, stream=None, end="\n"):
    stream = stream or _out()
    data = str(text) + end
    try:
        stream.write(data)
    except UnicodeEncodeError:
        enc = getattr(stream, "encoding", None) or "ascii"
        stream.write(data.encode(enc, "replace").decode(enc, "replace"))
    try:
        stream.flush()
    except (OSError, ValueError):
        pass


# ---------------------------------------------------------------- messages

def info(msg):
    _write(msg)


def ok(msg):
    _write(style("OK ", "green", "bold") + str(msg))


def warn(msg):
    _write(style("Note: ", "yellow", "bold", stream=sys.stderr) + str(msg), sys.stderr)


def err(msg):
    _write(style("Error: ", "red", "bold", stream=sys.stderr) + str(msg), sys.stderr)


def blank():
    _write("")


def footer():
    from uai import FOLLOW, SITE_URL
    _write(dim("%s  |  %s" % (FOLLOW, SITE_URL)))


# ---------------------------------------------------------------- prompts

def _readline(prompt):
    stream = _out()
    _write(prompt, stream, end="")
    line = sys.stdin.readline()
    if not line:
        _write("", stream)
        raise EOFError
    line = line.rstrip("\r\n")
    try:
        piped = not sys.stdin.isatty()
    except (AttributeError, ValueError):
        piped = True
    if piped:
        _write(line, stream)  # echo piped answers so the log reads like a conversation
    return line


def ask(prompt):
    """Ask for a line of text. Returns "" when there is no input (EOF)."""
    try:
        return _readline(prompt).strip()
    except EOFError:
        return ""


def ask_yes_no(question, default=True, assume_yes=False):
    """Yes/no question. --yes answers yes. No input at all (EOF) counts as no."""
    hint = "Y/n" if default else "y/N"
    if assume_yes:
        _write("%s [%s] %s" % (question, hint, dim("yes (--yes)")))
        return True
    while True:
        try:
            ans = _readline("%s [%s] " % (question, hint)).strip().lower()
        except EOFError:
            return False
        if not ans:
            return default
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        _write("Please type y or n.")


# ---------------------------------------------------------------- layout

def _wrap_line(line, width):
    """Wrap one line. 'Label:   value' lines keep the value column on wrap."""
    line = str(line)
    if visible_len(line) <= width or "\x1b[" in line:
        return [line]
    m = re.match(r"^(\s*[A-Za-z][\w /.-]{0,18}:\s+)\S", line)
    indent = " " * len(m.group(1)) if m else re.match(r"^\s*", line).group(0) + "  "
    return textwrap.wrap(line, width=width, subsequent_indent=indent,
                         break_long_words=True, break_on_hyphens=False) or [""]


def box(title, lines):
    """A framed block with a title. Long lines wrap inside the frame."""
    stream = _out()
    uni = _unicode_ok(stream)
    h, v, tl, tr, bl, br = (u"\u2500", u"\u2502", u"\u250c", u"\u2510", u"\u2514", u"\u2518") if uni \
        else ("-", "|", "+", "+", "+", "+")
    max_inner = max(20, term_width() - 4)
    wrapped = []
    for ln in lines:
        wrapped.extend(_wrap_line(ln, max_inner))
    inner = max([visible_len(title) + 2] + [visible_len(x) for x in wrapped])
    inner = min(inner, max_inner)
    t = " %s " % title
    _write(tl + h + style(t, "bold", stream=stream) + h * max(0, inner - visible_len(t) + 1) + tr, stream)
    for ln in wrapped:
        pad = max(0, inner - visible_len(ln))
        _write("%s %s%s %s" % (v, ln, " " * pad, v), stream)
    _write(bl + h * (inner + 2) + br, stream)


def _cell(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return ("%.1f" % value).rstrip("0").rstrip(".") if value != int(value) else "%d" % value
    return str(value)


def table(rows, headers, keep=()):
    """Print rows as aligned columns. The widest column shrinks to fit the terminal,
    except the columns in keep (indexes), which are never cut (ids people copy)."""
    stream = _out()
    data = [[_cell(c) for c in r] for r in rows]
    heads = [str(h) for h in headers]
    ncol = len(heads)
    widths = [visible_len(h) for h in heads]
    for r in data:
        for i in range(min(ncol, len(r))):
            widths[i] = max(widths[i], visible_len(r[i]))
    avail = term_width() - 2 * (ncol - 1)
    while sum(widths) > avail:
        cut = [j for j in range(ncol) if j not in keep]
        if not cut:
            break
        i = max(cut, key=lambda j: widths[j])
        if widths[i] <= 8:
            break
        widths[i] -= 1

    def is_num(c):
        return re.match(r"^-?[\d.]+$", _ANSI_RE.sub("", c)) is not None

    # A column is numeric when every filled cell is a number: right-align it (also its "-").
    numeric = [bool(data) and all(is_num(r[i]) or r[i] == "-" for r in data if i < len(r))
               and any(i < len(r) and is_num(r[i]) for r in data) for i in range(ncol)]

    def fmt(cells, head=False):
        out = []
        for i in range(ncol):
            c = cells[i] if i < len(cells) else ""
            if visible_len(c) > widths[i]:
                c = _ANSI_RE.sub("", c)[: max(1, widths[i] - 3)] + "..."
            pad = " " * (widths[i] - visible_len(c))
            cell = pad + c if (numeric[i] and not head) else c + pad
            out.append(style(cell, "bold", stream=stream) if head else cell)
        return "  ".join(out).rstrip()

    _write(fmt(heads, head=True), stream)
    _write("  ".join("-" * w for w in widths), stream)
    for r in data:
        _write(fmt(r), stream)


# ---------------------------------------------------------------- json + browser

def _json_default(obj):
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "__dataclass_fields__"):
        import dataclasses
        return dataclasses.asdict(obj)
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


def print_json(obj):
    """Machine output: JSON on stdout only."""
    _write(json.dumps(obj, indent=2, default=_json_default), sys.stdout)


@contextlib.contextmanager
def stdout_to_stderr(enabled=True):
    """Send everything printed to stdout (also by child processes) to stderr for a while.

    Used in --json mode around steps that may print progress, so stdout stays clean JSON.
    """
    if not enabled:
        yield
        return
    saved = None
    try:
        sys.stdout.flush()
        saved = os.dup(1)
        os.dup2(2, 1)
    except (OSError, ValueError, AttributeError):
        saved = None
    try:
        with contextlib.redirect_stdout(sys.stderr):
            yield
    finally:
        if saved is not None:
            try:
                sys.stderr.flush()
                os.dup2(saved, 1)
            finally:
                os.close(saved)


def run_interactive(argv):
    """Run a program that owns the terminal (ollama run, ollama launch) and return its exit code.

    On macOS and Linux Ctrl+C sends SIGINT to us and to the child. `ollama run` uses Ctrl+C to stop
    the current answer and keeps the chat open, but Python would raise KeyboardInterrupt and
    subprocess.call() would kill the child. So while it runs we catch SIGINT and do nothing. A Python
    handler (unlike SIG_IGN) is reset in the child, so the child still gets Ctrl+C normally.
    """
    import signal
    import subprocess
    try:
        old = signal.signal(signal.SIGINT, lambda signum, frame: None)
    except (ValueError, OSError, AttributeError):  # not the main thread
        old = None
    try:
        return subprocess.call(argv)
    finally:
        if old is not None:
            signal.signal(signal.SIGINT, old)


def open_url(url):
    """Try to open a link in the browser. Never fails, never opens a text browser over the terminal."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    if os.environ.get("SSH_CONNECTION") and not sys.platform.startswith(("win", "darwin")):
        return False
    try:
        return bool(webbrowser.open(url, new=2))
    except Exception:
        return False
