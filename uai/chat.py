"""uai chat: open a chat with my-ai in the terminal (same as `ollama run my-ai`)."""

import subprocess

from uai import modelfile, ollama, ui


def add_arguments(p):
    p.add_argument("model", nargs="?", default=None, help="model to chat with (default: my-ai)")


def cmd(args, hw, models):
    js = ollama.is_json(args)
    model = ollama.as_text(ollama.opt(args, "model", "name")) or modelfile.MY_AI
    if not ollama.installed():
        return ollama.fail(js, "Ollama is not installed. Run uai first.")
    running = ollama.start_server()
    local = ollama.list_local() if running else []
    name = ollama.local_name(model, local)
    if js:
        ui.print_json({"ok": bool(name), "model": model, "found": bool(name),
                       "command": ["ollama", "run", name or model],
                       "app": "Open the Ollama app and pick %s" % model})
        return 0 if name else 1
    if not running:
        ui.err("Ollama is not running and could not be started.")
        return 1
    if not name:
        ui.err("%s is not installed yet. Run uai (or uai install <model>) first." % model)
        return 1
    ui.info("Chatting with %s. Type /bye to leave. You can also open the Ollama app and pick %s."
            % (model, model))
    try:
        return ui.run_interactive([ollama.exe(), "run", name])
    except KeyboardInterrupt:
        return 0
    except (OSError, subprocess.SubprocessError) as e:
        ui.err("Could not start the chat: %s" % e)
        return 1
