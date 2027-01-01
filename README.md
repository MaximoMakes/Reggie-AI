# Reggie Suite

**v1.6.0-preview.1** · [Release notes](RELEASE.md) · [Foundry manual](foundry/Manual.md) · [Offline PDF](foundry/web/manual.pdf)

Reggie runs locally. Choose a tool based on what you want to do.

| Tool | Start here | What you need |
| --- | --- | --- |
| Reggie Chat | `python suite.py chat` | An imported FG3 or FG4 language model |
| Reggie Foundry | `python suite.py foundry` | The Python environment below. Model lab includes Reader and Writer demos |
| Reggie Study | `python suite.py study` | Python only |
| Reggie on EC2 | [Single-GPU quick start](aws/README.md) | Your own Midget or Manz checkpoint and training data |
| Foundry 1.5 on Fedora Asahi | [Install for ARM64](foundry-asahi/README.md) | ARM64 Fedora Linux |
| Classic Reggie | [Build the original C chatbot](reggie/README.md) | A C11 compiler |

## Start on Windows

Download the source ZIP and extract it into a new folder. Open PowerShell there. Use a 64-bit Python installation with SQLite FTS5, preferably Python 3.11 or 3.12.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r foundry/requirements-cpu.txt
.\.venv\Scripts\python.exe suite.py foundry
~~~

After setup, double-click **Reggie Foundry.cmd** or **Reggie Chat.cmd**. Each starts a local browser app. Leave its terminal open while using it and press Ctrl+C there to stop the server. To print the local address without opening a tab, append `--no-browser` to the Python command.

On Linux, create the environment with `python3 -m venv .venv`, activate with `source .venv/bin/activate` and run `python -m pip install -r foundry/requirements-cpu.txt`. The separate [Asahi installer](foundry-asahi/README.md) is available for Apple silicon running Fedora.

## First conversation

1. Open **Foundry → Model library → Chat models**. Enter the full local path of your own compatible `.reggie` file. Choose **Verify and import**. Foundry keeps a private copy.
2. Choose **Set default** if you have several models. Open **Reggie Chat**. An already open Chat window can refresh the list.
3. Wait for **Ready**, type a question and press Enter. Use Shift+Enter for a new line. No notes or document uploads are required.

The source download has no generative weights. Without a compatible model you can still use **Model lab** in Foundry, try Study, or build [classic Reggie](reggie/README.md). Reader and Writer specialists stay in Model lab. Chat history and imported models live under `~/.reggie-suite/foundry` by default. Set `FOUNDRY_HOME` before starting both apps to use a different project.

## Try Study offline

Study works without a virtual environment. Double-click **Reggie Study.cmd** or use any of these commands from the extracted folder.

~~~sh
python suite.py study solve "sqrt(x+1)=3"
python suite.py study quadratic "x^2=9" "x=3"
python suite.py study motion "initial velocity=0 m/s; final velocity=12 m/s; displacement=36 m. Find elapsed time."
python suite.py study derivatives
python suite.py study energy
python suite.py study compile "Hi"
python suite.py study run "++++++++[>++++++++<-]>+."
~~~

Run `python suite.py study` for interactive mode. Use `help` for examples and `quit` to exit. These exercises use exact rules and a bounded interpreter, separate from Chat.

## Verify or rebuild

Run `python test_suite.py` on the unmodified ZIP contents. If you use Git on Windows, clone with `git clone -c core.autocrlf=false https://github.com/MaximoMakes/Reggie-AI.git` to preserve exact file checksums. From the installed environment, run `python aws/test_preview.py` for the offline EC2 tests. From the `foundry` directory, run the desktop checks with the same environment.

~~~sh
python -m unittest test_foundry test_chat_boundary test_conversation test_conversation_extras test_15 test_reader test_runner
~~~

The browser bundles are already built. To edit the React UI, run `npm ci` and `npm run build` in `foundry/frontend`. The optional Windows host source is in [foundry/desktop](foundry/desktop). See [third-party notices](foundry/THIRD-PARTY-NOTICES.txt).

## Previous releases

[Super Interim v2.0.1-beta](https://github.com/MaximoMakes/Reggie-AI/releases/tag/beta) remains available separately.
