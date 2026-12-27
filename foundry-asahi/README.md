# Reggie Foundry 1.5 for Fedora Asahi

Run the local web interface and training studio on a little-endian ARM64 Linux system. Inference and training use the CPU. The installer can compile NEON kernels for Reader and compressed FG3 inference. The Mac's GPU and Neural Engine are unused.

## Install

From the repository root, run the following commands as your regular user. The first line installs Fedora packages for the preferred Python environment and optional C++ build. You can skip it if Python 3.11 through 3.14 with venv, ensurepip and SQLite FTS5 is already installed. First setup needs an internet connection for Python wheels. The private environment downloads the CPU build from PyTorch’s dedicated index before resolving the other dependencies.

~~~sh
sudo dnf install python3.13 gcc-c++
python3 foundry-asahi
~~~

The installer checks file digests, prepares a user-owned environment, tests a clean project and opens **Reggie Foundry** in the default browser. Reopen it from Applications. When using a source archive from GitHub, extract it first and run the commands from the directory containing this folder. An independent kit whose root contains __main__.py also supports running it directly with Python.

## Try a question

Select **Reader 7** and try **Separate two facts**. With the same notes, ask about the pass and then the badge. Check each answer against the copied line. Reader 7 specializes in short notes. It can still guess when information is missing. Timing and training results in Research desk describe earlier Windows experiments.

All 16 small writers and public test examples are included. Your private data, Windows training history, full-size FG3 files and large corpus stay separate. To use a trained FG3 model, copy its .reggie file to a local folder and use **Runner settings** for chat. Choose **Training Studio** and **Model library** for a compatible uncompressed training parent. A sandbox created from an empty project starts from random weights.

## Terminal

~~~sh
~/.local/bin/reggie-foundry --check
~/.local/bin/reggie-foundry list
~/.local/bin/reggie-foundry inspect reader-7
printf 'Kiran has a Green badge and a Copper pass.\nWhich pass belongs to Kiran?\n' | ~/.local/bin/reggie-foundry run reader-7
~/.local/bin/reggie-foundry --stop
~~~

The desktop launcher binds to a random port on 127.0.0.1. Closing a tab leaves the local server running. Choose **Close local web server** in the desktop entry or use the stop command. This leaves separate training jobs running. For a terminal-only session, start the launcher with **--no-browser** and open the printed URL on this computer.

The usual data root is **~/.local/share/reggie-foundry**, or **$XDG_DATA_HOME/reggie-foundry**. It separates **project** from **apps** and **env**. The installer uses a temporary project for its checks. Back up your own project from Training Studio before moving it. For another project, set FOUNDRY_HOME to a separate absolute path when starting the launcher.

## Diagnostics and alternate installations

- **python3 foundry-asahi --verify** checks the kit without installing anything.
- **python3 foundry-asahi --no-launch** installs and runs health checks without opening a browser.
- **python3 foundry-asahi --portable** skips the optional C++ build. Stop a running server before switching installations. Set REGGIE_PORTABLE=1 when starting the launcher to disable native inference for one session.
- **python3 foundry-asahi --offline /path/to/wheels** installs from a matching local wheel collection. **--use-current-python** reuses an environment that already has all packages.
- The compiler targets ARMv8 Advanced SIMD. A child process compares all four Readers to PyTorch on 160 queries and compares 40 packed Q4/Q8 projections. If a library fails to build or match, the installer disables it and checks the PyTorch fallback. In **Health check**, look for **neon** or **PyTorch** under Inference.
- To test a full disposable training cycle, run **python asahi_smoke.py** from this directory with the installed Python environment. The check trains for eight steps, verifies an export and generates from both compressed copies.
- For source development, run **python -m unittest discover** in this directory and **python engine/test_rt3.py**. The optional UI build uses **npm ci** and **npm run build** inside frontend. The installer verifies release bytes, so keep a clean copy for installation.

The executable code is local. The SHA256SUMS file checks consistency against the source you obtained. Review the source and use a trusted revision before installation.
