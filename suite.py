"""Start a local Reggie application. Does not install packages or start a trainer."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", choices=("foundry", "chat", "study"))
    options, rest = parser.parse_known_args()
    if options.app == "study":
        sys.path.insert(0, str(ROOT / "study"))
        from tools_cli import run
        return run(rest)
    if rest not in ([], ["--no-browser"]):
        parser.error("The only optional desktop argument is --no-browser.")
    # Chat and Foundry share the same private project outside the source tree.
    os.environ.setdefault("FOUNDRY_HOME", str(Path.home() / ".reggie-suite" / "foundry"))
    os.environ["REGGIE_VIEW"] = options.app
    sys.path.insert(0, str(ROOT / "foundry"))
    try:
        import studio
    except ModuleNotFoundError as exc:
        parser.error(f"Missing {exc.name}. Install dependencies with "
                     "python -m pip install -r foundry/requirements-cpu.txt")
    try:
        studio.serve()
    except KeyboardInterrupt:
        print("Local server closed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
