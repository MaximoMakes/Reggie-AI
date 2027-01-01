# Reggie Suite v1.6.0-preview.1

This preview brings the current Foundry and Chat desktop sources, a portable selection of Reggie Study, and the new EC2 worker into the same download as classic Reggie and Foundry for Fedora Asahi. The version identifies this suite bundle. Individual components keep their own version numbers.

## Highlights

* **Reggie Chat** opens in its own window or tab. Ask directly, search earlier messages, edit a prompt or retry an answer. The picker contains verified language models only.
* **Foundry** manages those models and checks their file format and tokenizer before import. The browser UI is prebuilt. Model lab has bundled specialist demos. The searchable manual and offline PDF are included.
* **Study** works offline with no extra Python packages. Check a line of algebra, solve a motion worksheet, practise derivatives or energy, or run a bounded Brainfuck program.
* **EC2 preview** provides a command-line worker for a single GPU, resume checkpoints and optional private S3 transfer. You supply your own compatible Midget or Manz job. No infrastructure launches during installation.
* **Classic Reggie** and **Fedora Asahi** retain their existing source trees. The [earlier Super Interim beta](https://github.com/MaximoMakes/Reggie-AI/releases/tag/beta) remains a separate download.

## Before installing

Use a new folder. See the [quick start](README.md) for the launchers and dependencies. Keep your project and backups outside the source folder. The suite does not transfer existing chat histories or train a language model at startup.

The download is a source preview with prebuilt browser assets. It excludes the private generative weights, evaluation reports, training corpora, signed FG4 training workspace and original Study native runtime. The illustrated manual also covers the development edition. Its sections on supervising FG4 training, private evaluations and restoring training runs require that separate installation.

The specialist demos work without a generative model. They do not fill the Chat picker. The EC2 worker saves experimental training updates that cannot be imported directly as desktop models. Language outputs can be incomplete or incorrect.

The root `SHA256SUMS` covers the source files, including the prebuilt assets and public examples. Run `python test_suite.py` before making local changes to check the unpacked files and exercise Study.
