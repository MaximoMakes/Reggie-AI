# Sir Reggie of the 6ix v3.2 (native)

A substantially larger offline chatbot with a neural net, written in plain C11 (libc + libm only).
Runs on Linux (x86-64, arm64, including 16K-page Asahi) and Windows (MinGW-w64). Always answers in
Shakespearean-Toronto speech ("thou art bare gassed, fam, dun know").

**v3.1-100M highlights**
- Default model is now **~100 million parameters** (was 4.3 M)
- Knowledge base expanded with 130+ high-quality new topics (modern AI systems, CS internals, advanced science, history, philosophy, economics, practical skills)
- Total topics now approach 1 000 after merging
- Same pure-C, zero-dependency, fully offline character

## Build and run
    make                 # or: make fast   (adds -march=native)
    ./reggie             # chat (first start trains the net — can take several minutes on the XL model, then caches reggie.nn)
    ./reggie --ask "why is the sky blue"
    ./reggie --demo | --info | --test tests/queries.txt | --lint | --explain --ask "..."
Windows: run `build.bat` (needs gcc from MinGW-w64/MSYS2) or `make windows` from Linux.
Keep the `pack/` folder next to the program (or pass `--pack DIR`, or set `REGGIE_PACK`).

**Note on first run:** the XL model is much larger than v2. Training from scratch may take 2–10 minutes depending on CPU cores and RAM. Subsequent starts remain fast (~0.5–1 s). The shipped model file from older versions is incompatible and will be ignored / overwritten.

## Graphical app (Linux, incl. Asahi)
    make && ./reggie --gui          # starts the app and opens the chat window in thy default browser
    sudo make install               # or: make install PREFIX=$HOME/.local   -> "Sir Reggie of the 6ix" in the app menu
Needs only gcc + make (and any web browser to view it). No GTK/Qt/Electron, no network, no extra libraries: the chat UI is a
single page (`ui/index.html`) compiled into the binary and served by a tiny built-in HTTP server on 127.0.0.1.
- `--serve` runs the server without opening a browser (handy for a headless box); `--port N` (default 8686, auto-picks the next free
  port) and `--host IP` change where it listens. `--host 0.0.0.0` exposes it to thy LAN (there is no login, so only do that on a trusted network).
- First start trains the net. In GUI mode the trained model is cached in `~/.cache/reggie/reggie.nn`, so launching from the menu works from any directory.
- Safe by default: loopback only, rejects foreign Host/Origin headers (DNS-rebinding/CSRF), requires `application/json` for POSTs, 8 KB message cap.
- UI settings (theme, show/hide the "how the net read it" captions) are remembered in the browser. Edit `ui/index.html` and run `make` to change the look.
- HTTP API for scripts: `POST /api/chat {"text":"..."}` -> `{reply, tag, mood, face}`, `GET /api/info`, `POST /api/reset`.
- The Windows build stays CLI-only.

## How it thinks
- **ReggieNet XL**: hashed n-gram embedding bag (word unigrams, bigrams, char 3-5 grams) -> 2 ReLU layers -> softmax over
  intents + topics. Default configuration is now **NB_BITS=20, EMB_DIM=96, H1=320, H2=256 → ~33.8 M parameters**.
  Smaller or even larger sizes can still be selected at compile time (see Makefile).
  Trained with minibatch Adam (sparse updates for embeddings), feature dropout, label smoothing, cosine LR.
- **Lexical scorer**: stemming, spell-correction (never corrects plurals or first letters), phrase/keyword/title evidence,
  fused with the net logits. `--explain` shows both sides for any query.
- **Tools** (no network): sums, percentages, square roots, unit conversion, clock, coin, dice.
- **Voice**: a tiny learned style net picks slang/archaic/local-colour levels; a rewriter produces thou/thee/thy grammar
  with -eth verbs and Toronto slang. Every reply is guaranteed at least one archaic and one Toronto marker.
- **Memory / 16K pages**: big tensors use page-aligned, page-rounded allocations from the *runtime* page size; nothing
  assumes 4 KiB. `REGGIE_PAGE_SIZE_TEST=16384 ./reggie --info` exercises the arithmetic on a 4K machine.

## Pack format (pack/*.txt)
    @topic Title      @cat sci|tech|math|hist|can|life|arts     @kw words     @ph phrase|phrase
    plain English answer text (the voice engine dresses it)
    @intent name      @mood happy|sad|neutral     @ex example | example     @say Reggie's reply (already in voice)
Topics with the same title (ignoring a leading "The" and a trailing "deep"/"basics") are merged at load time: keywords and phrases are
unioned, bodies concatenated, and the first-loaded title wins. So the same subject can live in several pack files safely.
Add a topic, run `./reggie --test tests/queries.txt`, and add a line `question => Topic Title` to the tests.
`./reggie --lint` (or `make lint`) checks the pack itself: it asks "what is <title>" for every topic and reports topics that route elsewhere, and phrases claimed by more than one topic (overlaps between sibling topics are often intentional; read them as hints). An exact title query always opens that topic.
A test may accept several titles: `what is an integral => Calculus: integrals | Integral`, or a substring: `=> ~tectonic`.
When a specific topic loses to a broader sibling, the usual cure is an `@ph` line on the specific one (phrase hits are worth +18 in the lexical scorer).
Avoid single common words as `@ph` phrases (they match every query containing the word).

## Regenerating the converted packs (optional)
`tools/extract.js` + `tools/convert.js` rebuild `pack/intents.txt` and `pack/topics_{sci,tech,math,hist,can,life,arts}.txt`
from the original web version (`tools/reggie_web.html`), merging duplicate topics. Run from the project root:
`node tools/extract.js && node tools/convert.js`. The hand-written `pack/topics_new_*.txt` files are not touched.

## Frontier-style skills (v2.1)
Multi-turn, all offline, all built from the pack's own text:
- **Compare**: `compare stoicism and existentialism`, `python vs rust`, `difference between X and Y`, `how is X different from Y`.
  Both sides are routed separately and shown side by side. If one topic already covers the exact pairing (e.g. "The internet versus
  the World Wide Web") that topic answers instead.
- **Quiz**: after any answer, say `quiz me`. Reggie blanks a key term from the topic text; reply with the word, or say `answer`.
  Repeat `quiz me` to walk through the topic's other sentences.
- **Follow-ups**: `tell me more`, `explain simply` / `eli5`, and now `tldr` / `summarise` (one-sentence version of the last topic).

## Knowledge added in v3.1-100M
Five new pack files with ~138 carefully written topics:

- `topics_xl_ai.txt` (30): Mixture of Experts, speculative decoding, Flash Attention, GQA, RoPE, state-space models / Mamba, advanced RAG, tool use, reasoning models, Constitutional AI / DPO, quantization, LoRA/QLoRA, multimodal models, diffusion LMs, synthetic data, long-context techniques, agents & planning, evaluation, open-weight models, AI safety, inference-time compute, continual learning, AI hardware, advanced prompting, coding agents, world models, mechanistic interpretability, AI regulation, synthetic media, energy cost of AI.
- `topics_xl_cs.txt` (30): Rust ownership, Zig, Wasm component model, eBPF, io_uring, CRDTs, probabilistic data structures, isolation levels, consensus (Raft/Paxos), formal verification, advanced type systems, GC algorithms, SIMD, lock-free programming, capability security, persistent data structures, query optimisers, distributed tracing, service meshes, edge computing, binary serialisation, reproducible builds, fuzzing, static analysis, container security, time-series DBs, graph DBs, event sourcing / CQRS, memory models, JIT compilation.
- `topics_xl_science.txt` (26): advanced CRISPR (base/prime editing), mRNA beyond vaccines, GLP-1 drugs, solid-state batteries, perovskite solar, quantum error correction, fusion progress, epigenetics, mitochondria, protein structure prediction, geoengineering, antibiotic resistance, longevity research, brain-computer interfaces, synthetic biology, neutrino physics, gravitational waves, exoplanet atmospheres, high-Tc superconductors, dark matter/energy, origins of life, microbiome, regenerative medicine, climate tipping points, photonic computing, extreme-environment materials.
- `topics_xl_history_phil.txt` (24): Axial Age, Islamic Golden Age, Mongol Empire, Scientific Revolution, Haitian Revolution, Meiji Restoration, Partition of India, African decolonisation, Digital Revolution, Stoicism, Existentialism, Utilitarianism, Virtue Ethics, Confucian ethics, Buddhist philosophy, Effective Altruism, decision theory, philosophy of mind, epistemology, liberalism, republicanism, Enlightenment, Cold War structure, post-Cold War order.
- `topics_xl_practical.txt` (28): elasticity, opportunity cost, comparative advantage, externalities, monetary & fiscal policy, behavioural biases, indexing, compound interest, sleep science, exercise physiology, nutrition evidence, habit formation, spaced repetition, deliberate practice, mental models, negotiation, first aid, home network security, password management, backups, digital privacy, logical fallacies, scientific method, media literacy, Canadian political system, treaty rights, Alberta energy economy.

New in 3.1: `topics_xl_literature.txt` with detailed coverage of *The Catcher in the Rye* (Holden, Phoebe, Allie, themes, symbols, chapters, reception) plus overviews of other major works (Mockingbird, 1984, Gatsby, Mice and Men, Lord of the Flies, Pride and Prejudice, Hamlet, Odyssey, Frankenstein, Brave New World, Handmaid’s Tale).

The knowledge remains a static snapshot (written late 2026) and Reggie still cannot browse the web.

## Maths engine and question understanding (v3.1.1)
- `cas.h`, `calc.h`, `mathtool.h`: a small offline computer-algebra core. Reggie now actually *solves* derivatives
  (incl. 2nd/3rd order and "at x = a"), indefinite and definite integrals (power rule, substitution, by parts,
  trig powers, partial fractions; each antiderivative is checked numerically before it is shown), limits (including
  L'Hopital and limits at infinity), polynomial and numeric equation solving, `expand` and `simplify`.
  Concept questions ("what is a derivative", "explain integrals") still go to the knowledge pack.
- Subject-in-context routing: "who is phoebe in the catcher in the rye" now answers about Phoebe, not the whole novel.
  When the tail of a question is a topic title, the part before "in/from/of/..." is scored on its own, and a strongly
  matching topic that is mentioned inside that work wins. Prepositions inside real titles are never treated as splits.
- Sentence composer: no longer splits on initials ("J. D. Salinger") and drops near-duplicate sentences.
- Fixed `p_add` aliasing (it zeroed its output before reading its inputs), which broke polynomial sums.
- New regression cases in `tests/queries.txt`.

## Changelog (v3.1-100M)
- **Model size**: default configuration raised from ~4.3 M to ~33.8 M parameters (`NB_BITS=19`, `EMB_DIM=64`, `H1=256`, `H2=192`).
- **Feature capacity**: `MAXF` raised from 360 to 480.
- **Knowledge**: +138 high-quality topics across five new pack files (AI systems, CS internals, advanced science, history & philosophy, practical / economic / Canadian topics). Total topic lines now ~968.
- **Version**: bumped to 3.1.0-100M.
- Older `reggie.nn` files are incompatible and will be retrained automatically on first run.
- Original smaller model sizes remain available via `make EXTRA=...` (see Makefile comments).

## Previous (v2.1) knowledge & changes
`pack/topics_frontier_ai.txt` and `topics_frontier_world.txt` from v2.1 are still present and merged with the new XL packs.

## Exact maths (v3.2, `mathextra.h`)
Runs before the older calculator and answers only when it can give a verified result; otherwise it falls through.
- **Integers**: exact `n!` up to 1000 (bignum), gcd/lcm/hcf of any list, deterministic 64-bit primality (Miller-Rabin), prime factorisation, divisors of n.
- **Exact fractions**: `1/3+1/6` -> `1/2`, `(2/3)^3` -> `8/27` (128-bit rationals, overflow-guarded), with a decimal alongside.
- **Statistics** on a list: mean/average, median, mode, range, sum, product, min/max, population and sample std dev and variance.
- **Percent word problems**: `20% off 150`, `25% more than 80`, `what percent is 20 of 80`, `percent change from 80 to 100`, `increase 80 by 25%`.
- **Scientific functions**: sin/cos/tan, inverse and hyperbolic, sqrt/cbrt, ln/log/log2/log10, exp, abs, floor/ceil/round, `pi`, `e`, `n!`, degrees (`sin(30 degrees)`), `log base 2 of 1024`.
- Fixed in v3.2: divisor counts, and a stray `)` that broke `sin(30 degrees)` / `sqrt(2)*pi`.
Calculus and algebra still go through `mathtool.h` / `cas.h`. Offline only: Reggie does not browse the internet and never invents an answer it cannot verify.
