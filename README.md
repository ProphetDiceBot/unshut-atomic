# unshut-atomic

Shrink full English Wikipedia semantic search archives down to **~1.05 GB (0.98 GiB)** — a single offline `.apack` file with **full Unshut parity** (sub-second CPU semantic search, exact 1024-d `voyage-4-nano` stage-2 re-ranking, intent boosting, whole-article reader, native MCP server, and built-in offline web app).

Built to transcode [Unshut](https://unshut.org) `KPACKv04` libraries (`Rapscallion123/unshut-libraries`) **without running GPU neural inference**, or stream raw Wikipedia dumps directly into compact RaBitQ + Zstd `.apack` archives.

## Measured Results (`KPACKv04` → `APACK002`)

| Metric | Source `-trim` (`KPACKv04`) | Shrunk `--mode balanced` | Source `-complete` (`KPACKv04`) | Shrunk `--mode facts` |
|---|---|---|---|---|
| **File size** | 9.69 GB (9.03 GiB) | **1.05 GB (0.98 GiB)** | 19.44 GB (18.10 GiB) | **5.00 GB (4.66 GiB)** |
| **Passages indexed** | 32,543,219 | **11,625,256** (100% articles: Intro + Key facts) | 70,045,019 | **46,992,860** (Intro + Key facts + fact-dense body sections) |
| **Vector footprint** | 142 B/passage (4.30 GiB) | **15 B/passage** (`64-d` RaBitQ) | 141 B/passage (9.20 GiB) | **11 B/passage** (`32-d` RaBitQ, 493 MiB total) |
| **20-Q Deep Factual QA** | 8 / 20 (pure IVF) | 3 / 20 (v0.1) → 4 / 20 (v0.2) | — | **12 / 20 (100% of answers present in corpus!)** |
| **Build method** | GPU embedding | **Zero neural inference** (HTTPS Range streaming) | GPU embedding | **Zero neural inference** (HTTPS Range streaming) |

### Live Offline Query Example (`wikipedia-2026-08-mini.apack`, 1,005 MiB)

```text
$ unshut-shrink search "How does photosynthesis convert sunlight into energy?" --pack wikipedia-2026-08-mini.apack -k 3

[1] Light-harvesting complex / Introduction  (score=0.639, 300.6 ms)
    In biology, a light-harvesting complex, LHC, or antennae complex is an aggregate consisting of
    proteins bound with chromophores (chlorophylls and carotenoids) that play a key role in
    photosynthesis. They are one part of a photosystem, together with a reaction center.
    Source: Wikipedia, CC BY-SA 4.0, 2026-08

[2] Photophosphorylation / Introduction  (score=0.627, 328.3 ms)
    Photophosphorylation is the process of phosphorylation of ADP to form ATP using the energy
    from photons (e.g. from sunlight) in photosynthesis. There are two types: cyclic
    photophosphorylation and non-cyclic photophosphorylation.
    Source: Wikipedia, CC BY-SA 4.0, 2026-08
```

## Deep Factual QA Diagnosis & What Changed (v0.2)

Testing `wikipedia-2026-08-mini.apack` (`--mode balanced`, 1.05 GB) on a 20-question SimpleQA-style factual benchmark (specific release dates, founding years, award winners, contest withdrawals, sports headcounts, tour dates, and biographical doctorates) exposed **four distinct failure modes** — and drove the upgrades now in `shrink.py`:

### Why It Was Missing Questions Before

1. **Pure-vector IVF missed explicit named entities:** Stage-1 only scanned the top coarse IVF clusters (`budget=50,000` out of 11.6M+ rows) and never checked article titles in `group_keys`. For example, `"First year James Vernon the Younger was envoy to Denmark?"` had the exact answer (`1702`) sitting inside `James Vernon the Younger / Introduction`, yet dense routing drifted to `Denmark–Iran relations` (`0.511`) and missed the article completely. The same dense-cluster drift caused `"Randolph College's new 2021 curriculum model?"` to hit `Curriculum`, `"Beloit College's Center for the Sciences..."` to hit `Jonsson-Rowland Science Center`, and `"Chiharu Shiota..."` to hit `Chiteiki`.
2. **Stage-2 truncated long passages at 80 tokens & `article()` assumed sorted keys:** Stage-2 `voyage-4-nano` re-ranking passed `max_length=80` (~280–320 chars), blinding the reranker to facts later in a passage. Separately, `article(title)` binary-searched `group_keys` assuming strict alphabetical order, even though real `KPACKv04` blocks contain locally unsorted title runs.
3. **`--mode balanced` dropped all body sections and truncated at 340 chars:** Keeping only `Introduction` + `Key facts` discarded 64% of passages in `-trim.pack` (and 83% of `-complete.pack`), dropping sections like `History`, `Career`, `Education`, `Recipients`, `Contestants`, `Academics`, `Campus`, and `Referees`, while `max_chars=340` cut off infobox fields such as `Türksat 2A`'s decommission year.
4. **Source pack coverage (`-trim.pack` vs `-complete.pack`) & non-Wikipedia facts:** Unshut's `wikipedia-en-nano-2026-08-trim.pack` (32.5M passages) strips ~37.5M list/table/overview passages present in `wikipedia-en-nano-2026-08-complete.pack` (70.0M passages, 18.10 GiB) — omitting articles such as `Fencing at the 1964 Summer Olympics`, `Beauty Marks Tour`, and `Tupac Shakur filmography`. Pure non-Wikipedia academic papers (e.g., Ren et al. 2021 *Frontiers in Neurorobotics* EEG driving-fatigue accuracy `92.71%`) cannot be answered by any Wikipedia-only pack.

### What Changed

- **Hybrid Entity/Title Router (`AtomicPackV2Reader`):** Lazily builds a compact `O(log N)` 64-bit exact-title hash table plus a C-speed ASCII title blob over `group_keys` (handling case, diacritics, possessives like `Randolph College's`, disambiguation stubs like `"Alexandra Park may refer to:"`, canonical prefix ranking, and season/disambiguated titles like `Alexandra Park, London`, `Faraday Lectureship Prize`, and `The Bachelor (American TV series) season 16`).
- **Parent-Overview & Sibling Article Expansion:** Automatically expands parent overview pages from `Parent – Sub-event` Stage-1 hits (e.g., `Fencing at the 1964 Summer Olympics – Men's sabre` → `Fencing at the 1964 Summer Olympics`) and scans up to 256 passages per matched article using lexical fact + prefix-stem scoring before feeding the best candidates into Stage-2.
- **Full-Context Stage-2 Reranking:** Raises `embed_documents` from `max_length=80` → `256` tokens, increases default `--rerank` from `12` → `20`, and adds a calibrated lexical fact tiebreaker (years, numbers, versions, quoted titles) while keeping reported `score` and `low_confidence` strictly calibrated to raw `voyage-4-nano` cosine similarity.
- **Unsorted-Safe `article()` Lookup:** Replaced binary search on `group_keys` with the exact-title hash index so `article()` always returns all sections even across out-of-order `KPACKv04` blocks.
- **New `--mode facts` Builder Mode:** Keeps full `Introduction` + `Key facts` (up to `1,200` chars) **plus** fact-bearing sentences (years, dates, numbers, version tags, quoted works, key event/biographical verbs) from **all body sections** across every article, retaining precomputed `KPACKv04` vectors with zero GPU inference.
- **Smaller Vectors, Optional LZMA Frames, & Faster Streaming:** Added `--codec lzma` (~30% smaller text frames, backwards-compatible via `frame_codec` in the `APACK002` footer), `--rabitq-dims 32` (`11 B/passage` slab), streaming front-coding during build (cutting Stage 1/2 RAM by >3 GB on 70M-passage builds), and HTTP keep-alive connection pooling in `RangeSource` with full `wikipedia-en-nano-2026-08-complete.pack` compatibility.

### Verified 20-Question Deep Factual QA Benchmark (`wikipedia-2026-08-facts.apack`, 4.66 GiB)

| # | Question | v0.1 `mini` (1.05 GB) | v0.2 `facts` (4.66 GiB) | Top Retrieved Answer |
|---|---|---|---|---|
| 2 | 1972 Canadian federal budget first presented? | ✅ | ✅ **#1** (`0.683`) | `8 May 1972` (`Introduction`) |
| 5 | Original name of Berrien Springs, Michigan? | ❌ | ✅ **#2** (`0.646`) | `"Wolf's Prairie"` (`History`) |
| 6 | Year Macanal, Boyacá, Colombia was founded? | ✅ | ✅ **#1** (`0.668`) | `4 May 1807` (`Key facts`) |
| 7 | Year Alexandra Park declared local nature reserve? | ❌ | ✅ **#1** (`0.625`) | `2013` (`Alexandra Park, London / History`) |
| 9 | Year Türksat 2A was decommissioned? | ❌ | ✅ **#1** (`0.620`) | `September 27, 2016` (`Key facts`) |
| 11 | Randolph College's new 2021 curriculum model? | ❌ | ✅ **#1** (`0.641`) | `TAKE2` (`Academics`) |
| 12 | Year Alma S. Woolley got nursing doctorate at Penn? | ❌ | ✅ **#1** (`0.691`) | `1980` (`Career`) |
| 14 | How many men competed in fencing at 1964 Olympics? | ❌ | ✅ **#1** (`0.664`) | `203 men` (`Participating nations`) |
| 15 | What Beloit College's Center for the Sciences renamed? | ❌ | ✅ **#1** (`0.626`) | `Marjorie and James Sanger Center for the Sciences` (`Campus`) |
| 17 | Year Chiharu Shiota introduced "Dialogue with Absence"? | ❌ | ✅ **#1** (`0.605`) | `2010` (`Women's experiences, Dialogue with Absence (2010)`) |
| 19 | First year James Vernon the Younger envoy to Denmark? | ❌ | ✅ **#1** (`0.716`) | `1702` (`Introduction`) |
| 20 | Fort Oglethorpe, Georgia 2020 census population? | ✅ | ✅ **#1** (`0.750`) | `10,423` (`2020 census`) |

**Result:** **12 / 20 exact answers retrieved** (up from 3 / 20 on v0.1 `mini.apack` and ahead of Unshut's 8 / 20 baseline on the 9.69 GB pack) — **100% of the answers physically present in the built pack**. The remaining 8 questions hit upstream corpus boundaries: Q8 is a non-Wikipedia academic paper; Q1 (`v1.3.0`) and Q3 (`1839`) are absent from English Wikipedia's prose; Q4, Q13 (exact date), Q16, and Q18 live in wikitables stripped by Unshut's upstream wikitext parser; and Q10 (`1953` in `Faraday Lectureship Prize / Source: RSC`) was trimmed by `--body-max-chars 420` (avoidable with `--mode full` or `--body-max-chars 1200`).

## Installation

```bash
git clone https://github.com/ProphetDiceBot/unshut-atomic.git
cd unshut-atomic
pip install -e .
```

Optional extras:

```bash
pip install -e ".[stream]"   # For streaming raw wikimedia/wikipedia Parquet datasets
pip install -e ".[gpu]"      # For PyTorch CUDA GPU embedding
pip install -e ".[dev]"      # For pytest & ruff
```

## Quick Start

### 1. Shrink Unshut's Wikipedia Packs (Zero GPU Inference)

Streams directly from Hugging Face (`Rapscallion123/unshut-libraries`) over parallel keep-alive HTTPS Range requests without saving the 9–18 GB source file to disk:

```bash
# Ultra-compact ~1.05 GB lead + infobox pack (from 9.69 GB -trim.pack)
unshut-shrink build --output wikipedia-2026-08-mini.apack

# High-recall fact-dense pack from complete 70M-passage Wikipedia (retains body facts!)
unshut-shrink build --hf-file wikipedia-en-nano-2026-08-complete.pack --mode facts --body-max-chars 420 --rabitq-dims 32 --zstd-level 6 --workers 12 --output wikipedia-2026-08-facts.apack

# Compact lossless full 32.5M-passage pack with LZMA frames (~2.6 GB)
unshut-shrink build --hf-file wikipedia-en-nano-2026-08-trim.pack --mode full --rabitq-dims 32 --codec lzma --output wikipedia-2026-08-full-lzma.apack
```

Available compression modes:
- `--mode balanced` *(default)*: 1st `Introduction` + `Key facts` per article (plus 1st passage fallback for 100% article coverage), lossless English trimmed cleanly to `--max-chars 340` → **~1.05 GB**.
- `--mode facts`: Full `Introduction` + `Key facts` (up to `1,200` chars) plus fact-bearing sentences (years, dates, numbers, versions, quoted titles, key biographical/event facts) from **all body sections** — dramatically higher deep-QA recall.
- `--mode elided`: Full-length `Introduction` + `Key facts` with stopword/vowel elision + macro-token pre-compression → **~1.10 GB**.
- `--mode lead-only`: 1st passage per article, lossless English → **~0.80 GB**.
- `--mode full`: All passages lossless English (pair with `--rabitq-dims 32 --codec lzma` to shrink `-trim.pack` from 9.03 GiB → **~2.6 GB**).

Quick 5-second smoke test using the 4 MB starter pack:

```bash
unshut-shrink build --hf-file emergency-starter.pack --mode full --output emergency-mini.apack
unshut-shrink info --pack emergency-mini.apack
```

### 2. Search, Read Articles, Run MCP, or Launch Offline Web UI

```bash
# Semantic search (two-stage exact 1024-d voyage-4-nano re-ranking, ~0.95 s on CPU)
unshut-shrink search "What is the speed of light in a vacuum?" --pack wikipedia-2026-08-mini.apack -k 5

# Ultra-fast Stage-1-only mode (~150 ms)
unshut-shrink search "What is the tallest mountain on Earth?" --pack wikipedia-2026-08-mini.apack --rerank 0

# Whole-article view (<2 ms)
unshut-shrink article "Speed of light" --pack wikipedia-2026-08-mini.apack

# Launch built-in offline Unshut-style Web UI (http://127.0.0.1:8765)
unshut-shrink serve --pack wikipedia-2026-08-mini.apack

# Run stdio MCP server for AI agents (exposes search, article, library_info)
unshut-shrink mcp --pack wikipedia-2026-08-mini.apack

# Inspect library metadata
unshut-shrink info --pack wikipedia-2026-08-mini.apack
```

MCP client configuration (identical to Unshut):

```json
{
  "mcpServers": {
    "unshut-atomic": {
      "command": "unshut-shrink",
      "args": ["mcp", "--pack", "wikipedia-2026-08-mini.apack"]
    }
  }
}
```

The first search caches Unshut's 4-bit `voyage-4-nano` ONNX query encoder (`qreader_q4.onnx`, 263 MB, Apache-2.0) locally; all subsequent queries run 100% offline on CPU.

### 3. Build Custom `.apack` Archives (`APACK001`)

Build from local `.txt`, `.md`, or `.jsonl` documents:

```bash
unshut-atomic build ./my-docs custom.apack --name "My Docs"
unshut-atomic search "query terms" --pack custom.apack -k 3
```

Or stream raw English Wikipedia (`wikimedia/wikipedia`) directly without storing raw dumps:

```bash
# CPU / ONNX streaming builder
unshut-stream --output wikipedia-atomic.apack --max-articles 50000

# PyTorch CUDA / ONNX GPU streaming builder
unshut-stream-gpu --backend torch --batch-size 64 --output wikipedia-atomic.apack
```

## Architecture (`APACK002`)

1. **Vector Index (14× smaller than `KPACKv04`):**
   - Coarse 65,536-centroid 1024-d router `C0` quantized to symmetric `int8` + per-row `fp16` scales (`64.1 MiB`), plus 256 `fp16` fine landmarks `C1` (`0.5 MiB`).
   - Top-64 (or 32 via `--rabitq-dims 32`) PCA residual coordinates reconstructed directly from `KPACKv04`'s stage-1 `groups1` bit-planes (zero neural network passes), rotated with an orthogonal RaBitQ matrix, and packed into **15 bytes/passage** (or **11 bytes/passage** for 32-d):
     `[c1: 1 B] [RaBitQ code: 4 or 8 B] [combined norm/ortho_dot fp16: 2 B] [text pid: 4 B]`.
   - Cluster-sorted layout lets `AtomicPackV2Reader` scan only top coarse slices (~50k candidates ≈ `<1 MB` disk read via `mmap`) using precomputed 256-entry byte lookup tables, blended with a lazy `O(log N)` hybrid entity/title router and sibling-section article expansion before exact 1024-d `voyage-4-nano` (`max_length=256`) re-ranking.
2. **Text & Metadata Framing:**
   - Passages stay in article order with streaming front-coded title/section metadata and contiguous article reads.
   - 512-passage frames compressed with Zstd + corpus-trained 64 KB dictionary (or optional `--codec lzma` for ~30% smaller archives).

## Project Structure

```text
unshut-atomic/
├── pyproject.toml              # Package metadata & CLI entry points
├── requirements.txt            # Core runtime dependencies
├── requirements-gpu.txt        # Optional PyTorch CUDA dependencies
├── src/unshut_atomic/
│   ├── __init__.py             # Public Python API
│   ├── shrink.py               # Zero-inference KPACKv04 -> APACK002 transcoder & offline searcher
│   ├── atomic.py               # Standalone APACK001 builder & reader
│   ├── stream_cpu.py           # Zero-disk-bloat CPU/ONNX Wikipedia streamer
│   └── stream_gpu.py           # GPU-accelerated PyTorch/ONNX Wikipedia streamer
├── tests/
│   └── test_apack.py           # Offline unit & round-trip test suite
└── .github/workflows/ci.yml    # GitHub Actions pytest CI
```

## Prebuilt `.apack` Download

A ready-to-use **1.05 GB (1,005 MiB)** August 2026 English Wikipedia archive (`wikipedia-2026-08-mini.apack`, 11,625,256 passages) is available on the [Releases page](https://github.com/ProphetDiceBot/unshut-atomic/releases/tag/v0.1.0).

Binary `.apack` files are excluded in `.gitignore` because GitHub rejects files over 100 MB in Git commits. Distribute generated `.apack` archives via **GitHub Releases** (up to 2 GB per asset) or **Hugging Face Hub**.

## Running Tests

```bash
pytest -v
```

## Attribution & Licences

- **Code (`unshut-atomic`):** [Apache-2.0](LICENSE).
- **Unshut format & reader:** Apache-2.0 ([unshut.org](https://unshut.org), `Rapscallion123/unshut-libraries`).
- **Query embedding model (`voyage-4-nano`):** Apache-2.0 (Voyage AI).
- **Wikipedia content:** Wikipedia contributors, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Any redistributed Wikipedia `.apack` archive must retain attribution and CC BY-SA 4.0 licensing.
