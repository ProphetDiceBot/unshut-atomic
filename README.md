# unshut-atomic

Shrink full English Wikipedia semantic search archives down to **~1.05 GB (0.98 GiB)** — a single offline `.apack` file with **full Unshut parity** (sub-second CPU semantic search, exact 1024-d `voyage-4-nano` stage-2 re-ranking, intent boosting, whole-article reader, native MCP server, and built-in offline web app).

Built to transcode [Unshut](https://unshut.org) `KPACKv04` libraries (`Rapscallion123/unshut-libraries`) **without running GPU neural inference**, or stream raw Wikipedia dumps directly into compact RaBitQ + Zstd `.apack` archives.

## Measured Results (`wikipedia-en-nano-2026-08-trim.pack` → `APACK002`)

| Metric | Source (`KPACKv04`) | Shrunk (`APACK002`, `--mode balanced`) |
|---|---|---|
| **File size** | 9.69 GB (9.025 GiB) | **1.05 GB (1,005.4 MiB / 0.982 GiB)** |
| **Passages indexed** | 32,543,219 | **11,625,256** (100% of ~5.86M articles: 1st Intro + Key facts) |
| **Embedding model** | `voyageai/voyage-4-nano` (1024-d) | `voyageai/voyage-4-nano` (1024-d IVF + 64-d PCA-RaBitQ + exact 1024-d stage-2 re-rank) |
| **Vector footprint** | 142 B/passage (4.41 GiB) | **15 B/passage** + 64.6 MiB router (`int8` C0 + `fp16` C1) |
| **Text readability** | Lossless English | **Lossless readable English** (clean sentence/word trim, Zstd-15 + 64 KB dict) |
| **Build method** | GPU embedding | **Zero neural inference** (HTTPS Range streaming, ~30–35 min) |
| **Offline query time** | <1 s | **~0.95 s** (exact 1024-d re-rank) or **~150 ms** (`--rerank 0`) on CPU |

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

### 1. Shrink Unshut's 9.69 GB Wikipedia pack to ~1.05 GB (Zero GPU Inference)

Streams directly from Hugging Face (`Rapscallion123/unshut-libraries`) over parallel HTTPS Range requests without saving the 9.69 GB source file to disk:

```bash
unshut-shrink build --output wikipedia-2026-08-mini.apack
```

Available compression modes:
- `--mode balanced` *(default)*: 1st `Introduction` + `Key facts` per article (plus 1st passage fallback for 100% article coverage), lossless English trimmed cleanly to `--max-chars 340` → **~1.05 GB**.
- `--mode elided`: Full-length `Introduction` + `Key facts` with stopword/vowel elision + macro-token pre-compression → **~1.10 GB**.
- `--mode lead-only`: 1st passage per article, lossless English → **~0.80 GB**.
- `--mode full`: All 32.5M passages, lossless English → **~4.0 GB**.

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
   - Top-64 PCA residual coordinates reconstructed directly from `KPACKv04`'s stage-1 `groups1` bit-planes (zero neural network passes), rotated with an orthogonal RaBitQ matrix, and packed into **15 bytes/passage**:
     `[c1: 1 B] [RaBitQ 64-bit code: 8 B] [combined norm/ortho_dot fp16: 2 B] [text pid: 4 B]`.
   - Cluster-sorted layout lets `AtomicPackV2Reader` scan only top coarse slices (~50k candidates ≈ `<1 MB` disk read via `mmap`) using precomputed 256-entry byte lookup tables.
2. **Text & Metadata Framing:**
   - Passages stay in alphabetical article order for high-ratio front-coded title/section compression and contiguous article reads.
   - 512-passage frames compressed with Zstd-15 using a corpus-trained 64 KB dictionary.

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
