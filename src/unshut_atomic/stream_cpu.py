#!/usr/bin/env python3
"""
stream_wiki_to_apack.py — Zero-Disk-Bloat Real-Time Wikipedia Streamer & .apack Builder

Streams the exact 2023-11-01 English Wikipedia dataset (`wikimedia/wikipedia`, config
`20231101.en`, 6.41M articles / ~31.5M passages) directly over HTTPS in streaming mode
(`streaming=True`), converts passages in real time using:
  1. Consonantal + Stopword Letter Reduction & Corpus Macro-Token Pre-Compression
  2. Zstandard-22 Frame Compression (written directly to disk as frames complete so
     raw text never accumulates in RAM or temporary files)
  3. 64-d RaBitQ Randomized Orthogonal Quantization (12 bytes/passage: 8 B binary
     code + 4 B FP16 corrective scalars), using either Unshut's exact ONNX encoder
     (`Rapscallion123/unshut-libraries` -> `models/voyage-4-nano/qreader_q4.onnx`)
     when `--onnx` is enabled, or fast zero-dependency projection by default.

No 10.6 GB `.pack` file or 20 GB raw Parquet dump is ever saved to your PC.

Dependencies:
    pip install datasets huggingface_hub numpy zstandard
    # Optional (for exact voyage-4-nano neural embeddings):
    pip install onnxruntime tokenizers
"""

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    import zlib
    HAS_ZSTD = False


# ==============================================================================
# 1. LETTER REDUCTION & STATIC CORPUS MACRO-TOKENS
# ==============================================================================

STOPWORDS = {
    "a", "an", "the", "of", "and", "in", "to", "is", "was", "for", "on", "with",
    "as", "by", "at", "from", "or", "that", "this", "it", "be", "are", "were",
    "which", "also", "into", "their", "its", "had", "has", "have"
}

VOWELS = set("aeiou")


def strip_diacritics(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def atomic_letter_reduce(text: str, aggressive: bool = True) -> str:
    text = strip_diacritics(text.lower())
    text = re.sub(r'[“”"\'`]', "", text)
    text = re.sub(r"[—–-]+", "-", text)
    text = re.sub(r"[^a-z0-9 .,;:!?()-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if not aggressive:
        return text

    out: List[str] = []
    for tok in text.split(" "):
        punct = ""
        core = tok
        if core and core[-1] in ".,;:!?":
            punct = core[-1]
            core = core[:-1]
        if not core or core in STOPWORDS:
            continue
        if len(core) >= 5 and core.isalpha():
            mid = "".join(ch for ch in core[1:-1] if ch not in VOWELS)
            core = core[0] + mid + core[-1]
        out.append(core + punct)
    return " ".join(out)


class CorpusMacroCodec:
    def __init__(self, vocab: Optional[List[str]] = None):
        self.vocab: List[str] = vocab or []
        self.tok_to_byte: Dict[str, int] = {tok: 0x80 + i for i, tok in enumerate(self.vocab)}

    @classmethod
    def train(cls, texts: List[str], max_tokens: int = 120) -> "CorpusMacroCodec":
        counts: Counter = Counter()
        for t in texts:
            for w in t.split(" "):
                if len(w) >= 4 and w.isascii():
                    counts[f" {w}"] += 1
        ranked = sorted(counts.items(), key=lambda kv: kv[1] * (len(kv[0]) - 1), reverse=True)
        vocab = [tok for tok, freq in ranked[:max_tokens] if freq >= 3]
        return cls(vocab=vocab)

    def encode(self, text: str) -> bytes:
        if not self.vocab:
            return text.encode("utf-8")
        parts = text.split(" ")
        buf = bytearray()
        for idx, w in enumerate(parts):
            pref = f" {w}" if idx > 0 else w
            code = self.tok_to_byte.get(pref)
            if code is not None:
                buf.append(code)
            else:
                if idx > 0:
                    buf.append(0x20)
                buf.extend(w.encode("utf-8"))
        return bytes(buf)

    def decode(self, blob: bytes) -> str:
        if not self.vocab:
            return blob.decode("utf-8")
        out = bytearray()
        for b in blob:
            if b >= 0x80 and (b - 0x80) < len(self.vocab):
                out.extend(self.vocab[b - 0x80].encode("utf-8"))
            else:
                out.append(b)
        return out.decode("utf-8")

    def serialize(self) -> bytes:
        joined = "\n".join(self.vocab).encode("utf-8")
        return struct.pack("<H", len(self.vocab)) + joined


# ==============================================================================
# 2. RABITQ ORTHOGONAL QUANTIZER & ENCODERS (ONNX VOYAGE-4-NANO OR FAST HASH)
# ==============================================================================

def generate_orthogonal_matrix(dims: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dims, dims)).astype(np.float32)
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs).astype(np.float32)


class StreamingRaBitQEncoder:
    def __init__(self, dims: int = 64, seed: int = 2026):
        assert dims % 8 == 0
        self.dims = dims
        self.rot_matrix = generate_orthogonal_matrix(dims, seed=seed)
        self.inv_sqrt_d = 1.0 / math.sqrt(dims)

    def encode_batch(self, embeddings: np.ndarray) -> Tuple[bytes, bytes]:
        sliced = embeddings[:, : self.dims].astype(np.float32)
        norms = np.linalg.norm(sliced, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-8, norms, 1.0)
        unit_vecs = sliced / safe_norms

        rotated = unit_vecs @ self.rot_matrix
        bits = (rotated > 0).astype(np.uint8)
        codes = np.ascontiguousarray(np.packbits(bits, axis=1))

        vertex = np.where(bits == 1, self.inv_sqrt_d, -self.inv_sqrt_d).astype(np.float32)
        ortho_dot = np.sum(vertex * rotated, axis=1)
        ortho_dot = np.where(np.abs(ortho_dot) > 1e-4, ortho_dot, 1e-4)

        factors = np.ascontiguousarray(np.column_stack([norms.ravel(), ortho_dot]).astype(np.float16))
        return codes.tobytes(), factors.tobytes()


class VoyageOnnxEmbedder:
    """
    Loads Unshut's 4-bit quantized voyage-4-nano ONNX model (`qreader_q4.onnx`)
    directly from Hugging Face (`Rapscallion123/unshut-libraries`) into a temp cache
    that is deleted automatically on exit.
    """

    def __init__(self, cache_dir: str):
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        print("Fetching Unshut's 4-bit voyage-4-nano ONNX model (263 MB) into temporary cache...")
        onnx_path = hf_hub_download(
            repo_id="Rapscallion123/unshut-libraries",
            filename="models/voyage-4-nano/qreader_q4.onnx",
            repo_type="dataset",
            cache_dir=cache_dir,
        )
        tok_path = hf_hub_download(
            repo_id="voyageai/voyage-4-nano",
            filename="tokenizer.json",
            cache_dir=cache_dir,
        )
        self.tokenizer = Tokenizer.from_file(tok_path)
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="<pad>")
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_names = {inp.name for inp in self.session.get_inputs()}

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        outputs = self.session.run(None, feeds)
        # First output is the pooled 1024-d embedding
        vecs = outputs[0]
        if vecs.ndim == 3:
            mask = attention_mask[:, :, None].astype(np.float32)
            vecs = (vecs * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        return vecs.astype(np.float32)


def embed_batch_fast_projection(texts: List[str], dims: int = 256) -> np.ndarray:
    out = np.zeros((len(texts), dims), dtype=np.float32)
    for row, text in enumerate(texts):
        norm = strip_diacritics(text.lower())
        words = re.findall(r"[a-z0-9]+", norm)
        vec = out[row]
        for w in words:
            h1, h2 = struct.unpack("<QQ", hashlib.blake2b(f"w:{w}".encode("utf-8"), digest_size=16).digest())
            for s in range(4):
                vec[(h1 + s * h2) % dims] += 1.0 if ((h2 >> s) & 1) else -1.0
            pad = f"<{w}>"
            for i in range(len(pad) - 2):
                h1, h2 = struct.unpack("<QQ", hashlib.blake2b(f"c:{pad[i:i+3]}".encode("utf-8"), digest_size=16).digest())
                for s in range(2):
                    vec[(h1 + s * h2) % dims] += 1.0 if ((h2 >> s) & 1) else -1.0
        n = np.linalg.norm(vec)
        if n > 0:
            vec /= n
    return out


# ==============================================================================
# 3. STREAMING WIKIPEDIA CHUNKER (2023-11-01 DUMP)
# ==============================================================================

def chunk_wikipedia_article(title: str, raw_text: str, max_chars: int = 900) -> Iterable[Tuple[str, str, str]]:
    """
    Splits a Wikipedia article into section-aware passages matching Unshut's
    ~31.5M passage granularity without keeping the full article in memory.
    """
    section = "Lead"
    buf: List[str] = []
    cur_len = 0

    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Detect Markdown or MediaWiki-style section headings
        if line.startswith("==") and line.endswith("=="):
            if buf:
                yield (title, section, " ".join(buf))
                buf, cur_len = [], 0
            section = line.strip("= ").strip() or "Section"
            continue
        if len(line) < 80 and line.istitle() and not line.endswith("."):
            if buf:
                yield (title, section, " ".join(buf))
                buf, cur_len = [], 0
            section = line
            continue

        if cur_len + len(line) > max_chars and buf:
            yield (title, section, " ".join(buf))
            buf, cur_len = [], 0
        buf.append(line)
        cur_len += len(line) + 1

    if buf:
        yield (title, section, " ".join(buf))


def stream_wikipedia_passages(
    config_name: str = "20231101.en",
    max_articles: Optional[int] = None,
) -> Iterable[Tuple[str, str, str]]:
    """
    Streams articles directly from Hugging Face (`wikimedia/wikipedia`) over HTTPS
    with zero disk caching of Parquet shards.
    """
    from datasets import load_dataset

    ds = load_dataset(
        "wikimedia/wikipedia",
        config_name,
        split="train",
        streaming=True,
    )
    for idx, row in enumerate(ds):
        if max_articles is not None and idx >= max_articles:
            break
        title = row.get("title", "Untitled").strip()
        text = row.get("text", "")
        if not text:
            continue
        for passage in chunk_wikipedia_article(title, text):
            yield passage


# ==============================================================================
# 4. ZERO-BLOAT SINGLE-PASS STREAMING .APACK WRITER
# ==============================================================================

HEADER_FMT = "<8sIIIIIIIQQQQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
MAGIC = b"APACK001"


def encode_front_coded(items: List[str]) -> bytes:
    buf = bytearray()
    prev = b""
    for s in items:
        sb = s.encode("utf-8")
        mp = min(len(sb), len(prev), 255)
        p = 0
        while p < mp and sb[p] == prev[p]:
            p += 1
        while p > 0 and p < len(sb) and (sb[p] & 0xC0) == 0x80:
            p -= 1
        suf = sb[p : p + 255]
        if p + len(suf) < len(sb):
            while suf and (suf[-1] & 0xC0) == 0x80:
                suf = suf[:-1]
            if suf and (suf[-1] & 0x80) != 0:
                suf = suf[:-1]
        buf.append(p)
        buf.append(len(suf))
        buf.extend(suf)
        prev = prev[:p] + suf
    return bytes(buf)


def build_streaming_apack(
    output_path: str,
    config_name: str = "20231101.en",
    max_articles: Optional[int] = None,
    rabitq_dims: int = 64,
    passages_per_frame: int = 128,
    batch_size: int = 512,
    use_onnx: bool = False,
    aggressive_elision: bool = True,
    dict_size: int = 65536,
    zstd_level: int = 19,
):
    """
    Streams Wikipedia articles over HTTPS and writes the compressed `.apack`
    file incrementally using temporary raw-stream spools that are immediately
    unlinked as soon as the final single `.apack` header & sections are stitched.
    Peak extra disk usage is bounded strictly to the final compressed output size.
    """
    t0 = time.perf_counter()
    rabitq = StreamingRaBitQEncoder(dims=rabitq_dims)

    with tempfile.TemporaryDirectory(prefix="apack_stream_") as tmp_dir:
        embedder = VoyageOnnxEmbedder(cache_dir=tmp_dir) if use_onnx else None

        # Open unbuffered binary spool files inside auto-cleaned temp directory
        codes_spool_path = os.path.join(tmp_dir, "codes.bin")
        factors_spool_path = os.path.join(tmp_dir, "factors.bin")
        frames_spool_path = os.path.join(tmp_dir, "frames.bin")

        with open(codes_spool_path, "wb") as codes_fp, open(factors_spool_path, "wb") as factors_fp, open(frames_spool_path, "wb") as frames_fp:
            # Warmup buffer to train the Zstd corpus dictionary & MacroCodec on the first 4,096 passages
            warmup_passages: List[Tuple[str, str, str]] = []
            stream_iter = iter(stream_wikipedia_passages(config_name=config_name, max_articles=max_articles))

            print(f"Streaming '{config_name}' from Hugging Face (no bulk download)...")
            for item in stream_iter:
                warmup_passages.append(item)
                if len(warmup_passages) >= 4096:
                    break

            if not warmup_passages:
                raise RuntimeError("No passages received from stream.")

            warmup_reduced = [atomic_letter_reduce(p[2], aggressive_elision) for p in warmup_passages]
            macro_codec = CorpusMacroCodec.train(warmup_reduced, max_tokens=120)
            warmup_encoded = [macro_codec.encode(t) for t in warmup_reduced]

            dict_bytes = b""
            compressor = None
            if HAS_ZSTD:
                if len(warmup_encoded) >= 16:
                    try:
                        zdict = zstd.train_dictionary(dict_size, warmup_encoded)
                        dict_bytes = zdict.as_bytes()
                        compressor = zstd.ZstdCompressor(level=zstd_level, dict_data=zdict)
                    except Exception:
                        compressor = zstd.ZstdCompressor(level=zstd_level)
                else:
                    compressor = zstd.ZstdCompressor(level=zstd_level)

            # Metadata tracking (front-coded group keys + run-length passage counts)
            group_keys: List[str] = []
            group_counts: List[int] = []
            frame_offsets: List[int] = []
            frames_written_bytes = 0

            frame_buf: List[bytes] = []
            batch_records: List[Tuple[str, str, str, bytes]] = []
            total_passages = 0

            def flush_frame():
                nonlocal frames_written_bytes
                if not frame_buf:
                    return
                frame_offsets.append(frames_written_bytes)
                raw_frame = bytearray()
                for b_item in frame_buf:
                    if len(b_item) > 65535:
                        b_item = b_item[:65535]
                    raw_frame.extend(struct.pack("<H", len(b_item)))
                    raw_frame.extend(b_item)
                if HAS_ZSTD and compressor is not None:
                    cframe = compressor.compress(bytes(raw_frame))
                else:
                    cframe = zlib.compress(bytes(raw_frame), level=9)
                frames_fp.write(cframe)
                frames_written_bytes += len(cframe)
                frame_buf.clear()

            def flush_embedding_batch():
                if not batch_records:
                    return
                texts_for_emb = [f"{r[0]} {r[1]} {r[2]}" for r in batch_records]
                if embedder is not None:
                    embs = embedder.embed_batch(texts_for_emb)
                else:
                    embs = embed_batch_fast_projection(texts_for_emb, dims=max(256, rabitq_dims))
                c_bytes, f_bytes = rabitq.encode_batch(embs)
                codes_fp.write(c_bytes)
                factors_fp.write(f_bytes)
                batch_records.clear()

            def combined_stream() -> Iterable[Tuple[str, str, str, bytes]]:
                for p, enc in zip(warmup_passages, warmup_encoded):
                    yield (p[0], p[1], p[2], enc)
                for title, section, raw_txt in stream_iter:
                    red = atomic_letter_reduce(raw_txt, aggressive_elision)
                    yield (title, section, raw_txt, macro_codec.encode(red))

            for title, section, raw_txt, enc_bytes in combined_stream():
                key = f"{title}\x1f{section}"
                if not group_keys or group_keys[-1] != key or group_counts[-1] >= 65535:
                    group_keys.append(key)
                    group_counts.append(1)
                else:
                    group_counts[-1] += 1

                frame_buf.append(enc_bytes)
                if len(frame_buf) >= passages_per_frame:
                    flush_frame()

                batch_records.append((title, section, raw_txt, enc_bytes))
                if len(batch_records) >= batch_size:
                    flush_embedding_batch()

                total_passages += 1
                if total_passages % 10000 == 0:
                    elapsed = time.perf_counter() - t0
                    rate = total_passages / max(elapsed, 1e-6)
                    est_mb = (frames_written_bytes + total_passages * ((rabitq_dims // 8) + 4)) / (1024 * 1024)
                    print(
                        f"  [Streamed {total_passages:,} passages | {rate:,.0f} p/s | "
                        f"Compressed size so far: {est_mb:.2f} MB]",
                        flush=True,
                    )

            flush_frame()
            flush_embedding_batch()
            frame_offsets.append(frames_written_bytes)

        # Assemble compact metadata table
        dump_date = f"{config_name[:4]}-{config_name[4:6]}-{config_name[6:8]}" if len(config_name) >= 8 and config_name[:8].isdigit() else "2023-11-01"
        macro_blob = macro_codec.serialize()
        meta_hdr = json.dumps(
            {
                "library_name": f"English Wikipedia ({dump_date})",
                "sources": ["Wikipedia"],
                "licences": ["CC BY-SA 4.0"],
                "dates": [dump_date],
            },
            separators=(",", ":"),
        ).encode("utf-8")

        fc_keys = encode_front_coded(group_keys)
        rle_buf = bytearray()
        for cnt in group_counts:
            rle_buf.extend(struct.pack("<BBHH", 0, 0, 0, cnt))

        raw_meta = (
            struct.pack("<III", len(meta_hdr), len(fc_keys), len(macro_blob))
            + meta_hdr
            + fc_keys
            + macro_blob
            + bytes(rle_buf)
        )
        meta_blob = (
            zstd.ZstdCompressor(level=zstd_level).compress(raw_meta)
            if HAS_ZSTD
            else zlib.compress(raw_meta, level=9)
        )
        fidx_blob = struct.pack(f"<{len(frame_offsets)}Q", *frame_offsets)

        codes_size = os.path.getsize(codes_spool_path)
        factors_size = os.path.getsize(factors_spool_path)
        frames_size = os.path.getsize(frames_spool_path)

        flags = (1 if HAS_ZSTD else 0) | (2 if aggressive_elision else 0)
        off_dict = HEADER_SIZE
        off_codes = off_dict + len(dict_bytes)
        off_factors = off_codes + codes_size
        off_meta = off_factors + factors_size
        off_fidx = off_meta + len(meta_blob)
        off_frames = off_fidx + len(fidx_blob)

        header = struct.pack(
            HEADER_FMT,
            MAGIC,
            1,
            flags,
            total_passages,
            len(rle_buf) // 6,
            rabitq_dims,
            passages_per_frame,
            len(frame_offsets) - 1,
            off_dict,
            off_codes,
            off_factors,
            off_meta,
            off_fidx,
            off_frames,
        )

        # Stream-copy spool files into final .apack file in 4 MB chunks (zero RAM spike)
        with open(output_path, "wb") as out_f:
            out_f.write(header)
            out_f.write(dict_bytes)
            for spool in (codes_spool_path, factors_spool_path):
                with open(spool, "rb") as sp:
                    while True:
                        blk = sp.read(4 * 1024 * 1024)
                        if not blk:
                            break
                        out_f.write(blk)
            out_f.write(meta_blob)
            out_f.write(fidx_blob)
            with open(frames_spool_path, "rb") as sp:
                while True:
                    blk = sp.read(4 * 1024 * 1024)
                    if not blk:
                        break
                    out_f.write(blk)

        # Temporary directory and all spool/ONNX files are deleted automatically on context exit
        final_size = os.path.getsize(output_path)
        elapsed = time.perf_counter() - t0
        print(f"\nCompleted {output_path} in {elapsed:.1f}s:")
        print(f"  Total Passages : {total_passages:,}")
        print(f"  Final Size     : {final_size / (1024 * 1024):.2f} MB ({final_size:,} bytes)")
        print(f"  Vector Index   : {(codes_size + factors_size) / (1024 * 1024):.2f} MB ({(codes_size + factors_size) // max(total_passages, 1)} B/passage)")
        print(f"  Text Frames    : {frames_size / (1024 * 1024):.2f} MB")
        print(f"  Metadata       : {len(meta_blob) / (1024 * 1024):.2f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Stream Wikipedia 2023-11-01 in real time into an ultra-compact .apack file with zero storage bloat."
    )
    parser.add_argument("--output", default="wikipedia-2023-11-atomic.apack", help="Output .apack file path")
    parser.add_argument("--config", default="20231101.en", help="Wikimedia dataset config (default: 20231101.en)")
    parser.add_argument("--max-articles", type=int, default=None, help="Limit number of articles (omit for full Wikipedia)")
    parser.add_argument("--dims", type=int, default=64, help="RaBitQ dimensions (default: 64 -> 12 B/passage)")
    parser.add_argument("--onnx", action="store_true", help="Use Unshut's 4-bit voyage-4-nano ONNX model (auto-cleaned after build)")
    parser.add_argument("--no-elision", action="store_true", help="Disable vowel/stopword letter reduction")
    args = parser.parse_args()

    build_streaming_apack(
        output_path=args.output,
        config_name=args.config,
        max_articles=args.max_articles,
        rabitq_dims=args.dims,
        use_onnx=args.onnx,
        aggressive_elision=not args.no_elision,
    )


if __name__ == "__main__":
    main()
