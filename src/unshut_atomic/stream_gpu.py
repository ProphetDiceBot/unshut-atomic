#!/usr/bin/env python3
"""
stream_wiki_to_apack_gpu.py — GPU-Accelerated Zero-Disk-Bloat Wikipedia Streamer & .apack Builder

Streams the exact 2023-11-01 English Wikipedia dataset (`wikimedia/wikipedia`, config
`20231101.en`) over HTTPS and accelerates neural embedding + RaBitQ orthogonal rotation
on your GPU (CUDA / DirectML / PyTorch FP16), cutting full-Wikipedia build time from
hours down to minutes while leaving zero raw dump files on disk.

Supports two GPU embedding backends (auto-detected, or selectable via --backend):
  1. `onnx-gpu`: Uses Unshut's exact `voyage-4-nano` ONNX model (`qreader_q4.onnx` or
     FP16 `voyageai/voyage-4-nano`) via `onnxruntime-gpu` (`CUDAExecutionProvider` /
     `DmlExecutionProvider`) with TF32 enabled.
  2. `torch-gpu`: Runs `voyageai/voyage-4-nano` natively in PyTorch `float16` / `bfloat16`
     with SDPA / FlashAttention on CUDA (highest throughput on NVIDIA RTX GPUs).

Dependencies (install for your GPU):
    pip install datasets huggingface_hub numpy zstandard
    # For NVIDIA CUDA (ONNX Runtime GPU):
    pip install onnxruntime-gpu tokenizers
    # OR for PyTorch GPU (FP16 native):
    pip install torch transformers --index-url https://download.pytorch.org/whl/cu124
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
# 1. LETTER REDUCTION & CORPUS MACRO-TOKENS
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

    def serialize(self) -> bytes:
        joined = "\n".join(self.vocab).encode("utf-8")
        return struct.pack("<H", len(self.vocab)) + joined


# ==============================================================================
# 2. GPU-ACCELERATED RABITQ QUANTIZER & NEURAL EMBEDDERS
# ==============================================================================

def generate_orthogonal_matrix(dims: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dims, dims)).astype(np.float32)
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs).astype(np.float32)


class GPURaBitQEncoder:
    """
    Runs orthogonal rotation & hypercube vertex inner-product calibration on GPU
    (via PyTorch CUDA if available, otherwise fast NumPy BLAS) and packs 64-d
    vectors into 12 bytes/passage (8 B binary code + 4 B FP16 corrective scalars).
    """

    def __init__(self, dims: int = 64, seed: int = 2026):
        assert dims % 8 == 0
        self.dims = dims
        self.inv_sqrt_d = 1.0 / math.sqrt(dims)
        rot_np = generate_orthogonal_matrix(dims, seed=seed)

        self.use_torch_cuda = False
        try:
            import torch
            if torch.cuda.is_available():
                self.torch = torch
                self.rot_gpu = torch.from_numpy(rot_np).cuda()
                self.use_torch_cuda = True
        except ImportError:
            pass

        self.rot_np = rot_np

    def encode_batch(self, embeddings: np.ndarray) -> Tuple[bytes, bytes]:
        if self.use_torch_cuda:
            torch = self.torch
            with torch.no_grad():
                x = torch.from_numpy(embeddings[:, : self.dims]).cuda(non_blocking=True).float()
                norms = torch.linalg.norm(x, dim=1, keepdim=True)
                unit = x / torch.clamp(norms, min=1e-8)
                rotated = unit @ self.rot_gpu
                bits_t = rotated > 0
                vertex = torch.where(bits_t, self.inv_sqrt_d, -self.inv_sqrt_d)
                ortho_dot = torch.clamp((vertex * rotated).sum(dim=1), min=1e-4)
                factors = torch.stack([norms.squeeze(1), ortho_dot], dim=1).half().cpu().numpy()
                bits = bits_t.cpu().numpy().astype(np.uint8)
                codes = np.ascontiguousarray(np.packbits(bits, axis=1))
                return codes.tobytes(), np.ascontiguousarray(factors).tobytes()

        sliced = embeddings[:, : self.dims].astype(np.float32)
        norms = np.linalg.norm(sliced, axis=1, keepdims=True)
        unit_vecs = sliced / np.where(norms > 1e-8, norms, 1.0)
        rotated = unit_vecs @ self.rot_np
        bits = (rotated > 0).astype(np.uint8)
        codes = np.ascontiguousarray(np.packbits(bits, axis=1))
        vertex = np.where(bits == 1, self.inv_sqrt_d, -self.inv_sqrt_d).astype(np.float32)
        ortho_dot = np.maximum(np.sum(vertex * rotated, axis=1), 1e-4)
        factors = np.ascontiguousarray(np.column_stack([norms.ravel(), ortho_dot]).astype(np.float16))
        return codes.tobytes(), factors.tobytes()


class GPUNeuralEmbedder:
    """
    Hardware-accelerated passage embedder for `voyage-4-nano` (1024-d Matryoshka).
    Automatically picks the fastest available GPU runtime:
      1. PyTorch CUDA (`float16` / `bfloat16`)
      2. ONNX Runtime GPU (`CUDAExecutionProvider` with TF32 or `DmlExecutionProvider` on Windows)
      3. Falls back cleanly to CPU if GPU runtime libraries are missing.
    """

    def __init__(self, cache_dir: str, backend: str = "auto", max_length: int = 384):
        self.max_length = max_length
        self.mode = None

        if backend in ("auto", "torch"):
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer

                if not torch.cuda.is_available():
                    if backend == "torch":
                        raise RuntimeError(
                            f"PyTorch CUDA backend requested, but torch.cuda.is_available() is False "
                            f"(torch {torch.__version__}, Python {sys.executable})."
                        )
                else:
                    gpu_name = torch.cuda.get_device_name(0)
                    print(f"[GPU] Using PyTorch CUDA ({gpu_name}) with FP16 for voyage-4-nano...")
                    self.torch = torch
                    self.tokenizer = AutoTokenizer.from_pretrained("voyageai/voyage-4-nano", cache_dir=cache_dir)
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                    self.model = AutoModel.from_pretrained(
                        "voyageai/voyage-4-nano",
                        dtype=dtype,
                        trust_remote_code=True,
                        cache_dir=cache_dir,
                    ).cuda().eval()
                    self.micro_batch_size: Optional[int] = None
                    self.mode = "torch"
                    return
            except Exception as e:
                if backend == "torch":
                    raise RuntimeError(f"PyTorch CUDA backend failed: {e}")

        if backend in ("auto", "onnx"):
            try:
                import onnxruntime as ort
                from huggingface_hub import hf_hub_download
                from tokenizers import Tokenizer

                avail = ort.get_available_providers()
                providers: List[Any] = []
                if "CUDAExecutionProvider" in avail:
                    providers.append(("CUDAExecutionProvider", {"use_tf32": 1}))
                    print("[GPU] Using ONNX Runtime CUDAExecutionProvider (TF32) for voyage-4-nano...")
                elif "DmlExecutionProvider" in avail:
                    providers.append("DmlExecutionProvider")
                    print("[GPU] Using ONNX Runtime DirectML (Windows GPU) for voyage-4-nano...")
                else:
                    print("[CPU] GPU ONNX provider not detected; running ONNX on CPU...")
                providers.append("CPUExecutionProvider")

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
                self.tokenizer.enable_truncation(max_length=max_length)
                self.tokenizer.enable_padding(pad_id=0, pad_token="<pad>")

                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.session = ort.InferenceSession(onnx_path, sess_options=sess_opts, providers=providers)
                self.input_names = {inp.name for inp in self.session.get_inputs()}
                self.mode = "onnx"
                return
            except Exception as e:
                if backend == "onnx":
                    raise RuntimeError(f"ONNX GPU backend failed: {e}")

        raise RuntimeError(
            "No neural runtime found. Install either `onnxruntime-gpu tokenizers` or `torch transformers`."
        )

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        # Voyage-4 retrieval document prefix
        prefixed = [f"Represent the document for retrieval: {t}" for t in texts]

        if self.mode == "torch":
            torch = self.torch
            step = self.micro_batch_size or len(prefixed)
            chunks: List[np.ndarray] = []
            idx = 0
            while idx < len(prefixed):
                sub = prefixed[idx : idx + step]
                try:
                    enc = self.tokenizer(
                        sub,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to("cuda", non_blocking=True)
                    with torch.no_grad():
                        out = self.model(**enc)
                        token_emb = out.last_hidden_state
                        mask = enc["attention_mask"].unsqueeze(-1).float()
                        pooled = (token_emb.float() * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
                        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                        chunks.append(pooled.cpu().numpy().astype(np.float32))
                    idx += len(sub)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if step <= 1:
                        raise
                    step = max(1, step // 2)
                    self.micro_batch_size = step
                    print(f"[GPU] CUDA OOM — automatically lowering micro-batch size to {step}...", flush=True)
            return np.vstack(chunks) if len(chunks) > 1 else chunks[0]

        encodings = self.tokenizer.encode_batch(prefixed)
        input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)
        feeds = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "token_type_ids" in self.input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        outputs = self.session.run(None, feeds)
        vecs = outputs[0]
        if vecs.ndim == 3:
            mask = attention_mask[:, :, None].astype(np.float32)
            vecs = (vecs * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return (vecs / np.where(norms > 1e-9, norms, 1.0)).astype(np.float32)


# ==============================================================================
# 3. STREAMING WIKIPEDIA CHUNKER & ZERO-BLOAT .APACK BUILDER
# ==============================================================================

def chunk_wikipedia_article(title: str, raw_text: str, max_chars: int = 900) -> Iterable[Tuple[str, str, str]]:
    section = "Lead"
    buf: List[str] = []
    cur_len = 0
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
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


def stream_wikipedia_passages(config_name: str = "20231101.en", max_articles: Optional[int] = None) -> Iterable[Tuple[str, str, str]]:
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", config_name, split="train", streaming=True)
    for idx, row in enumerate(ds):
        if max_articles is not None and idx >= max_articles:
            break
        title = row.get("title", "Untitled").strip()
        text = row.get("text", "")
        if text:
            yield from chunk_wikipedia_article(title, text)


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
        # Avoid splitting a multi-byte UTF-8 sequence at the prefix boundary
        while p > 0 and p < len(sb) and (sb[p] & 0xC0) == 0x80:
            p -= 1
        suf = sb[p : p + 255]
        # Avoid splitting a multi-byte UTF-8 sequence at the 255-byte suffix cap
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


def build_gpu_streaming_apack(
    output_path: str,
    config_name: str = "20231101.en",
    max_articles: Optional[int] = None,
    rabitq_dims: int = 64,
    passages_per_frame: int = 128,
    batch_size: int = 256,
    backend: str = "auto",
    aggressive_elision: bool = True,
    dict_size: int = 65536,
    zstd_level: int = 19,
):
    t0 = time.perf_counter()
    rabitq = GPURaBitQEncoder(dims=rabitq_dims)

    with tempfile.TemporaryDirectory(prefix="apack_gpu_") as tmp_dir:
        embedder = GPUNeuralEmbedder(cache_dir=tmp_dir, backend=backend)

        codes_spool = os.path.join(tmp_dir, "codes.bin")
        factors_spool = os.path.join(tmp_dir, "factors.bin")
        frames_spool = os.path.join(tmp_dir, "frames.bin")

        with open(codes_spool, "wb") as codes_fp, open(factors_spool, "wb") as factors_fp, open(frames_spool, "wb") as frames_fp:
            stream_iter = iter(stream_wikipedia_passages(config_name=config_name, max_articles=max_articles))
            warmup_passages: List[Tuple[str, str, str]] = []
            print(f"Streaming '{config_name}' over HTTPS (batch_size={batch_size})...")
            for item in stream_iter:
                warmup_passages.append(item)
                if len(warmup_passages) >= 4096:
                    break

            if not warmup_passages:
                raise RuntimeError("No passages received from Wikipedia stream.")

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

            group_keys: List[str] = []
            group_counts: List[int] = []
            frame_offsets: List[int] = []
            frames_written = 0

            frame_buf: List[bytes] = []
            batch_records: List[Tuple[str, str, str]] = []
            total_passages = 0

            def flush_frame():
                nonlocal frames_written
                if not frame_buf:
                    return
                frame_offsets.append(frames_written)
                raw_frame = bytearray()
                for b_item in frame_buf:
                    if len(b_item) > 65535:
                        b_item = b_item[:65535]
                    raw_frame.extend(struct.pack("<H", len(b_item)))
                    raw_frame.extend(b_item)
                cframe = (
                    compressor.compress(bytes(raw_frame))
                    if (HAS_ZSTD and compressor is not None)
                    else zlib.compress(bytes(raw_frame), level=9)
                )
                frames_fp.write(cframe)
                frames_written += len(cframe)
                frame_buf.clear()

            def flush_gpu_batch():
                if not batch_records:
                    return
                texts = [f"{r[0]} — {r[1]}: {r[2]}" for r in batch_records]
                embs = embedder.embed_batch(texts)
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

                batch_records.append((title, section, raw_txt))
                if len(batch_records) >= batch_size:
                    flush_gpu_batch()

                total_passages += 1
                if total_passages % 10000 == 0:
                    elapsed = time.perf_counter() - t0
                    rate = total_passages / max(elapsed, 1e-6)
                    est_mb = (frames_written + total_passages * ((rabitq_dims // 8) + 4)) / (1024 * 1024)
                    print(
                        f"  [GPU Streamed {total_passages:,} passages | {rate:,.0f} p/s | "
                        f"Compressed footprint: {est_mb:.2f} MB]",
                        flush=True,
                    )

            flush_frame()
            flush_gpu_batch()
            frame_offsets.append(frames_written)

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

        codes_size = os.path.getsize(codes_spool)
        factors_size = os.path.getsize(factors_spool)
        frames_size = os.path.getsize(frames_spool)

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

        with open(output_path, "wb") as out_f:
            out_f.write(header)
            out_f.write(dict_bytes)
            for spool in (codes_spool, factors_spool):
                with open(spool, "rb") as sp:
                    while True:
                        blk = sp.read(4 * 1024 * 1024)
                        if not blk:
                            break
                        out_f.write(blk)
                os.remove(spool)
            out_f.write(meta_blob)
            out_f.write(fidx_blob)
            with open(frames_spool, "rb") as sp:
                while True:
                    blk = sp.read(4 * 1024 * 1024)
                    if not blk:
                        break
                    out_f.write(blk)
            os.remove(frames_spool)

        final_size = os.path.getsize(output_path)
        elapsed = time.perf_counter() - t0
        print(f"\nCompleted {output_path} in {elapsed:.1f}s ({total_passages / max(elapsed, 1e-6):,.0f} passages/sec):")
        print(f"  Total Passages : {total_passages:,}")
        print(f"  Final Size     : {final_size / (1024 * 1024):.2f} MB ({final_size:,} bytes)")
        print(f"  Vector Index   : {(codes_size + factors_size) / (1024 * 1024):.2f} MB ({(codes_size + factors_size) // max(total_passages, 1)} B/passage)")
        print(f"  Text Frames    : {frames_size / (1024 * 1024):.2f} MB")
        print(f"  Metadata       : {len(meta_blob) / (1024 * 1024):.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="GPU-Accelerated Wikipedia Streamer -> .apack")
    parser.add_argument("--output", default="wikipedia-2023-11-atomic.apack", help="Output .apack file path")
    parser.add_argument("--config", default="20231101.en", help="Wikimedia dataset config (default: 20231101.en)")
    parser.add_argument("--max-articles", type=int, default=None, help="Limit number of articles (omit for full Wikipedia)")
    parser.add_argument("--batch-size", type=int, default=256, help="GPU embedding batch size (increase to 512-1024 for >=12GB VRAM)")
    parser.add_argument("--dims", type=int, default=64, help="RaBitQ dimensions (default: 64 -> 12 B/passage)")
    parser.add_argument("--backend", choices=["auto", "torch", "onnx"], default="auto", help="GPU runtime backend")
    parser.add_argument("--no-elision", action="store_true", help="Disable vowel/stopword letter reduction")
    args = parser.parse_args()

    build_gpu_streaming_apack(
        output_path=args.output,
        config_name=args.config,
        max_articles=args.max_articles,
        rabitq_dims=args.dims,
        batch_size=args.batch_size,
        backend=args.backend,
        aggressive_elision=not args.no_elision,
    )


if __name__ == "__main__":
    main()
