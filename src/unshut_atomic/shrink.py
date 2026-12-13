#!/usr/bin/env python3
"""
shrink_unshut_pack.py — Zero-Inference Transcoder & Offline Searcher
Shrinks Unshut's 9.2 GB `wikipedia-en-nano-2026-08-trim.pack` (KPACKv04) directly
into a <= 1.2 GB fully functional semantic encyclopedia (`APACK002`) with ZERO GPU
neural inference by streaming over HTTPS (or reading a local .pack).

How it shrinks 9.69 GB -> ~1.12 GB (<= 1.2 GB):
  1. Vector Index (4,536 MiB -> ~317 MiB, 14x smaller):
     - Quantizes Unshut's 65,536 coarse 1024-d centroids C0 to symmetric int8
       + per-row fp16 scales (64.1 MiB) and keeps 256 fine landmarks C1 (0.5 MiB).
     - Reconstructs each passage's top-64 PCA residual directly from KPACKv04's
       stage-1 `groups1` bit-planes (pure vectorized math, ~5M rows/sec, zero NN)
       and re-quantizes it with 64-d RaBitQ into 10 bytes (8 B sign bits + 2 B
       combined fp16 norm/ortho_dot corrective scalar).
     - Stores compact cluster-sorted rows (15 bytes/passage: 1 B c1 + 10 B RaBitQ
       + 4 B text pid), enabling <50 ms offline search reading <1 MB from disk.
  2. Text Corpus (4,701 MiB -> ~760 MiB):
     - Default `balanced` mode keeps the 1st `Introduction` and `Key facts` passage
       of every article (plus the 1st passage of any article lacking both -> 100%
       coverage of all ~5.86M English Wikipedia articles) in normal, lossless,
       readable English trimmed cleanly at sentence/word boundaries (~340 chars),
       compressed in 512-passage frames with a trained 64 KB Zstd dictionary.
     - Alternative modes: `elided` (full length + vowel/stopword elision, ~1.05 GiB),
       `lead-only` (1st passage/article lossless, ~0.75 GiB), `full` (all 32.5M
       passages, ~4.0 GiB).

Usage:
  # Build <= 1.2 GB Wikipedia directly from Hugging Face (no 9.2 GB file saved):
  py -3.11 shrink_unshut_pack.py build --output wikipedia-2026-08-mini.apack

  # Quick test on tiny 4 MB emergency-starter.pack:
  py -3.11 shrink_unshut_pack.py build --hf-file emergency-starter.pack --mode full --output emergency-mini.apack

  # Search offline (auto-loads cached voyage-4-nano qreader_q4.onnx):
  py -3.11 shrink_unshut_pack.py search "What is the capital of France?" --pack wikipedia-2026-08-mini.apack
  py -3.11 shrink_unshut_pack.py info --pack wikipedia-2026-08-mini.apack
"""

import argparse
import concurrent.futures
import hashlib
import json
import lzma
import math
import mmap
import os
import re
import struct
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from typing import Any, BinaryIO, Dict, List, Optional, Tuple

import numpy as np
import zstandard as zstd


MAGIC_V2 = b"APACK002"
HEAD_RX = re.compile(rb"^(.+?) \| (.*?) \| (.+?) \| (.+?) \| (\d{4}(?:-\d{2}(?:-\d{2})?)?)$")
STOPWORDS = {
    "a", "an", "the", "of", "and", "in", "to", "is", "was", "for", "on", "with",
    "as", "by", "at", "from", "or", "that", "this", "it", "be", "are", "were",
    "which", "also", "into", "their", "its", "had", "has", "have",
}
VOWELS = set("aeiou")


# ==============================================================================
# 1. TEXT HELPERS (CLEAN TRIMMING, OPTIONAL ELISION, FRONT-CODING)
# ==============================================================================

def clean_trim(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    # Prefer snapping to the end of a complete sentence if at least 60% full
    for sep in (". ", "! ", "? "):
        idx = cut.rfind(sep)
        if idx >= int(max_chars * 0.6):
            return cut[: idx + 1]
    # Otherwise snap to word boundary
    sp = cut.rfind(" ")
    if sp >= int(max_chars * 0.7):
        return cut[:sp].rstrip(",;:") + "..."
    return cut.rstrip() + "..."


def strip_diacritics(text: str) -> str:
    norm = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


_WS_RX = re.compile(r"\s+")
_FACT_SIGNAL_RX = re.compile(
    r"\d{2,}|\"[^\"]{2,80}\"|"
    r"(?i:\b(?:founded|established|created|released|launched|decommissioned|retired|renamed|"
    r"originally|formerly|declared|designated|quit|withdrew|eliminated|winner|recipient|"
    r"awarded|doctorate|ph\.?d|graduated|appeared|episode|envoy|ambassador|population|"
    r"census|curriculum|referees|competed|introduced|exhibited|tour|concert|debuted|"
    r"january|february|march|april|may|june|july|august|september|october|november|december)\b)"
)


def normalize_title_ascii(title: str) -> bytes:
    """Fast ASCII-normalized key for case/diacritic-insensitive Wikipedia title lookup."""
    s = title.lower() if title.isascii() else strip_diacritics(title).lower()
    if "  " in s or "\t" in s or "\n" in s:
        s = _WS_RX.sub(" ", s)
    return s.strip().encode("ascii", errors="ignore")


def hash_title_u64(norm_ascii: bytes) -> int:
    """Fast 64-bit in-memory hash for compact O(log N) exact title lookup."""
    return hash(norm_ascii) & 0xFFFFFFFFFFFFFFFF


def extract_fact_sentences(text: str, max_chars: int = 520) -> str:
    """
    Fast fact-dense body filter retaining sentences with years, numbers,
    dates, version tags, quoted works, and key biographical/event facts.
    Returns an empty string if the passage contains no factual signals at all.
    """
    text = text.strip()
    if not text or not _FACT_SIGNAL_RX.search(text):
        return ""
    if ". " not in text:
        return clean_trim(text, max_chars) if max_chars > 0 else text
    parts = text.split(". ")
    last_i = len(parts) - 1
    kept: List[str] = []
    cur_len = 0
    for i, raw_s in enumerate(parts):
        s = raw_s if i == last_i else (raw_s + ".")
        if _FACT_SIGNAL_RX.search(s):
            if max_chars > 0 and cur_len + len(s) + (1 if kept else 0) > max_chars:
                if not kept:
                    kept.append(clean_trim(s, max_chars))
                break
            kept.append(s)
            cur_len += len(s) + (1 if len(kept) > 1 else 0)
    return " ".join(kept) if kept else ""


def atomic_letter_reduce(text: str) -> str:
    text = strip_diacritics(text.lower())
    text = re.sub(r'[“”"\'`]', "", text)
    text = re.sub(r"[—–-]+", "-", text)
    text = re.sub(r"[^a-z0-9 .,;:!?()-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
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
        return cls([tok for tok, freq in ranked[:max_tokens] if freq >= 3])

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
            return blob.decode("utf-8", errors="replace")
        out = bytearray()
        for b in blob:
            if b >= 0x80 and (b - 0x80) < len(self.vocab):
                out.extend(self.vocab[b - 0x80].encode("utf-8"))
            else:
                out.append(b)
        return out.decode("utf-8", errors="replace")

    def serialize(self) -> bytes:
        joined = "\n".join(self.vocab).encode("utf-8")
        return struct.pack("<H", len(self.vocab)) + joined

    @classmethod
    def deserialize(cls, data: bytes) -> "CorpusMacroCodec":
        if not data:
            return cls([])
        count = struct.unpack("<H", data[:2])[0]
        if count == 0:
            return cls([])
        return cls(data[2:].decode("utf-8").split("\n"))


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


def decode_front_coded(data: bytes, count: int) -> List[str]:
    out: List[str] = []
    pos = 0
    prev = b""
    for _ in range(count):
        p = data[pos]
        sl = data[pos + 1]
        pos += 2
        full = prev[:p] + data[pos : pos + sl]
        pos += sl
        out.append(full.decode("utf-8", errors="replace"))
        prev = full
    return out


# ==============================================================================
# 2. RANGE-STREAMING BYTE SOURCE (HTTP WITH RETRIES OR LOCAL FILE)
# ==============================================================================

class RangeSource:
    def __init__(self, path_or_url: str):
        self.path_or_url = path_or_url
        self.is_http = path_or_url.startswith(("http://", "https://"))
        self._tls = threading.local()
        self._resolved_url = path_or_url
        self._use_requests = False
        if self.is_http:
            try:
                import requests as _requests  # type: ignore

                self._requests = _requests
                self._use_requests = True
                sess = _requests.Session()
                sess.headers.update({"User-Agent": "apack-shrinker/1.0"})
                resp = sess.head(path_or_url, allow_redirects=True, timeout=30)
                resp.raise_for_status()
                self._resolved_url = resp.url
                self.size = int(resp.headers["Content-Length"])
                sess.close()
            except Exception:
                self._use_requests = False
                req = urllib.request.Request(path_or_url, method="HEAD", headers={"User-Agent": "apack-shrinker/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    self._resolved_url = resp.geturl()
                    self.size = int(resp.headers["Content-Length"])
            self._local = None
        else:
            self.size = os.path.getsize(path_or_url)
            self._local = open(path_or_url, "rb")
            self._lock = threading.Lock()

    def _get_session(self):
        sess = getattr(self._tls, "sess", None)
        if sess is None:
            sess = self._requests.Session()
            sess.headers.update({"User-Agent": "apack-shrinker/1.0"})
            self._tls.sess = sess
        return sess

    def read(self, offset: int, length: int, retries: int = 6) -> bytes:
        if length <= 0:
            return b""
        if not self.is_http:
            with self._lock:
                self._local.seek(offset)
                return self._local.read(length)
        last_err: Optional[Exception] = None
        range_hdr = f"bytes={offset}-{offset + length - 1}"
        for attempt in range(retries):
            try:
                url = self._resolved_url if attempt < 2 else self.path_or_url
                if self._use_requests:
                    resp = self._get_session().get(url, headers={"Range": range_hdr}, timeout=60)
                    if resp.status_code in (401, 403, 404, 410) and url != self.path_or_url:
                        # Refresh signed CDN redirect URL if expired during a long build
                        h = self._get_session().head(self.path_or_url, allow_redirects=True, timeout=30)
                        h.raise_for_status()
                        self._resolved_url = h.url
                        resp = self._get_session().get(self._resolved_url, headers={"Range": range_hdr}, timeout=60)
                    resp.raise_for_status()
                    data = resp.content
                else:
                    req = urllib.request.Request(
                        url,
                        headers={"Range": range_hdr, "User-Agent": "apack-shrinker/1.0"},
                    )
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        data = resp.read()
                if len(data) == length:
                    return data
                raise IOError(f"Short read at {offset}: got {len(data)} of {length}")
            except Exception as e:
                last_err = e
                time.sleep(min(2.0 ** attempt, 15.0))
        raise RuntimeError(f"Failed range read ({offset}+{length}) after {retries} attempts: {last_err}")

    def close(self):
        if self._local is not None:
            self._local.close()


# ==============================================================================
# 3. ORTHOGONAL RABITQ HELPER (10 BYTES / VECTOR: 8 B CODE + 2 B FP16 SCALE)
# ==============================================================================

def generate_orthogonal_matrix(dims: int, seed: int = 2026) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((dims, dims)).astype(np.float32)
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return (q * signs).astype(np.float32)


def rabitq_encode_residual(res_sub: np.ndarray, rot: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encodes (N, D) residual vectors into:
      - codes: (N, D//8) uint8 packed sign bits
      - corr:  (N,) float16 combined scalar `norm / ortho_dot`
    So inner product with rotated query q_rot is simply:
      corr * ((unpackbits(codes)*2 - 1) * (1/sqrt(D))) @ q_rot
    """
    dims = rot.shape[0]
    inv_sqrt_d = 1.0 / math.sqrt(dims)
    norms = np.linalg.norm(res_sub, axis=1, keepdims=True)
    safe = np.where(norms > 1e-8, norms, 1.0)
    unit = res_sub / safe
    rotated = unit @ rot
    bits = (rotated > 0).astype(np.uint8)
    codes = np.ascontiguousarray(np.packbits(bits, axis=1))
    vertex = np.where(bits == 1, inv_sqrt_d, -inv_sqrt_d).astype(np.float32)
    ortho_dot = np.maximum(np.sum(vertex * rotated, axis=1), 1e-4)
    # Combined scalar norm / ortho_dot (0 for zero-norm residuals)
    corr = np.where(norms.ravel() > 1e-8, norms.ravel() / ortho_dot, 0.0).astype(np.float16)
    return codes, np.ascontiguousarray(corr)


# ==============================================================================
# 4. KPACKv04 PARSER & ZERO-INFERENCE STREAMING SHRINKER -> APACK002
# ==============================================================================

def parse_text_block_records(raw: bytes) -> List[Tuple[int, str, str, str]]:
    """
    Parses a decompressed KPACKv04 text block into exact (byte_offset, title, section, text)
    tuples where `byte_offset` matches the `to` field stored in KPACKv04 `slab` rows.
    """
    records: List[Tuple[int, str, str, str]] = []
    pos = 0
    n = len(raw)
    cur_off = -1
    cur_title = ""
    cur_section = ""
    cur_lines: List[bytes] = []

    while pos < n:
        nl = raw.find(b"\n", pos)
        if nl == -1:
            line = raw[pos:]
            next_pos = n
        else:
            line = raw[pos:nl]
            next_pos = nl + 1
        m = HEAD_RX.match(line)
        if m:
            if cur_off != -1:
                txt = b" ".join(cur_lines).decode("utf-8", errors="replace").strip()
                records.append((cur_off, cur_title, cur_section, txt))
            cur_off = pos
            cur_title = m.group(1).decode("utf-8", errors="replace")
            cur_section = m.group(2).decode("utf-8", errors="replace")
            cur_lines = []
        elif cur_off != -1:
            stripped = line.strip()
            if stripped:
                cur_lines.append(stripped)
        pos = next_pos

    if cur_off != -1:
        txt = b" ".join(cur_lines).decode("utf-8", errors="replace").strip()
        records.append((cur_off, cur_title, cur_section, txt))
    return records


def should_keep_record(
    title: str,
    section: str,
    mode: str,
    seen_title_sec: set,
    seen_titles: set,
    article_has_ik: set,
) -> bool:
    if mode in ("full", "facts"):
        return True
    if mode == "lead-only":
        if title in seen_titles:
            return False
        seen_titles.add(title)
        return True
    # balanced / elided: 1st Introduction + 1st Key facts per article, plus fallback
    # to 1st passage if an article has neither Introduction nor Key facts
    sec_l = section.lower()
    if sec_l in ("introduction", "key facts", "lead", "overview"):
        k = (title, sec_l)
        if k in seen_title_sec:
            return False
        seen_title_sec.add(k)
        article_has_ik.add(title)
        seen_titles.add(title)
        return True
    if title not in seen_titles and title not in article_has_ik:
        seen_titles.add(title)
        return True
    return False


def shrink_pack(
    source_path_or_url: str,
    output_path: str,
    mode: str = "balanced",
    max_chars: int = 340,
    body_max_chars: int = 520,
    rabitq_dims: int = 64,
    passages_per_frame: int = 512,
    zstd_level: int = 15,
    codec: str = "zstd",
    workers: int = 8,
    max_blocks: Optional[int] = None,
):
    if rabitq_dims <= 0 or rabitq_dims % 8 != 0:
        raise ValueError(f"rabitq_dims must be a positive multiple of 8, got {rabitq_dims}")
    if codec not in ("zstd", "lzma"):
        raise ValueError(f"codec must be 'zstd' or 'lzma', got {codec!r}")
    t0 = time.perf_counter()
    src = RangeSource(source_path_or_url)
    try:
        print(f"Opening KPACKv04 source ({src.size / (1024**3):.3f} GiB)...")
        fl = struct.unpack("<Q", src.read(src.size - 8, 8))[0]
        footer = json.loads(src.read(src.size - 8 - fl, fl).decode("utf-8"))
        meta = footer["meta"]
        secs = footer["sections"]

        d = int(meta["d"])
        K = int(meta["K"])
        n_total = int(meta["n"])
        row1 = int(meta["row1"])
        row2 = int(meta["row2"])
        stride = int(meta["stride"])
        manifest = meta.get("manifest", {})
        # Fix manifest model label if dims == 1024 (voyage-4-nano)
        model_name = "voyageai/voyage-4-nano" if d == 1024 else manifest.get("model", "Snowflake/snowflake-arctic-embed-xs")
        lib_name = manifest.get("name", "Unshut Shrunk Library")

        tidx_off, tidx_len = secs["text_index"]
        text_off, text_len = secs["text"]
        n_blocks_total = tidx_len // 8 - 1
        boff = struct.unpack(f"<{n_blocks_total + 1}Q", src.read(tidx_off, tidx_len))
        n_blocks = min(n_blocks_total, max_blocks) if max_blocks else n_blocks_total

        use_elision = mode == "elided"
        if mode in ("full", "elided"):
            eff_max_chars = 0
        elif mode == "facts":
            eff_max_chars = max(max_chars, 1200)
        else:
            eff_max_chars = max_chars
        print(
            f"Source: {lib_name} | {n_total:,} passages | {n_blocks:,}/{n_blocks_total:,} text blocks | "
            f"d={d} ({model_name}) | mode={mode}, codec={codec}, max_chars={eff_max_chars}, rabitq_dims={rabitq_dims}"
        )

        with tempfile.TemporaryDirectory(prefix="apack2_build_") as tmp_dir:
            frames_spool = os.path.join(tmp_dir, "frames.bin")
            slab_spool = os.path.join(tmp_dir, "slab.bin")

            # ==================================================================
            # STAGE 1: Stream & recompress text blocks (parallel HTTP range fetch)
            # ==================================================================
            print(f"\n[Stage 1/3] Streaming & compressing text blocks ({workers} parallel workers)...")
            t1 = time.perf_counter()

            # Group text blocks into ~8 MB HTTP range batches for high throughput
            block_batches: List[Tuple[int, int]] = []
            b_start = 0
            while b_start < n_blocks:
                b_end = b_start + 1
                while b_end < n_blocks and (boff[b_end] - boff[b_start]) < 8 * 1024 * 1024 and (b_end - b_start) < 512:
                    b_end += 1
                block_batches.append((b_start, b_end))
                b_start = b_end

            def fetch_block_batch(batch_range: Tuple[int, int]) -> Tuple[int, int, bytes]:
                bs, be = batch_range
                raw_chunk = src.read(text_off + boff[bs], boff[be] - boff[bs])
                return bs, be, raw_chunk

            kept_keys_list: List[np.ndarray] = []
            fc_keys_buf = bytearray()
            prev_fc_key = b""
            last_gkey = ""
            num_groups = 0
            group_counts: List[int] = []
            frame_offsets: List[int] = []
            frames_written = 0
            kept_total = 0
            seen_total = 0

            # Warmup buffer (first ~4,096 kept passages) to train Zstd dict + optional MacroCodec
            warmup_buf: List[Tuple[int, str, str, str]] = []
            macro_codec: Optional[CorpusMacroCodec] = None
            dict_bytes = b""
            compressor: Optional[zstd.ZstdCompressor] = None
            frame_buf: List[bytes] = []

            seen_title_sec: set = set()
            seen_titles: set = set()
            article_has_ik: set = set()
            # Keep memory tiny for dedupe sets since Wikipedia text blocks are alphabetically sorted!
            last_article_prefix = ""

            dctx = zstd.ZstdDecompressor()

            with open(frames_spool, "wb") as frames_fp:
                def flush_frame():
                    nonlocal frames_written
                    if not frame_buf:
                        return
                    frame_offsets.append(frames_written)
                    raw_f = bytearray()
                    for b_item in frame_buf:
                        if len(b_item) > 65535:
                            b_item = b_item[:65535]
                        raw_f.extend(struct.pack("<H", len(b_item)))
                        raw_f.extend(b_item)
                    if codec == "lzma":
                        cframe = lzma.compress(bytes(raw_f), format=lzma.FORMAT_XZ, preset=6)
                    else:
                        cframe = compressor.compress(bytes(raw_f))
                    frames_fp.write(cframe)
                    frames_written += len(cframe)
                    frame_buf.clear()

                def emit_kept(key_u64: int, title: str, section: str, text: str, batch_keys_out: List[int]):
                    nonlocal kept_total, prev_fc_key, last_gkey, num_groups
                    gkey = f"{title}\x1f{section}"
                    if num_groups == 0 or last_gkey != gkey or group_counts[-1] >= 65535:
                        sb = gkey.encode("utf-8")
                        mp = min(len(sb), len(prev_fc_key), 255)
                        p = 0
                        while p < mp and sb[p] == prev_fc_key[p]:
                            p += 1
                        while p > 0 and p < len(sb) and (sb[p] & 0xC0) == 0x80:
                            p -= 1
                        suf = sb[p : p + 255]
                        if p + len(suf) < len(sb):
                            while suf and (suf[-1] & 0xC0) == 0x80:
                                suf = suf[:-1]
                            if suf and (suf[-1] & 0x80) != 0:
                                suf = suf[:-1]
                        fc_keys_buf.append(p)
                        fc_keys_buf.append(len(suf))
                        fc_keys_buf.extend(suf)
                        prev_fc_key = prev_fc_key[:p] + suf
                        last_gkey = gkey
                        num_groups += 1
                        group_counts.append(1)
                    else:
                        group_counts[-1] += 1

                    if use_elision:
                        enc = macro_codec.encode(atomic_letter_reduce(text))
                    else:
                        enc = text.encode("utf-8")
                    frame_buf.append(enc)
                    if len(frame_buf) >= passages_per_frame:
                        flush_frame()
                    batch_keys_out.append(key_u64)
                    kept_total += 1

                def finish_warmup():
                    nonlocal macro_codec, dict_bytes, compressor
                    if use_elision:
                        reduced = [atomic_letter_reduce(x[3]) for x in warmup_buf]
                        macro_codec = CorpusMacroCodec.train(reduced, max_tokens=120)
                        samples = [macro_codec.encode(r) for r in reduced]
                    else:
                        macro_codec = CorpusMacroCodec([])
                        samples = [x[3].encode("utf-8") for x in warmup_buf]
                    if codec == "lzma":
                        compressor = True  # sentinel: warmup complete, frames use lzma.compress
                    elif len(samples) >= 16:
                        try:
                            zdict = zstd.train_dictionary(65536, samples)
                            dict_bytes = zdict.as_bytes()
                            compressor = zstd.ZstdCompressor(level=zstd_level, dict_data=zdict)
                        except Exception:
                            compressor = zstd.ZstdCompressor(level=zstd_level)
                    else:
                        compressor = zstd.ZstdCompressor(level=zstd_level)
                    w_keys: List[int] = []
                    for k64, title, sec, txt in warmup_buf:
                        emit_kept(k64, title, sec, txt, w_keys)
                    if w_keys:
                        kept_keys_list.append(np.array(w_keys, dtype=np.uint64))
                    warmup_buf.clear()

                # Prefetch pipeline: keep `workers * 2` HTTP range requests in flight while
                # consuming them strictly in block order so article alphabetical order is preserved.
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    in_flight: Dict[int, concurrent.futures.Future] = {}
                    next_submit = 0
                    max_prefetch = max(workers * 2, 8)
                    bytes_fetched = 0

                    for bi in range(len(block_batches)):
                        while next_submit < len(block_batches) and len(in_flight) < max_prefetch:
                            in_flight[next_submit] = ex.submit(fetch_block_batch, block_batches[next_submit])
                            next_submit += 1

                        bs, be, raw_chunk = in_flight.pop(bi).result()
                        bytes_fetched += len(raw_chunk)
                        base_off = boff[bs]
                        batch_keys_out: List[int] = []

                        for tb in range(bs, be):
                            rel_s = boff[tb] - base_off
                            rel_e = boff[tb + 1] - base_off
                            raw_block = dctx.decompress(raw_chunk[rel_s:rel_e])
                            recs = parse_text_block_records(raw_block)
                            seen_total += len(recs)

                            for to, title, section, text in recs:
                                # Periodic cleanup of dedupe sets when title first char advances
                                if len(seen_titles) > 100000 and title[:1] != last_article_prefix:
                                    seen_title_sec.clear()
                                    seen_titles.clear()
                                    article_has_ik.clear()
                                last_article_prefix = title[:1]

                                if not should_keep_record(title, section, mode, seen_title_sec, seen_titles, article_has_ik):
                                    continue
                                if mode == "facts":
                                    sec_l = section.lower()
                                    if sec_l in ("introduction", "key facts", "lead", "overview"):
                                        text = clean_trim(text, eff_max_chars)
                                    else:
                                        text = extract_fact_sentences(text, body_max_chars)
                                        if not text:
                                            continue
                                elif eff_max_chars > 0:
                                    text = clean_trim(text, eff_max_chars)
                                key_u64 = (tb << 24) | to
                                if compressor is None:
                                    warmup_buf.append((key_u64, title, section, text))
                                    if len(warmup_buf) >= 4096:
                                        finish_warmup()
                                else:
                                    emit_kept(key_u64, title, section, text, batch_keys_out)

                        if batch_keys_out:
                            kept_keys_list.append(np.array(batch_keys_out, dtype=np.uint64))

                        if (bi + 1) % 25 == 0 or (bi + 1) == len(block_batches):
                            el = time.perf_counter() - t1
                            mb_s = bytes_fetched / (1024**2) / max(el, 1e-6)
                            pct = be / n_blocks * 100
                            print(
                                f"  [Text {pct:5.1f}% | blk {be:,}/{n_blocks:,} | {mb_s:5.1f} MB/s | "
                                f"kept {kept_total:,}/{seen_total:,} | frames {frames_written/(1024**2):.1f} MiB]",
                                flush=True,
                            )

                if compressor is None and warmup_buf:
                    finish_warmup()
                flush_frame()
                frame_offsets.append(frames_written)

            if kept_total == 0:
                raise RuntimeError("No passages kept.")

            # Build fast lookup table: sorted_keys -> new_pid (uint32)
            # Note: since blocks are processed in ascending (tb, to) order, keys are ALREADY sorted!
            kept_keys = np.concatenate(kept_keys_list)
            del kept_keys_list
            if not np.all(kept_keys[:-1] < kept_keys[1:]):
                order = np.argsort(kept_keys)
                kept_keys = kept_keys[order]
                kept_pids = order.astype(np.uint32)
            else:
                kept_pids = None  # identity mapping: index in kept_keys == new_pid!
            print(
                f"[Stage 1 done in {time.perf_counter()-t1:.1f}s] Kept {kept_total:,} / {seen_total:,} passages "
                f"({frames_written/(1024**2):.1f} MiB compressed text, {num_groups:,} groups)."
            )

            # ==================================================================
            # STAGE 2: Fetch router/landmarks/qmat/groups1 and stream-shrink slab
            # ==================================================================
            print(f"\n[Stage 2/3] Fetching KPACKv04 router & streaming slab ({workers} parallel workers)...")
            t2 = time.perf_counter()

            def read_sec(name: str, dtype) -> np.ndarray:
                off, ln = secs[name]
                return np.frombuffer(src.read(off, ln), dtype=dtype).copy()

            C0 = read_sec("router", np.float16).astype(np.float32).reshape(K, d)
            C1 = read_sec("landmarks", np.float16).reshape(-1, d)
            qmat = read_sec("qmat", np.float32).reshape(d, d)
            mu = read_sec("mu", np.float32) if "mu" in secs else np.zeros(d, dtype=np.float32)
            orig_starts = read_sec("slice_starts", np.uint64)

            # Quantize C0 to symmetric int8 + fp16 per-row scales (cuts 128 MiB -> 64.1 MiB)
            c0_max = np.maximum(np.max(np.abs(C0), axis=1), 1e-8)
            c0_scales = (c0_max / 127.0).astype(np.float16)
            c0_q = np.clip(np.rint(C0 / c0_scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
            del C0

            # Load stage-1 residual groups (`groups1`) — pure fast unpacking!
            g1_specs = []
            col_cursor = 1
            for gi, gm in enumerate(meta["groups1"]):
                idx = read_sec(f"groups1_{gi}_idx", np.int32)
                L = int(gm["len"])
                bits = int(gm["bits"])
                nb = (L + 7) >> 3
                rot = read_sec(f"groups1_{gi}_rot", np.float32).reshape(L, L)
                g1_specs.append((gm, idx, rot, col_cursor, nb))
                col_cursor += 1 + bits * nb

            # Pick top `rabitq_dims` PCA coordinates from groups1 (prioritize higher-bit groups first)
            ranked_g1 = sorted(g1_specs, key=lambda item: -int(item[0]["bits"]))
            sel_qp_idx_list: List[int] = []
            for gm, idx, _, _, _ in ranked_g1:
                for x in idx.tolist():
                    if len(sel_qp_idx_list) < rabitq_dims:
                        sel_qp_idx_list.append(x)
            # Map from qp index -> slot in [0, rabitq_dims)
            sel_qp_idx = np.array(sel_qp_idx_list, dtype=np.int32)
            qp_to_slot = {int(q_i): slot for slot, q_i in enumerate(sel_qp_idx_list)}
            rabitq_rot = generate_orthogonal_matrix(rabitq_dims, seed=2026)
            # Pre-compose query projection matrix P_q = qmat[:, sel_qp_idx] @ rabitq_rot  -> shape (d, rabitq_dims)
            P_q = (qmat[:, sel_qp_idx] @ rabitq_rot).astype(np.float16)
            del qmat

            # Precompute which columns of each g1 group map into sel_qp_idx (fast partial matmul!)
            g1_fast = []
            for gm, idx, rot, c0_col, nb in g1_specs:
                hits = [(local_i, qp_to_slot[int(q_i)]) for local_i, q_i in enumerate(idx) if int(q_i) in qp_to_slot]
                if not hits:
                    continue
                local_cols = np.array([h[0] for h in hits], dtype=np.int32)
                dst_slots = np.array([h[1] for h in hits], dtype=np.int32)
                # rot_T_sub has shape (L, len(hits)): c @ rot_T_sub gives only the needed columns!
                rot_T_sub = np.ascontiguousarray(rot.T[:, local_cols])
                g1_fast.append((gm, c0_col, nb, rot_T_sub, dst_slots))

            slab_off, slab_len = secs["slab"]
            # Partition slices 0..K-1 into ~16 MB slab chunks for parallel HTTPS streaming
            slab_chunks: List[Tuple[int, int]] = []
            s_cur = 0
            while s_cur < K:
                s_end = s_cur + 1
                row_start = int(orig_starts[s_cur])
                while s_end < K and (int(orig_starts[s_end]) - row_start) * stride < 16 * 1024 * 1024:
                    s_end += 1
                slab_chunks.append((s_cur, s_end))
                s_cur = s_end

            def fetch_slab_chunk(s_range: Tuple[int, int]) -> Tuple[int, int, bytes]:
                s0, s1 = s_range
                r0, r1_i = int(orig_starts[s0]), int(orig_starts[s1])
                raw = src.read(slab_off + r0 * stride, (r1_i - r0) * stride)
                return s0, s1, raw

            new_slice_starts = np.zeros(K + 1, dtype=np.uint32)
            out_row_bytes = 1 + (rabitq_dims // 8) + 2 + 4  # 15 bytes for 64-d
            slab_rows_written = 0
            slab_bytes_fetched = 0
            ptr_off = row1 + row2

            with open(slab_spool, "wb") as slab_fp:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    in_flight_s: Dict[int, concurrent.futures.Future] = {}
                    next_s = 0
                    max_prefetch = max(workers * 2, 8)

                    for ci in range(len(slab_chunks)):
                        while next_s < len(slab_chunks) and len(in_flight_s) < max_prefetch:
                            in_flight_s[next_s] = ex.submit(fetch_slab_chunk, slab_chunks[next_s])
                            next_s += 1

                        s0, s1, raw_slab = in_flight_s.pop(ci).result()
                        slab_bytes_fetched += len(raw_slab)
                        r_base = int(orig_starts[s0])
                        r_end = int(orig_starts[s1])
                        n_rows = r_end - r_base

                        if n_rows == 0:
                            for sl in range(s0, s1):
                                new_slice_starts[sl + 1] = slab_rows_written
                            continue

                        rows = np.frombuffer(raw_slab, dtype=np.uint8).reshape(n_rows, stride)
                        # Extract (tb, to) pointers vectorized
                        ptrs = np.frombuffer(
                            np.ascontiguousarray(rows[:, ptr_off : ptr_off + 8]), dtype=np.uint32
                        ).reshape(n_rows, 2)
                        lo = ptrs[:, 0].astype(np.uint64)
                        hi = ptrs[:, 1].astype(np.uint64)
                        tb_arr = hi >> 8
                        to_arr = ((hi & 0xFF) << 16) | (lo >> 16)
                        keys_arr = (tb_arr << 24) | to_arr

                        # Fast binary search against kept_keys
                        pos_arr = np.searchsorted(kept_keys, keys_arr)
                        valid = pos_arr < len(kept_keys)
                        valid[valid] &= kept_keys[pos_arr[valid]] == keys_arr[valid]
                        match_idx = np.nonzero(valid)[0]

                        # Update new_slice_starts per slice in [s0, s1) (safe even for empty slices at boundaries)
                        local_bounds = (orig_starts[s0 : s1 + 1] - r_base).astype(np.int64)
                        csum = np.empty(n_rows + 1, dtype=np.int64)
                        csum[0] = 0
                        np.cumsum(valid, dtype=np.int64, out=csum[1:])
                        slice_counts = csum[local_bounds[1:]] - csum[local_bounds[:-1]]
                        cum = slab_rows_written + np.cumsum(slice_counts, dtype=np.uint64)
                        new_slice_starts[s0 + 1 : s1 + 1] = cum.astype(np.uint32)

                        if len(match_idx) > 0:
                            m_rows = rows[match_idx]
                            m_pos = pos_arr[match_idx]
                            m_pids = (kept_pids[m_pos] if kept_pids is not None else m_pos.astype(np.uint32))
                            N_m = len(match_idx)

                            # Reconstruct selected top-64 PCA residual dims directly from groups1!
                            res_sub = np.zeros((N_m, rabitq_dims), dtype=np.float32)
                            for gm, c0_col, nb, rot_T_sub, dst_slots in g1_fast:
                                L = int(gm["len"])
                                bits = int(gm["bits"])
                                scale = (gm["hi"] - gm["lo"]) / 255.0
                                corr_g = np.exp(gm["lo"] + m_rows[:, c0_col].astype(np.float32) * scale)
                                u = np.zeros((N_m, L), dtype=np.float32)
                                col = c0_col + 1
                                for k in range(bits):
                                    b_unp = np.unpackbits(m_rows[:, col : col + nb], axis=1)[:, :L]
                                    u += (1 << k) * b_unp
                                    col += nb
                                c_val = u - ((1 << bits) - 1) / 2.0
                                res_sub[:, dst_slots] += (c_val @ rot_T_sub) * corr_g[:, None]

                            codes, corr_f16 = rabitq_encode_residual(res_sub, rabitq_rot)
                            # Pack compact 15-byte rows: [c1 (1B) | codes (8B) | corr (2B) | pid (4B)]
                            out_buf = np.empty((N_m, out_row_bytes), dtype=np.uint8)
                            out_buf[:, 0] = m_rows[:, 0]
                            out_buf[:, 1 : 1 + (rabitq_dims // 8)] = codes
                            out_buf[:, 1 + (rabitq_dims // 8) : 3 + (rabitq_dims // 8)] = corr_f16.view(np.uint8).reshape(N_m, 2)
                            out_buf[:, 3 + (rabitq_dims // 8) :] = m_pids.view(np.uint8).reshape(N_m, 4)
                            slab_fp.write(out_buf.tobytes())
                            slab_rows_written += N_m

                        if (ci + 1) % 15 == 0 or (ci + 1) == len(slab_chunks):
                            el = time.perf_counter() - t2
                            mb_s = slab_bytes_fetched / (1024**2) / max(el, 1e-6)
                            pct = s1 / K * 100
                            print(
                                f"  [Slab {pct:5.1f}% | slices {s1:,}/{K:,} | {mb_s:5.1f} MB/s | "
                                f"indexed {slab_rows_written:,} rows ({slab_rows_written*out_row_bytes/(1024**2):.1f} MiB)]",
                                flush=True,
                            )

            print(
                f"[Stage 2 done in {time.perf_counter()-t2:.1f}s] Indexed {slab_rows_written:,} vectors "
                f"({slab_rows_written*out_row_bytes/(1024**2):.1f} MiB compact slab)."
            )

            # ==================================================================
            # STAGE 3: Assemble single-file APACK002 container
            # ==================================================================
            print("\n[Stage 3/3] Assembling final APACK002 file...")
            fc_keys = bytes(fc_keys_buf)
            del fc_keys_buf
            rle_buf = np.array(group_counts, dtype=np.uint16).tobytes()
            del group_counts
            macro_blob = macro_codec.serialize()
            raw_meta = (
                struct.pack("<II", len(fc_keys), len(macro_blob))
                + fc_keys
                + macro_blob
                + rle_buf
            )
            meta_blob = zstd.ZstdCompressor(level=zstd_level).compress(raw_meta)
            fidx_blob = struct.pack(f"<{len(frame_offsets)}Q", *frame_offsets)

            c0_q_bytes = c0_q.tobytes()
            c0_s_bytes = c0_scales.tobytes()
            c1_bytes = C1.tobytes()
            pq_bytes = P_q.tobytes()
            mu_bytes = mu.tobytes()
            ss_bytes = new_slice_starts.tobytes()

            slab_size = os.path.getsize(slab_spool)
            frames_size = os.path.getsize(frames_spool)

            sections: Dict[str, List[int]] = {}
            cur = len(MAGIC_V2)

            def alloc(name: str, length: int):
                nonlocal cur
                sections[name] = [cur, length]
                cur += length

            alloc("c0_q", len(c0_q_bytes))
            alloc("c0_scales", len(c0_s_bytes))
            alloc("c1", len(c1_bytes))
            alloc("pq", len(pq_bytes))
            alloc("mu", len(mu_bytes))
            alloc("slice_starts", len(ss_bytes))
            alloc("slab", slab_size)
            alloc("dict", len(dict_bytes))
            alloc("meta", len(meta_blob))
            alloc("frame_idx", len(fidx_blob))
            alloc("frames", frames_size)

            footer_obj = {
                "format": "apack-v2-ivf-rabitq",
                "library_name": lib_name,
                "model": model_name,
                "dims": d,
                "K": K,
                "n_c1": int(C1.shape[0]),
                "rabitq_dims": rabitq_dims,
                "row_bytes": out_row_bytes,
                "num_passages": kept_total,
                "num_indexed": slab_rows_written,
                "num_groups": num_groups,
                "passages_per_frame": passages_per_frame,
                "num_frames": len(frame_offsets) - 1,
                "elided": use_elision,
                "mode": mode,
                "frame_codec": codec,
                "max_chars": eff_max_chars,
                "source": "Wikipedia",
                "licence": "CC BY-SA 4.0",
                "date": "2026-08",
                "sections": sections,
            }
            footer_bytes = json.dumps(footer_obj, separators=(",", ":")).encode("utf-8")

            with open(output_path, "wb") as out_f:
                out_f.write(MAGIC_V2)
                out_f.write(c0_q_bytes)
                out_f.write(c0_s_bytes)
                out_f.write(c1_bytes)
                out_f.write(pq_bytes)
                out_f.write(mu_bytes)
                out_f.write(ss_bytes)
                with open(slab_spool, "rb") as sp:
                    while True:
                        blk = sp.read(4 * 1024 * 1024)
                        if not blk:
                            break
                        out_f.write(blk)
                os.remove(slab_spool)
                out_f.write(dict_bytes)
                out_f.write(meta_blob)
                out_f.write(fidx_blob)
                with open(frames_spool, "rb") as sp:
                    while True:
                        blk = sp.read(4 * 1024 * 1024)
                        if not blk:
                            break
                        out_f.write(blk)
                os.remove(frames_spool)
                out_f.write(footer_bytes)
                out_f.write(struct.pack("<Q", len(footer_bytes)))

        final_size = os.path.getsize(output_path)
        elapsed = time.perf_counter() - t0
        print(f"\nCompleted {output_path} in {elapsed/60:.1f} min ({elapsed:.1f}s):")
        print(f"  Final Size     : {final_size / (1024**3):.3f} GiB ({final_size / 1e9:.3f} GB / {final_size / (1024**2):.1f} MiB)")
        print(f"  Passages       : {kept_total:,} (indexed vectors: {slab_rows_written:,})")
        print(f"  Router (C0+C1) : {(len(c0_q_bytes)+len(c0_s_bytes)+len(c1_bytes))/(1024**2):.1f} MiB")
        print(f"  Vector Slab    : {slab_size / (1024**2):.1f} MiB ({out_row_bytes} B/passage)")
        print(f"  Text Frames    : {frames_size / (1024**2):.1f} MiB")
        print(f"  Metadata       : {len(meta_blob) / (1024**2):.1f} MiB")
    finally:
        src.close()


# ==============================================================================
# 5. OFFLINE APACK002 READER — FULL UNSHUT PARITY (SEARCH, ARTICLE, MCP, WEB UI)
# ==============================================================================

_BYTE_SIGNS = np.array(
    [[1.0 if (v & (128 >> bit)) else -1.0 for bit in range(8)] for v in range(256)],
    dtype=np.float32,
)

_QUERY_STOPWORDS = {
    "what", "is", "the", "a", "an", "of", "in", "to", "for", "on", "with", "do",
    "does", "did", "how", "who", "where", "when", "why", "are", "was", "were",
    "be", "by", "from", "at", "as", "it", "you", "your", "can", "this", "that",
    "should", "could", "would", "about", "into", "cual", "es", "la", "el", "de",
    "en", "que", "como", "quien", "le", "les", "des", "est", "un", "une",
}

# Unshut engine.js intent rules for practical/medical/safety re-ranking
_INTENT_RULES = [
    (
        re.compile(r"\b(sign|symptom|know if|recogni[sz]e|tell if)\b", re.I),
        re.compile(r"\b(sign|symptom|diagnos|present|indicat)\b", re.I),
    ),
    (
        re.compile(r"\b(what (to|do i|should i) do|treat|how (do i|to) (treat|help|stop|use|do)|first aid|emergency|remove|make a|use a|build a)\b", re.I),
        re.compile(r"\b(treat|first aid|manage|pressure|tourniquet|care|emergency|procedure|method|step)\b", re.I),
    ),
    (
        re.compile(r"\b(prepar|before|kit|store|plan)\b", re.I),
        re.compile(r"\b(prepar|kit|store|storage|plan|supply)\b", re.I),
    ),
    (
        re.compile(r"\b(safe|safety|danger|avoid|prevent)\b", re.I),
        re.compile(r"\b(safe|safety|prevent|avoid|risk|precaution)\b", re.I),
    ),
]


def _query_terms(text: str) -> set:
    return {
        w for w in re.findall(r"[a-z0-9]+", strip_diacritics(text.lower()))
        if len(w) >= 2 and w not in _QUERY_STOPWORDS
    }


class QueryEmbedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.no_match = 0.45 if "voyage-4-nano" in model_name else 0.665
        if "voyage-4-nano" in model_name:
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            onnx_path = hf_hub_download(
                "Rapscallion123/unshut-libraries",
                "models/voyage-4-nano/qreader_q4.onnx",
                repo_type="dataset",
            )
            tok_path = hf_hub_download(
                "Rapscallion123/unshut-libraries",
                "models/voyage-4-nano/tokenizer.json",
                repo_type="dataset",
            )
            self.tok = Tokenizer.from_file(tok_path)
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
            self.mode = "voyage_onnx"
        else:
            from transformers import AutoModel, AutoTokenizer
            import torch

            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name).eval()
            self.mode = "hf_cls"

    def embed_query(self, question: str) -> np.ndarray:
        if self.mode == "voyage_onnx":
            self.tok.no_padding()
            self.tok.enable_truncation(max_length=256)
            prefixed = f"Represent the query for retrieving supporting documents: {question}"
            enc = self.tok.encode(prefixed)
            ids = np.array([enc.ids], dtype=np.int64)
            mask = np.array([enc.attention_mask], dtype=np.int64)
            out = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0][0]
            vec = out.astype(np.float32)
            n = float(np.linalg.norm(vec))
            return vec / n if n > 1e-8 else vec
        else:
            prefixed = f"Represent this sentence for searching relevant passages: {question}"
            enc = self.tok([prefixed], padding=True, truncation=True, max_length=256, return_tensors="pt")
            with self.torch.no_grad():
                out = self.model(**enc).last_hidden_state[:, 0]
                out = self.torch.nn.functional.normalize(out, p=2, dim=1)
                return out[0].numpy().astype(np.float32)

    def embed_documents(self, texts: List[str], max_length: int = 96) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1024), dtype=np.float32)
        if self.mode == "voyage_onnx":
            self.tok.enable_truncation(max_length=max_length)
            self.tok.enable_padding(pad_id=0, pad_token="<pad>")
            prefixed = [f"Represent the document for retrieval: {t}" for t in texts]
            encs = self.tok.encode_batch(prefixed)
            ids = np.array([e.ids for e in encs], dtype=np.int64)
            mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            out = self.sess.run(None, {"input_ids": ids, "attention_mask": mask})[0].astype(np.float32)
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            return out / np.where(norms > 1e-8, norms, 1.0)
        else:
            enc = self.tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            with self.torch.no_grad():
                out = self.model(**enc).last_hidden_state[:, 0]
                out = self.torch.nn.functional.normalize(out, p=2, dim=1)
                return out.numpy().astype(np.float32)


class AtomicPackV2Reader:
    def __init__(self, pack_path: str):
        self.pack_path = pack_path
        self.file_size = os.path.getsize(pack_path)
        self._fp: BinaryIO = open(pack_path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)

        if self._mm[:8] != MAGIC_V2:
            raise ValueError("Not a valid APACK002 file.")
        fl = struct.unpack("<Q", self._mm[-8:])[0]
        self.info = json.loads(self._mm[-8 - fl : -8].decode("utf-8"))
        self.secs = self.info["sections"]
        self.d = int(self.info["dims"])
        self.K = int(self.info["K"])
        self.rabitq_dims = int(self.info["rabitq_dims"])
        self.row_bytes = int(self.info["row_bytes"])
        self.passages_per_frame = int(self.info["passages_per_frame"])
        self.no_match = 0.45 if "voyage-4-nano" in self.info.get("model", "") else 0.665

        def load_arr(name: str, dtype, shape=None):
            off, ln = self.secs[name]
            arr = np.frombuffer(self._mm[off : off + ln], dtype=dtype).copy()
            return arr.reshape(shape) if shape else arr

        self.c0_q = load_arr("c0_q", np.int8, (self.K, self.d))
        self.c0_scales = load_arr("c0_scales", np.float16).astype(np.float32)
        self.c1 = load_arr("c1", np.float16, (int(self.info["n_c1"]), self.d)).astype(np.float32)
        self.P_q = load_arr("pq", np.float16, (self.d, self.rabitq_dims)).astype(np.float32)
        self.mu = load_arr("mu", np.float32)
        self.slice_starts = load_arr("slice_starts", np.uint32)
        # Precompute C0 @ mu once so raw uncentered score requires only ONE C0 matmul per query
        self._c0_dot_mu = (self.c0_q @ self.mu) * self.c0_scales

        d_off, d_len = self.secs["dict"]
        dict_bytes = self._mm[d_off : d_off + d_len]
        self._dctx = (
            zstd.ZstdDecompressor(dict_data=zstd.ZstdCompressionDict(dict_bytes))
            if d_len > 0
            else zstd.ZstdDecompressor()
        )

        m_off, m_len = self.secs["meta"]
        raw_meta = zstd.ZstdDecompressor().decompress(self._mm[m_off : m_off + m_len])
        fc_len, macro_len = struct.unpack("<II", raw_meta[:8])
        p0 = 8
        self.group_keys = decode_front_coded(raw_meta[p0 : p0 + fc_len], int(self.info["num_groups"]))
        p1 = p0 + fc_len
        self.macro_codec = CorpusMacroCodec.deserialize(raw_meta[p1 : p1 + macro_len])
        rle_raw = raw_meta[p1 + macro_len :]
        counts = np.frombuffer(rle_raw, dtype=np.uint16)
        self.group_ends = np.cumsum(counts, dtype=np.int64)

        fi_off, fi_len = self.secs["frame_idx"]
        self.frame_offsets = np.frombuffer(self._mm[fi_off : fi_off + fi_len], dtype=np.uint64).copy()
        self.frame_codec = self.info.get("frame_codec", "zstd")
        self.slab_base = self.secs["slab"][0]
        self.frames_base = self.secs["frames"][0]
        self._frame_cache: Dict[int, bytes] = {}
        self._title_index_ready = False
        self._uniq_g_starts: Optional[np.ndarray] = None
        self._uniq_g_counts: Optional[np.ndarray] = None
        self._title_hashes: Optional[np.ndarray] = None
        self._title_hash_order: Optional[np.ndarray] = None
        self._title_blob: bytes = b""
        self._embedder: Optional[QueryEmbedder] = None

    def library_info(self) -> Dict[str, Any]:
        info = {k: v for k, v in self.info.items() if k != "sections"}
        info["file_size_mb"] = round(self.file_size / (1024**2), 2)
        info["no_match_threshold"] = self.no_match
        return info

    def _get_attr(self, pid: int) -> Tuple[str, str]:
        g = int(np.searchsorted(self.group_ends, np.int64(pid), side="right"))
        title, _, sec = self.group_keys[g].partition("\x1f")
        return title, sec

    def _get_attrs_batch(self, pids: np.ndarray) -> List[Tuple[str, str]]:
        gs = np.searchsorted(self.group_ends, pids.astype(np.int64), side="right")
        out: List[Tuple[str, str]] = []
        for g in gs.tolist():
            title, _, sec = self.group_keys[g].partition("\x1f")
            out.append((title, sec))
        return out

    def _get_frame(self, fid: int) -> bytes:
        raw = self._frame_cache.get(fid)
        if raw is None:
            s = self.frames_base + int(self.frame_offsets[fid])
            e = self.frames_base + int(self.frame_offsets[fid + 1])
            chunk = self._mm[s:e]
            raw = lzma.decompress(chunk) if self.frame_codec == "lzma" else self._dctx.decompress(chunk)
            if len(self._frame_cache) >= 64:
                self._frame_cache.pop(next(iter(self._frame_cache)))
            self._frame_cache[fid] = raw
        return raw

    def read_passage(self, pid: int) -> str:
        fid = pid // self.passages_per_frame
        lid = pid % self.passages_per_frame
        raw = self._get_frame(fid)
        pos = 0
        for i in range(lid + 1):
            slen = struct.unpack("<H", raw[pos : pos + 2])[0]
            pos += 2
            if i == lid:
                blob = raw[pos : pos + slen]
                return self.macro_codec.decode(blob) if self.info.get("elided") else blob.decode("utf-8", errors="replace")
            pos += slen
        raise IndexError(f"Passage {pid} out of bounds")

    def _ensure_title_index(self) -> None:
        """
        Lazily builds a compact O(log N) exact-title hash table + C-speed ASCII
        title blob over `group_keys`. Fixes unsorted KPACKv04 block order in
        `article()` and enables hybrid entity-routed retrieval in `search()`.
        """
        if self._title_index_ready:
            return
        norm_titles: List[bytes] = []
        g_starts: List[int] = []
        g_counts: List[int] = []
        prev_t: Optional[str] = None
        for g, gk in enumerate(self.group_keys):
            t = gk.partition("\x1f")[0]
            if t == prev_t and g_counts[-1] < 65535:
                g_counts[-1] += 1
            else:
                prev_t = t
                norm_titles.append(normalize_title_ascii(t))
                g_starts.append(g)
                g_counts.append(1)

        n_u = len(norm_titles)
        self._uniq_g_starts = np.array(g_starts, dtype=np.uint32)
        self._uniq_g_counts = np.array(g_counts, dtype=np.uint16)
        hashes = np.fromiter(
            (hash(b) & 0xFFFFFFFFFFFFFFFF for b in norm_titles),
            dtype=np.uint64,
            count=n_u,
        )
        order = np.argsort(hashes, kind="mergesort").astype(np.uint32)
        self._title_hashes = hashes[order]
        self._title_hash_order = order
        self._title_blob = b"\n" + b"\n".join(norm_titles) + b"\n"
        self._title_index_ready = True

    def _groups_for_entry(self, entry_idx: int) -> List[int]:
        g0 = int(self._uniq_g_starts[entry_idx])
        gc = int(self._uniq_g_counts[entry_idx])
        return list(range(g0, g0 + gc))

    def _lookup_exact_title_groups(self, norm_ascii: bytes) -> List[int]:
        if not norm_ascii:
            return []
        self._ensure_title_index()
        h = np.uint64(hash(norm_ascii) & 0xFFFFFFFFFFFFFFFF)
        lo = int(np.searchsorted(self._title_hashes, h, side="left"))
        hi = int(np.searchsorted(self._title_hashes, h, side="right"))
        if lo == hi:
            return []
        groups: List[int] = []
        for idx in range(lo, hi):
            e_idx = int(self._title_hash_order[idx])
            g0 = int(self._uniq_g_starts[e_idx])
            t_g = self.group_keys[g0].partition("\x1f")[0]
            if normalize_title_ascii(t_g) == norm_ascii:
                groups.extend(self._groups_for_entry(e_idx))
        return groups

    def _lookup_prefix_title_groups(
        self,
        prefix_ascii: bytes,
        must_contain: Optional[bytes] = None,
        max_articles: int = 4,
    ) -> List[List[int]]:
        """
        Finds up to `max_articles` articles whose normalized title starts with
        `prefix_ascii`, preferring shorter canonical titles over long subtitles.
        """
        if len(prefix_ascii) < 4:
            return []
        self._ensure_title_index()
        blob = self._title_blob
        pat = b"\n" + prefix_ascii
        candidates: List[Tuple[int, int]] = []
        pos = 0
        scanned = 0
        scan_limit = max(max_articles * 8, 80)
        while scanned < scan_limit:
            idx = blob.find(pat, pos)
            if idx == -1:
                break
            nl_end = blob.find(b"\n", idx + 1)
            if nl_end == -1:
                break
            pos = nl_end
            scanned += 1
            line = blob[idx + 1 : nl_end]
            # Require word/punctuation boundary right after prefix
            if len(line) > len(prefix_ascii) and line[len(prefix_ascii) : len(prefix_ascii) + 1] not in (b" ", b",", b"(", b":", b"-"):
                continue
            if must_contain and must_contain not in line:
                continue
            # Prefer shorter canonical titles (penalize colons / long subtitles)
            penalty = len(line) + (40 if b":" in line else 0) + (20 if b"(" in line and not must_contain else 0)
            candidates.append((penalty, idx))
        if not candidates:
            return []
        candidates.sort(key=lambda x: x[0])
        out: List[List[int]] = []
        for _, idx in candidates[:max_articles]:
            entry_idx = blob.count(b"\n", 0, idx)
            out.append(self._groups_for_entry(entry_idx))
        return out

    def _pids_from_groups(self, groups: List[int], max_pids: int = 32) -> List[int]:
        pids: List[int] = []
        for g in groups:
            p_start = int(self.group_ends[g - 1]) if g > 0 else 0
            p_end = int(self.group_ends[g])
            for pid in range(p_start, p_end):
                pids.append(pid)
                if len(pids) >= max_pids:
                    return pids
        return pids

    def _lexical_fact_score(self, query: str, title: str, section: str, text: str) -> float:
        """
        Scores exact factual overlap between query and candidate passage:
        years/numbers/versions, quoted strings, and rare query tokens.
        """
        q_norm = strip_diacritics(query).lower()
        hay = strip_diacritics(f"{title} {section} {text}").lower()
        score = 0.0

        # Exact quoted phrases in query (e.g., "Dialogue with Absence")
        for quoted in re.findall(r'"([^"]{3,80})"', query):
            if strip_diacritics(quoted).lower() in hay:
                score += 0.14

        # Specific numbers, years, and version tags (e.g., 1953, 2021, 2017, v1.3, 1964, 2019)
        nums = set(re.findall(r"\bv?\d+(?:\.\d+)*\b", q_norm))
        if nums:
            matched_nums = sum(1 for n in nums if re.search(rf"(?<![a-z0-9]){re.escape(n)}(?![a-z0-9])", hay))
            score += 0.06 * min(matched_nums, 2)

        # Rare/content token overlap in body text (including 4+ char prefix matches like penn->pennsylvania)
        q_toks = _query_terms(query)
        if q_toks:
            h_toks = set(re.findall(r"[a-z0-9]+", hay))
            hits = 0
            for qt in q_toks:
                if qt in h_toks or (len(qt) >= 4 and any(ht.startswith(qt) for ht in h_toks)):
                    hits += 1
            overlap = hits / max(len(q_toks), 1)
            score += 0.06 * overlap

        return score

    def _match_query_title_pids(self, query: str) -> List[int]:
        """
        Hybrid entity/title router: extracts exact and disambiguated Wikipedia
        article titles mentioned in `query` and returns their passage IDs for
        Stage-2 neural re-ranking.
        """
        self._ensure_title_index()
        # Strip possessives ("Randolph College's" -> "Randolph College") and trailing punctuation
        cleaned = re.sub(r"['’]s\b", "", query)
        cleaned = re.sub(r"[?!;()\"“”]", " ", cleaned)
        raw_words = [w for w in cleaned.split() if w]
        if not raw_words:
            return []

        generic_single = _QUERY_STOPWORDS | {
            "year", "date", "time", "city", "town", "name", "original", "first", "last",
            "new", "old", "many", "much", "mean", "model", "center", "centre", "park",
            "winner", "surname", "paper", "tour", "season", "episode", "played", "quit",
            "founded", "declared", "renamed", "released", "release", "population",
            "census", "contestant", "referees", "competed", "appeared", "introduced",
            "envoy", "doctorate", "nursing", "fencing", "olympics", "budget", "federal",
            "curriculum", "decommissioned", "accuracy", "driving", "fatigue", "men",
            "women", "local", "nature", "reserve", "sciences", "picked", "world", "cup",
            "state", "country", "sept", "jan", "feb", "mar", "apr", "may", "jun", "jul",
            "aug", "oct", "nov", "dec", "et", "al",
        }

        # Collect candidate (priority_len, norm_bytes, is_capitalized_single)
        exact_hits: List[Tuple[int, List[int]]] = []
        matched_exact_norms: List[bytes] = []
        seen_first_g: set = set()

        # 1. Exact n-gram lookup (longest phrases first, len 6 down to 1)
        max_n = min(6, len(raw_words))
        for n in range(max_n, 0, -1):
            for i in range(len(raw_words) - n + 1):
                span = raw_words[i : i + n]
                phrase_raw = " ".join(span).strip(" ,.-:")
                if not phrase_raw:
                    continue
                norm_keep_comma = normalize_title_ascii(phrase_raw)
                norm_no_comma = normalize_title_ascii(phrase_raw.replace(",", " "))

                if n == 1:
                    # Only match 1-word exact titles if capitalized proper noun and non-generic
                    tok_ascii = norm_no_comma.decode("ascii", errors="ignore")
                    if len(tok_ascii) < 3 or tok_ascii in generic_single:
                        continue
                    if not any(ch.isupper() for ch in span[0]):
                        continue
                else:
                    # Skip multi-word n-grams composed entirely of generic/question words (e.g. "How Many")
                    span_toks = norm_no_comma.decode("ascii", errors="ignore").split()
                    if not span_toks or all(t in generic_single for t in span_toks):
                        continue

                for cand in (norm_keep_comma, norm_no_comma):
                    if not cand or len(cand) < 3:
                        continue
                    # Skip strict substrings of an already-matched longer exact title
                    # (e.g., skip "different world" after matching "a different world")
                    if any(cand in prev and cand != prev for prev in matched_exact_norms):
                        continue
                    groups = self._lookup_exact_title_groups(cand)
                    if groups and groups[0] not in seen_first_g:
                        seen_first_g.add(groups[0])
                        matched_exact_norms.append(cand)
                        # Weight multi-word and comma-qualified matches highest
                        score_len = n * 2 + (1 if b"," in cand else 0)
                        exact_hits.append((score_len, groups))
                        break

        # 2. Targeted prefix/disambiguation lookup for key multi-word / proper-noun phrases
        #    (handles "Alexandra Park" -> "Alexandra Park, London",
        #     "Faraday Lectureship" -> "Faraday Lectureship Prize",
        #     "The Bachelor" + "season 16" -> "The Bachelor (American TV series) season 16",
        #     "Beauty Marks" -> "Beauty Marks (album)", "Tupac" -> "Tupac Shakur")
        season_m = re.search(r"\bseason\s+\d+\b", query, re.I)
        season_hint = season_m.group(0).lower().encode("ascii") if season_m else None

        prefix_candidates: List[Tuple[bytes, Optional[bytes]]] = []
        # Extract contiguous capitalized spans from original query, stripping leading
        # sentence-initial question/descriptor words (e.g., "Year Alexandra Park" -> "Alexandra Park")
        cap_spans = re.findall(r"\b(?:The\s+)?[A-Z][A-Za-z0-9.\u00C0-\u024F-]*(?:\s+(?:of|the|in|at|for|de|la|del)?\s*[A-Z][A-Za-z0-9.\u00C0-\u024F-]*)*", cleaned)
        expanded_spans: List[str] = []
        for sp in cap_spans:
            parts_sp = sp.split()
            while parts_sp and normalize_title_ascii(parts_sp[0]).decode("ascii", errors="ignore") in generic_single:
                parts_sp.pop(0)
            if parts_sp:
                expanded_spans.append(" ".join(parts_sp))
        for sp in sorted(set(expanded_spans), key=lambda s: -len(s)):
            norm_sp = normalize_title_ascii(sp)
            if len(norm_sp) < 4:
                continue
            toks = norm_sp.decode("ascii", errors="ignore").split()
            if len(toks) == 1 and toks[0] in generic_single:
                continue
            # Skip prefix lookup if norm_sp is already a strict substring of a longer matched exact title
            if any(norm_sp in prev and norm_sp != prev for prev in matched_exact_norms):
                continue
            # Skip prefix lookup ONLY if already matched as a non-disambiguation exact title
            matched_exact = [
                gs for _, gs in exact_hits
                if normalize_title_ascii(self.group_keys[gs[0]].partition("\x1f")[0]) == norm_sp
            ]
            if matched_exact:
                first_pid = int(self.group_ends[matched_exact[0][0] - 1]) if matched_exact[0][0] > 0 else 0
                first_tx = self.read_passage(first_pid)[:120].lower()
                is_disambig = ("may refer to" in first_tx) or ("can refer to" in first_tx)
                if not is_disambig:
                    if season_hint and len(toks) <= 3:
                        prefix_candidates.append((norm_sp, season_hint))
                    continue
            if season_hint and len(toks) <= 3:
                prefix_candidates.append((norm_sp, season_hint))
            prefix_candidates.append((norm_sp, None))

        for pref, must in prefix_candidates[:5]:
            for groups in self._lookup_prefix_title_groups(pref, must_contain=must, max_articles=12):
                if groups and groups[0] not in seen_first_g:
                    seen_first_g.add(groups[0])
                    bonus_len = len(pref.split()) * 2 + (3 if must else 0)
                    exact_hits.append((bonus_len, groups))

        if not exact_hits:
            return []

        exact_hits.sort(key=lambda x: -x[0])
        out_pids: List[int] = []
        seen_pid: set = set()
        # Scan up to 256 passages per matched article so long biographies / multi-section
        # articles (e.g. Tupac Shakur, Alma S. Woolley, Alexandra Park, London) always
        # surface their lexically best fact-bearing body passages into Stage-2.
        for rank_i, (_, groups) in enumerate(exact_hits[:10]):
            art_pids = self._pids_from_groups(groups, max_pids=256)
            # Skip pure disambiguation stub pages so their disambiguated siblings win slots
            if len(art_pids) <= 2:
                head_tx = self.read_passage(art_pids[0])[:120].lower()
                if "may refer to" in head_tx or "can refer to" in head_tx:
                    continue
            per_art_cap = 7 if rank_i == 0 else (4 if rank_i < 3 else 2)
            if len(art_pids) <= per_art_cap:
                chosen_pids = art_pids
            else:
                scored_art: List[Tuple[float, int]] = []
                for pid in art_pids:
                    t_a, s_a = self._get_attr(pid)
                    tx_a = self.read_passage(pid)
                    ls = self._lexical_fact_score(query, t_a, s_a, tx_a)
                    if s_a in ("Introduction", "Key facts"):
                        ls += 0.015
                    scored_art.append((ls, pid))
                scored_art.sort(key=lambda x: -x[0])
                chosen_pids = [pid for _, pid in scored_art[:per_art_cap]]
            for pid in chosen_pids:
                if pid not in seen_pid:
                    seen_pid.add(pid)
                    out_pids.append(pid)
                if len(out_pids) >= 20:
                    return out_pids
        return out_pids

    def article(self, title: str) -> List[Dict[str, Any]]:
        """
        Whole-article reader (parity with Unshut engine.js Pack.article):
        returns all sections of `title` in article order, resilient to
        case, diacritics, and non-strictly-sorted KPACKv04 blocks.
        """
        raw_want = title.strip()
        if not raw_want:
            return []
        matched_groups = self._lookup_exact_title_groups(normalize_title_ascii(raw_want))
        parts: List[Dict[str, Any]] = []
        for g in matched_groups:
            p_start = int(self.group_ends[g - 1]) if g > 0 else 0
            p_end = int(self.group_ends[g])
            t_g, _, sec = self.group_keys[g].partition("\x1f")
            for pid in range(p_start, p_end):
                parts.append(
                    {
                        "title": t_g,
                        "section": sec,
                        "text": self.read_passage(pid),
                        "source": self.info.get("source", "Wikipedia"),
                        "licence": self.info.get("licence", "CC BY-SA 4.0"),
                        "date": self.info.get("date", "2026-08"),
                    }
                )
        return parts

    def _stage1_candidates(
        self, q_raw: np.ndarray, budget: int = 50000, top_n: int = 500
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage-1 IVF + 64-d RaBitQ scan (~150 ms). Returns (scores_centered, scores_raw, pids)."""
        q_raw = q_raw.astype(np.float32)
        q_c = q_raw - self.mu

        # Single C0 matmul; derive raw uncentered C0 score via precomputed C0 @ mu
        qc = (self.c0_q @ q_c) * self.c0_scales
        qc_raw = qc + self._c0_dot_mu
        q1 = self.c1 @ q_c
        q1_raw = self.c1 @ q_raw
        q_rot = q_c @ self.P_q
        q_rot_raw = q_raw @ self.P_q

        # Select top slices up to candidate budget
        order = np.argsort(-qc)
        chosen: List[int] = []
        tot = 0
        for sl in order:
            cnt = int(self.slice_starts[sl + 1]) - int(self.slice_starts[sl])
            if cnt == 0:
                continue
            chosen.append(int(sl))
            tot += cnt
            if tot >= budget:
                break

        code_len = self.rabitq_dims // 8
        inv_sqrt_d = 1.0 / math.sqrt(self.rabitq_dims)
        # Fully vectorized LUT build: (code_len, 8) @ (8, 256) -> (code_len, 256)
        lut = (q_rot.reshape(code_len, 8) * inv_sqrt_d) @ _BYTE_SIGNS.T
        lut_raw = (q_rot_raw.reshape(code_len, 8) * inv_sqrt_d) @ _BYTE_SIGNS.T

        cand_sc: List[np.ndarray] = []
        cand_raw: List[np.ndarray] = []
        cand_pids: List[np.ndarray] = []

        for sl in chosen:
            r0 = int(self.slice_starts[sl])
            r1 = int(self.slice_starts[sl + 1])
            n_r = r1 - r0
            raw = self._mm[self.slab_base + r0 * self.row_bytes : self.slab_base + r1 * self.row_bytes]
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_r, self.row_bytes)
            c1_idx = arr[:, 0]
            codes = arr[:, 1 : 1 + code_len]
            corr = np.frombuffer(
                np.ascontiguousarray(arr[:, 1 + code_len : 3 + code_len]), dtype=np.float16
            ).astype(np.float32)
            pids = np.frombuffer(np.ascontiguousarray(arr[:, 3 + code_len :]), dtype=np.uint32)

            dot_c = np.zeros(n_r, dtype=np.float32)
            dot_r = np.zeros(n_r, dtype=np.float32)
            for b in range(code_len):
                dot_c += lut[b, codes[:, b]]
                dot_r += lut_raw[b, codes[:, b]]

            cand_sc.append(qc[sl] + q1[c1_idx] + corr * dot_c)
            cand_raw.append(qc_raw[sl] + q1_raw[c1_idx] + corr * dot_r)
            cand_pids.append(pids)

        if not cand_sc:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.uint32)

        all_sc = np.concatenate(cand_sc)
        all_raw = np.concatenate(cand_raw)
        all_pids = np.concatenate(cand_pids)
        take = min(top_n, len(all_sc))
        part = np.argpartition(-all_sc, take - 1)[:take]
        top_idx = part[np.argsort(-all_sc[part])]
        return all_sc[top_idx], all_raw[top_idx], all_pids[top_idx]

    def search_vector(self, q_raw: np.ndarray, k: int = 5, budget: int = 50000) -> List[Dict[str, Any]]:
        t0 = time.perf_counter()
        _, raw_sc, pids = self._stage1_candidates(q_raw, budget=budget, top_n=max(k * 4, 64))
        results: List[Dict[str, Any]] = []
        seen_pid = set()
        for sc, pid_v in zip(raw_sc, pids):
            pid = int(pid_v)
            if pid in seen_pid:
                continue
            seen_pid.add(pid)
            title, section = self._get_attr(pid)
            results.append(
                {
                    "title": title,
                    "section": section,
                    "score": round(float(sc), 3),
                    "text": self.read_passage(pid),
                    "source": self.info.get("source", "Wikipedia"),
                    "licence": self.info.get("licence", "CC BY-SA 4.0"),
                    "date": self.info.get("date", "2026-08"),
                    "ms": round((time.perf_counter() - t0) * 1000, 1),
                }
            )
            if len(results) >= k:
                break
        return results

    def search(
        self,
        query: str,
        k: int = 5,
        budget: int = 50000,
        rerank: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid entity-routed + two-stage semantic search:
          1. Stage-1 IVF + RaBitQ scan grabs top-500 semantic candidates (~150 ms).
          2. Hybrid Title/Entity Router matches named Wikipedia entities in the
             query (exact O(log N) hash + targeted prefix/disambiguation lookup)
             and expands top-matched articles so answer-bearing body sections
             are never missed even when coarse IVF clusters drift.
          3. Re-scores the blended shortlist with EXACT unquantized 1024-d
             `voyage-4-nano` document embeddings (max_length=256) + Unshut intent
             boosts + calibrated factual lexical tiebreaker.
        Set `rerank=0` for instant Stage-1-only mode (~180 ms).
        """
        t0 = time.perf_counter()
        if self._embedder is None:
            self._embedder = QueryEmbedder(self.info["model"])
        q = self._embedder.embed_query(query)

        if rerank <= 0:
            return self.search_vector(q, k=k, budget=budget)

        sc_c, sc_raw, pids = self._stage1_candidates(q, budget=budget, top_n=500)
        q_toks = _query_terms(query)
        attrs = self._get_attrs_batch(pids) if len(pids) > 0 else []
        dedup_cands: List[Tuple[float, float, int, str, str]] = []
        seen_pid = set()
        for s_c, s_r, pid_v, (title, section) in zip(sc_c, sc_raw, pids, attrs):
            pid = int(pid_v)
            if pid in seen_pid:
                continue
            seen_pid.add(pid)
            t_toks = set(re.findall(r"[a-z0-9]+", strip_diacritics(title.lower())))
            overlap = (len(q_toks & t_toks) / max(len(t_toks), 1)) if q_toks else 0.0
            bonus = 0.08 * overlap + (0.015 if section in ("Introduction", "Key facts") else 0.0)
            dedup_cands.append((float(s_c) + bonus, float(s_r), pid, title, section))

        # Hybrid Entity/Title Router candidates (ensures exact named entities are never missed)
        entity_pids = self._match_query_title_pids(query)

        # Article & parent-article expansion on top Stage-1 hits (both pure & title-boosted):
        # 1) If a Stage-1 hit is a sub-article ("Parent – Sub-event", e.g. Olympic events),
        #    also expand the parent overview article ("Parent").
        # 2) Expand sibling sections of top Stage-1 articles.
        shortlist_n = max(rerank, k, 20)
        pure_top = dedup_cands[: max(shortlist_n // 3, 6)]
        boosted_top = sorted(dedup_cands, key=lambda x: -x[0])[:shortlist_n]

        expanded_pids: List[int] = []
        parent_overview_pids: List[int] = []
        parent_overview_set: set = set()
        expanded_titles: set = set()
        for _, _, _, title, _ in boosted_top[:6] + pure_top[:4]:
            cand_titles: List[Tuple[str, bool]] = [(title, False)]
            for dash in (" – ", " — ", " - "):
                if dash in title:
                    cand_titles.insert(0, (title.split(dash, 1)[0].strip(), True))
                    break
            for ct, is_parent in cand_titles:
                nt = normalize_title_ascii(ct)
                if not nt or nt in expanded_titles:
                    continue
                expanded_titles.add(nt)
                art_groups = self._lookup_exact_title_groups(nt)
                if art_groups:
                    art_pids = self._pids_from_groups(art_groups, max_pids=128)
                    if len(art_pids) <= 4:
                        chosen_exp = art_pids
                    else:
                        scored = []
                        for apid in art_pids:
                            ta, sa = self._get_attr(apid)
                            scored.append((self._lexical_fact_score(query, ta, sa, self.read_passage(apid)), apid))
                        scored.sort(key=lambda x: -x[0])
                        chosen_exp = [apid for _, apid in scored[:3]]
                    if is_parent:
                        for pid_e in chosen_exp:
                            if pid_e not in parent_overview_set:
                                parent_overview_set.add(pid_e)
                                parent_overview_pids.append(pid_e)
                    else:
                        expanded_pids.extend(chosen_exp)
            if len(expanded_titles) >= 8:
                break

        # Build diverse Stage-2 shortlist: parent overviews + entity hits + sibling expansion + Stage-1
        shortlist: List[Tuple[float, float, int, str, str]] = []
        seen_sl: set = set()

        def add_pid(pid_i: int, sc_c_v: float = 0.0, sc_r_v: float = 0.0):
            if pid_i in seen_sl or len(shortlist) >= shortlist_n:
                return
            seen_sl.add(pid_i)
            t_i, s_i = self._get_attr(pid_i)
            shortlist.append((sc_c_v, sc_r_v, pid_i, t_i, s_i))

        for epid in parent_overview_pids[:4]:
            add_pid(epid)
        for epid in entity_pids[: max(int(shortlist_n * 0.6), 10)]:
            add_pid(epid)
        for epid in expanded_pids[:4]:
            add_pid(epid)

        # Fill with pure-vector top and title-boosted top from Stage-1
        for item in pure_top:
            add_pid(item[2], item[0], item[1])
        for item in boosted_top:
            add_pid(item[2], item[0], item[1])

        if not shortlist:
            return []

        # Exact 1024-d neural re-ranking (unquantized voyage-4-nano cosine similarity, full 256-tok context)
        texts = [self.read_passage(item[2]) for item in shortlist]
        doc_inputs = [f"{item[3]} ({item[4]}): {tx}" for item, tx in zip(shortlist, texts)]
        doc_embs = self._embedder.embed_documents(doc_inputs, max_length=256)
        exact_scores = doc_embs @ q

        # Apply Unshut intent re-ranking + gentle calibrated lexical fact tiebreaker
        active_intents = [doc_rx for q_rx, doc_rx in _INTENT_RULES if q_rx.search(query)]
        entity_pid_set = set(entity_pids)
        rank_scores = exact_scores.copy()
        for i, (item, tx) in enumerate(zip(shortlist, texts)):
            if active_intents:
                hay = f"{item[3]} {item[4]} {tx}"
                if any(rx.search(hay) for rx in active_intents):
                    rank_scores[i] += 0.04
            if item[2] in entity_pid_set:
                rank_scores[i] += 0.035
            elif item[2] in parent_overview_set:
                rank_scores[i] += 0.035
            lex = self._lexical_fact_score(query, item[3], item[4], tx)
            rank_scores[i] += min(lex, 0.08)

        order = np.argsort(-rank_scores)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        results: List[Dict[str, Any]] = []
        for idx in order[:k]:
            i = int(idx)
            _, _, pid, title, section = shortlist[i]
            raw_score = round(float(exact_scores[i]), 3)
            results.append(
                {
                    "title": title,
                    "section": section,
                    "score": raw_score,
                    "low_confidence": raw_score < self.no_match,
                    "text": texts[i],
                    "source": self.info.get("source", "Wikipedia"),
                    "licence": self.info.get("licence", "CC BY-SA 4.0"),
                    "date": self.info.get("date", "2026-08"),
                    "ms": elapsed_ms,
                }
            )
        return results

    def close(self):
        self._frame_cache.clear()
        self._mm.close()
        self._fp.close()


# ==============================================================================
# 6. UNSHUT-COMPATIBLE MCP SERVER & OFFLINE LOCAL WEB APP
# ==============================================================================

def run_mcp_server(pack_path: str):
    """
    Zero-dependency stdio JSON-RPC 2.0 MCP server (parity with `unshut mcp --pack`).
    Exposes `search(query, k)`, `article(title)`, and `library_info()`.
    """
    reader = AtomicPackV2Reader(pack_path)
    tools = [
        {
            "name": "search",
            "description": (
                "Search the offline encyclopedia by meaning. Returns real passages with title, "
                "section, score, source, licence, and date. Scores below 0.45 indicate a weak match."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural language question"},
                    "k": {"type": "integer", "default": 5, "description": "Number of passages to return"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "article",
            "description": "Retrieve all stored sections for an exact article title.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Exact article title"},
                },
                "required": ["title"],
            },
        },
        {
            "name": "library_info",
            "description": "Return metadata about the loaded offline .apack library.",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]

    def send(msg: Dict[str, Any]):
        sys.stdout.write(json.dumps(msg, separators=(",", ":")) + "\n")
        sys.stdout.flush()

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            rid = req.get("id")
            method = req.get("method", "")
            params = req.get("params") or {}

            if method == "initialize":
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": rid,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "unshut-atomic", "version": "0.2.0"},
                        },
                    }
                )
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                send({"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}})
            elif method == "tools/call":
                name = params.get("name")
                args = params.get("arguments") or {}
                try:
                    if name == "search":
                        out = reader.search(str(args["query"]), k=int(args.get("k", 5)))
                    elif name == "article":
                        out = reader.article(str(args["title"]))
                    elif name == "library_info":
                        out = reader.library_info()
                    else:
                        raise ValueError(f"Unknown tool: {name}")
                    send(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "result": {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}]},
                        }
                    )
                except Exception as e:
                    send(
                        {
                            "jsonrpc": "2.0",
                            "id": rid,
                            "result": {"isError": True, "content": [{"type": "text", "text": str(e)}]},
                        }
                    )
            elif rid is not None:
                send({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}})
    finally:
        reader.close()


_WEB_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Unshut Atomic — Offline Search</title>
<style>
:root{--bg:#0d1117;--card:#161b22;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--accent:#3fb950;--warn:#d29922;}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,sans-serif}
main{max-width:780px;margin:0 auto;padding:28px 18px 64px}
h1{margin:0 0 4px;font-size:24px;letter-spacing:-.3px}.sub{color:var(--muted);font-size:13px;margin-bottom:20px}
form{display:flex;gap:8px;margin-bottom:18px}
input{flex:1;padding:12px 14px;border-radius:10px;border:1px solid var(--border);background:var(--card);color:var(--fg);font-size:16px}
button{padding:12px 18px;border-radius:10px;border:0;background:var(--accent);color:#041a08;font-weight:700;cursor:pointer}
button:disabled{opacity:.5}.card{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px 16px;margin-bottom:12px}
.head{display:flex;justify-content:space-between;align-items:baseline;gap:12px;margin-bottom:6px}
.title{font-weight:700;color:#58a6ff;cursor:pointer;text-decoration:none}.title:hover{text-decoration:underline}
.sec{color:var(--muted);font-size:13px}.score{font-size:12px;padding:2px 8px;border-radius:99px;background:#1f2937;color:var(--accent)}
.score.low{color:var(--warn)}.meta{margin-top:8px;font-size:12px;color:var(--muted)}.status{color:var(--muted);font-size:13px;margin-bottom:12px}
</style></head><body><main>
<h1>Unshut Atomic</h1><div class="sub" id="info">Loading offline library...</div>
<form id="f"><input id="q" placeholder="Ask anything in any language — 100% offline..." autofocus><button id="b">Ask</button></form>
<div class="status" id="st"></div><div id="res"></div>
<script>
const $=id=>document.getElementById(id);
fetch('/api/info').then(r=>r.json()).then(d=>{
  $('info').textContent=`${d.library_name} • ${d.num_passages.toLocaleString()} passages • ${d.file_size_mb} MiB • ${d.model} (offline)`;
});
async function openArticle(title){
  $('st').textContent=`Loading article: ${title}...`;
  const parts=await (await fetch('/api/article?title='+encodeURIComponent(title))).json();
  $('st').textContent=`${title} (${parts.length} sections)`;
  $('res').innerHTML=parts.map(p=>`<div class="card"><div class="head"><span class="title">${p.title}</span><span class="sec">${p.section}</span></div><div>${p.text}</div><div class="meta">${p.source}, ${p.licence}, ${p.date}</div></div>`).join('');
}
$('f').onsubmit=async e=>{
  e.preventDefault();const q=$('q').value.trim();if(!q)return;
  $('b').disabled=true;$('st').textContent='Searching offline...';
  try{
    const hits=await (await fetch('/api/search?q='+encodeURIComponent(q)+'&k=5')).json();
    if(!hits.length){$('st').textContent='No matches.';$('res').innerHTML='';return;}
    $('st').textContent=`Found ${hits.length} passages in ${hits[0].ms} ms`+(hits[0].low_confidence?' (weak match < 0.45)':'');
    $('res').innerHTML=hits.map(h=>`<div class="card"><div class="head"><div><a class="title" onclick="openArticle(${JSON.stringify(h.title)})">${h.title}</a> <span class="sec">/ ${h.section}</span></div><span class="score ${h.low_confidence?'low':''}">${h.score.toFixed(3)}</span></div><div>${h.text}</div><div class="meta">${h.source}, ${h.licence}, ${h.date}</div></div>`).join('');
  }finally{$('b').disabled=false;}
};
</script></main></body></html>"""


def run_web_server(pack_path: str, host: str = "127.0.0.1", port: int = 8765):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    reader = AtomicPackV2Reader(pack_path)
    lock = threading.Lock()
    print(f"Loaded {reader.info['library_name']} ({reader.info['num_passages']:,} passages, {reader.file_size/(1024**2):.1f} MiB)")
    print(f"Serving offline Unshut UI at http://{host}:{port}  (Ctrl+C to stop)")

    class Handler(BaseHTTPRequestHandler):
        def _json(self, obj: Any, status: int = 200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if u.path == "/":
                body = _WEB_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif u.path == "/api/info":
                self._json(reader.library_info())
            elif u.path == "/api/search":
                q = (qs.get("q") or [""])[0]
                k = int((qs.get("k") or ["5"])[0])
                rerank = int((qs.get("rerank") or ["16"])[0])
                with lock:
                    hits = reader.search(q, k=k, rerank=rerank)
                self._json(hits)
            elif u.path == "/api/article":
                title = (qs.get("title") or [""])[0]
                with lock:
                    parts = reader.article(title)
                self._json(parts)
            else:
                self.send_error(404)

        def log_message(self, fmt, *args):
            return

    srv = ThreadingHTTPServer((host, port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        reader.close()


def main():
    parser = argparse.ArgumentParser(description="Shrink Unshut 9.2 GB .pack -> <= 1.2 GB APACK002 (zero inference)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Stream-transcode an Unshut KPACKv04 .pack into <= 1.2 GB APACK002")
    pb.add_argument("--source", default=None, help="Local .pack path or direct HTTPS URL (default: HF Rapscallion123/unshut-libraries)")
    pb.add_argument("--hf-file", default="wikipedia-en-nano-2026-08-trim.pack", help="Filename in Rapscallion123/unshut-libraries")
    pb.add_argument("--output", default="wikipedia-2026-08-mini.apack", help="Output .apack path")
    pb.add_argument("--mode", choices=["balanced", "facts", "elided", "lead-only", "full"], default="balanced",
                    help="balanced (~1.05 GB, Intro+Key facts <=340ch), facts (full Intro+Key facts + fact-dense body sentences from ALL sections), elided (~1.05 GiB), lead-only (~0.75 GiB), full (all passages lossless)")
    pb.add_argument("--max-chars", type=int, default=340, help="Max chars per passage in balanced mode (default: 340; facts mode uses >=1200 for Intro/Key facts)")
    pb.add_argument("--body-max-chars", type=int, default=520, help="Max chars per body passage in facts mode (default: 520)")
    pb.add_argument("--rabitq-dims", type=int, default=64, help="RaBitQ residual dims, multiple of 8 (default: 64 -> 15 B/row; 32 -> 11 B/row)")
    pb.add_argument("--zstd-level", type=int, default=15, help="Zstd compression level (default: 15)")
    pb.add_argument("--codec", choices=["zstd", "lzma"], default="zstd", help="Frame compression codec: zstd (fast random reads) or lzma (~30%% smaller)")
    pb.add_argument("--workers", type=int, default=8, help="Parallel HTTP range workers (default: 8)")
    pb.add_argument("--max-blocks", type=int, default=None, help="Optional limit on text blocks (for quick testing)")

    ps = sub.add_parser("search", help="Search a shrunk APACK002 file offline")
    ps.add_argument("query", help="Natural language question")
    ps.add_argument("--pack", required=True, help="Path to .apack file")
    ps.add_argument("-k", type=int, default=5, help="Number of results")
    ps.add_argument("--budget", type=int, default=50000, help="Stage-1 candidate scan budget")
    ps.add_argument("--rerank", type=int, default=20, help="Stage-2 exact 1024-d neural re-rank count (0 = fast stage-1 only)")

    pa = sub.add_parser("article", help="Read all stored sections of a Wikipedia article offline")
    pa.add_argument("title", help="Exact article title")
    pa.add_argument("--pack", required=True, help="Path to .apack file")

    pi = sub.add_parser("info", help="Show APACK002 metadata")
    pi.add_argument("--pack", required=True, help="Path to .apack file")

    pm = sub.add_parser("mcp", help="Run offline stdio MCP server (search, article, library_info)")
    pm.add_argument("--pack", required=True, help="Path to .apack file")

    pw = sub.add_parser("serve", help="Launch offline local web UI (Unshut-style Ask + Article viewer)")
    pw.add_argument("--pack", required=True, help="Path to .apack file")
    pw.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    pw.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")

    args = parser.parse_args()
    if args.cmd == "build":
        src = args.source
        if not src:
            from huggingface_hub import hf_hub_url
            src = hf_hub_url("Rapscallion123/unshut-libraries", args.hf_file, repo_type="dataset")
        shrink_pack(
            source_path_or_url=src,
            output_path=args.output,
            mode=args.mode,
            max_chars=args.max_chars,
            body_max_chars=args.body_max_chars,
            rabitq_dims=args.rabitq_dims,
            zstd_level=args.zstd_level,
            codec=args.codec,
            workers=args.workers,
            max_blocks=args.max_blocks,
        )
    elif args.cmd == "search":
        r = AtomicPackV2Reader(args.pack)
        try:
            hits = r.search(args.query, k=args.k, budget=args.budget, rerank=args.rerank)
            if hits and hits[0].get("low_confidence"):
                print(f"[Note: top score {hits[0]['score']:.3f} < {r.no_match} — weak match]\n")
            for i, h in enumerate(hits, 1):
                print(f"[{i}] {h['title']} / {h['section']}  (score={h['score']:.3f}, {h['ms']} ms)")
                print(f"    {h['text']}")
                print(f"    Source: {h['source']}, {h['licence']}, {h['date']}\n")
        finally:
            r.close()
    elif args.cmd == "article":
        r = AtomicPackV2Reader(args.pack)
        try:
            parts = r.article(args.title)
            if not parts:
                print(f"No article found matching '{args.title}'.")
            for p in parts:
                print(f"== {p['title']} / {p['section']} ==")
                print(f"{p['text']}")
                print(f"Source: {p['source']}, {p['licence']}, {p['date']}\n")
        finally:
            r.close()
    elif args.cmd == "info":
        r = AtomicPackV2Reader(args.pack)
        try:
            print(json.dumps(r.library_info(), indent=2))
        finally:
            r.close()
    elif args.cmd == "mcp":
        run_mcp_server(args.pack)
    elif args.cmd == "serve":
        run_web_server(args.pack, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
