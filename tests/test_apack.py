"""Offline unit and round-trip tests for unshut-atomic (APACK001 & APACK002)."""

import json
import lzma
import os
import struct
import numpy as np
import zstandard as zstd

from unshut_atomic import (
    AtomicPackBuilder,
    AtomicPackReader,
    AtomicPackV2Reader,
    AtomicPassage,
    CorpusMacroCodec,
    RaBitQIndex,
    atomic_letter_reduce,
)
from unshut_atomic.atomic import decode_front_coded, encode_front_coded
from unshut_atomic.shrink import (
    MAGIC_V2,
    clean_trim,
    extract_fact_sentences,
    generate_orthogonal_matrix,
    parse_text_block_records,
    rabitq_encode_residual,
    encode_front_coded as shrink_encode_front_coded,
)
from unshut_atomic.stream_cpu import CorpusMacroCodec as CpuMacroCodec
from unshut_atomic.stream_gpu import CorpusMacroCodec as GpuMacroCodec


def test_macro_codec_roundtrip_across_all_modules():
    samples = [
        atomic_letter_reduce("Quantum mechanics describes atomic spectra and orbital mechanics in physics.", True)
        for _ in range(10)
    ]
    for cls in (CorpusMacroCodec, CpuMacroCodec, GpuMacroCodec):
        mc = cls.train(samples, max_tokens=64)
        blob = mc.serialize()
        restored = CorpusMacroCodec.deserialize(blob)
        assert restored.vocab == mc.vocab
        encoded = mc.encode(samples[0])
        assert restored.decode(encoded) == samples[0]


def test_front_coded_utf8_over_255_bytes():
    keys = [
        "A" * 250 + "ééééé\x1fIntroduction",
        "A" * 250 + "ééééé\x1fKey facts",
        "Saturn\x1fRings",
    ]
    for enc_fn in (encode_front_coded, shrink_encode_front_coded):
        blob = enc_fn(keys)
        decoded = decode_front_coded(blob, len(keys))
        assert len(decoded) == 3
        assert decoded[2] == "Saturn\x1fRings"


def test_clean_trim_boundaries():
    text = "Paris is the capital of France. It is known for the Eiffel Tower and Louvre Museum."
    trimmed = clean_trim(text, 45)
    assert trimmed == "Paris is the capital of France."
    assert len(clean_trim("word " * 100, 40)) <= 43


def test_parse_text_block_records_offsets():
    raw = (
        b"Saturn | Introduction | Wikipedia | CC BY-SA 4.0 | 2026-08-01\n"
        b"Saturn is the sixth planet from the Sun.\n"
        b"Saturn | Key facts | Wikipedia | CC BY-SA 4.0 | 2026-08-01\n"
        b"Ringed gas giant.\n"
    )
    recs = parse_text_block_records(raw)
    assert len(recs) == 2
    assert recs[0][0] == 0
    assert recs[0][1] == "Saturn" and recs[0][2] == "Introduction"
    assert raw[recs[1][0] :].startswith(b"Saturn | Key facts")


def test_apack_v1_build_search_and_close(tmp_path):
    entries = [
        AtomicPassage(
            title="Quantum Mechanics",
            section="Introduction",
            text="Quantum mechanics describes physics at atomic and subatomic scales.",
        ),
        AtomicPassage(
            title="Saturn",
            section="Rings",
            text="Saturn has an extensive ring system made mostly of water ice particles.",
        ),
        AtomicPassage(
            title="Photosynthesis",
            section="Overview",
            text="Photosynthesis converts sunlight into chemical energy in plants and algae.",
        ),
    ]
    pack = str(tmp_path / "test_v1.apack")
    stats = AtomicPackBuilder(library_name="Unit Test", rabitq_dims=64).build(entries, pack)
    assert stats["passages"] == 3

    reader = AtomicPackReader(pack)
    try:
        info = reader.library_info()
        assert info["passages"] == 3
        hits = reader.search("Saturn rings ice particles", k=2)
        assert hits[0]["title"] == "Saturn"
    finally:
        reader.close()


def test_rabitq_residual_unbiased_inner_product():
    rng = np.random.default_rng(7)
    dims = 64
    rot = generate_orthogonal_matrix(dims, seed=2026)
    vecs = rng.standard_normal((256, dims)).astype(np.float32) * 0.25
    q = rng.standard_normal(dims).astype(np.float32)
    q /= np.linalg.norm(q)

    codes, corr = rabitq_encode_residual(vecs, rot)
    bits = np.unpackbits(codes, axis=1)[:, :dims].astype(np.float32)
    o_bar = (bits * 2.0 - 1.0) / np.sqrt(dims)
    est = corr.astype(np.float32) * (o_bar @ (q @ rot))
    true = vecs @ q
    corr_coef = float(np.corrcoef(true, est)[0, 1])
    # Theoretical correlation for 1-bit RaBitQ on isotropic Gaussian vectors is sqrt(2/pi) ~= 0.798
    assert corr_coef > 0.75
    assert abs(float(np.mean(est - true))) < 0.05


def test_apack_v2_reader_roundtrip(tmp_path):
    """Builds a minimal synthetic APACK002 file and verifies mmap search & decoding."""
    rng = np.random.default_rng(123)
    d, K, n_c1, r_dims = 128, 4, 4, 64
    passages = [
        ("France", "Introduction", "Paris is the capital and largest city of France."),
        ("Saturn", "Introduction", "Saturn is the sixth planet from the Sun, famous for its icy rings."),
        ("Photosynthesis", "Introduction", "Plants convert sunlight into chemical energy via photosynthesis."),
        ("DNA", "Introduction", "DNA carries genetic instructions for growth and reproduction."),
    ]
    # Give each passage its own distinct unit centroid so exact retrieval is deterministic
    c0 = rng.standard_normal((K, d)).astype(np.float32)
    c0 /= np.linalg.norm(c0, axis=1, keepdims=True)
    c0_max = np.maximum(np.max(np.abs(c0), axis=1), 1e-8)
    c0_scales = (c0_max / 127.0).astype(np.float16)
    c0_q = np.clip(np.rint(c0 / c0_scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)

    c1 = np.zeros((n_c1, d), dtype=np.float16)
    mu = np.zeros(d, dtype=np.float32)
    rot = generate_orthogonal_matrix(r_dims, seed=2026)
    P_q = np.zeros((d, r_dims), dtype=np.float16)
    P_q[:r_dims, :] = rot.astype(np.float16)
    slice_starts = np.array([0, 1, 2, 3, 4], dtype=np.uint32)

    codes, corr = rabitq_encode_residual(np.zeros((4, r_dims), dtype=np.float32), rot)
    row_bytes = 1 + (r_dims // 8) + 2 + 4
    slab = np.zeros((4, row_bytes), dtype=np.uint8)
    slab[:, 1 : 1 + (r_dims // 8)] = codes
    slab[:, 1 + (r_dims // 8) : 3 + (r_dims // 8)] = corr.view(np.uint8).reshape(4, 2)
    slab[:, 3 + (r_dims // 8) :] = np.arange(4, dtype=np.uint32).view(np.uint8).reshape(4, 4)

    raw_frame = bytearray()
    for _, _, txt in passages:
        b = txt.encode("utf-8")
        raw_frame.extend(struct.pack("<H", len(b)))
        raw_frame.extend(b)
    cframe = zstd.ZstdCompressor(level=3).compress(bytes(raw_frame))
    fidx = struct.pack("<2Q", 0, len(cframe))

    gkeys = [f"{t}\x1f{s}" for t, s, _ in passages]
    fc_keys = shrink_encode_front_coded(gkeys)
    macro_blob = CorpusMacroCodec([]).serialize()
    rle = b"".join(struct.pack("<H", 1) for _ in passages)
    raw_meta = struct.pack("<II", len(fc_keys), len(macro_blob)) + fc_keys + macro_blob + rle
    meta_blob = zstd.ZstdCompressor(level=3).compress(raw_meta)

    blobs = [
        ("c0_q", c0_q.tobytes()),
        ("c0_scales", c0_scales.tobytes()),
        ("c1", c1.tobytes()),
        ("pq", P_q.tobytes()),
        ("mu", mu.tobytes()),
        ("slice_starts", slice_starts.tobytes()),
        ("slab", slab.tobytes()),
        ("dict", b""),
        ("meta", meta_blob),
        ("frame_idx", fidx),
        ("frames", cframe),
    ]
    sections = {}
    cur = len(MAGIC_V2)
    for name, b in blobs:
        sections[name] = [cur, len(b)]
        cur += len(b)

    footer = json.dumps(
        {
            "format": "apack-v2-ivf-rabitq",
            "library_name": "Synthetic V2",
            "model": "voyageai/voyage-4-nano",
            "dims": d,
            "K": K,
            "n_c1": n_c1,
            "rabitq_dims": r_dims,
            "row_bytes": row_bytes,
            "num_passages": 4,
            "num_indexed": 4,
            "num_groups": 4,
            "passages_per_frame": 512,
            "num_frames": 1,
            "elided": False,
            "mode": "balanced",
            "max_chars": 340,
            "source": "Wikipedia",
            "licence": "CC BY-SA 4.0",
            "date": "2026-08",
            "sections": sections,
        }
    ).encode("utf-8")

    pack_path = str(tmp_path / "test_v2.apack")
    with open(pack_path, "wb") as f:
        f.write(MAGIC_V2)
        for _, b in blobs:
            f.write(b)
        f.write(footer)
        f.write(struct.pack("<Q", len(footer)))

    reader = AtomicPackV2Reader(pack_path)
    try:
        hits = reader.search_vector(c0[1], k=2)
        assert hits[0]["title"] == "Saturn"
        assert "icy rings" in hits[0]["text"]

        # Verify whole-article lookup and library_info (Unshut parity)
        art = reader.article("Saturn")
        assert len(art) == 1
        assert art[0]["section"] == "Introduction"
        assert "icy rings" in art[0]["text"]

        info = reader.library_info()
        assert info["num_passages"] == 4
        assert info["no_match_threshold"] == 0.45
    finally:
        reader.close()


def test_extract_fact_sentences():
    body = (
        "The park is very pretty and visitors enjoy walking around. "
        "It was declared a local nature reserve in 2013. "
        "Many trees grow along the gentle hillsides. "
        'Chiharu Shiota introduced "Dialogue with Absence" in 2010.'
    )
    out = extract_fact_sentences(body, max_chars=400)
    assert "2013" in out
    assert "Dialogue with Absence" in out
    assert "pretty" not in out
    assert extract_fact_sentences("It was a pleasant and calm afternoon with soft clouds.") == ""


def test_apack_v2_hybrid_entity_routing_unsorted_and_lzma(tmp_path):
    """Verifies unsorted group_keys article(), LZMA frames, and hybrid title routing."""
    rng = np.random.default_rng(99)
    d, K, n_c1, r_dims = 64, 4, 2, 32
    # Deliberately out-of-order titles (matching real KPACKv04 block order)
    passages = [
        ("James Vernon the Younger", "Introduction", "James Vernon the Younger was an envoy to Denmark from 1702 to 1707."),
        ("Alexandra Park", "Introduction", "Alexandra Park may refer to:"),
        ("Alexandra Park, London", "Introduction", "Alexandra Park is a 200-acre park in north London."),
        ("Alexandra Park, London", "History", "Alexandra Park was declared a local nature reserve in 2013."),
        ("Faraday Lectureship Prize", "Recipients", "The 1953 Faraday Lectureship Prize winner was Christopher Kelk Ingold."),
        ("Randolph College", "Academics", "In 2021 Randolph College adopted the TAKE2 curriculum model."),
    ]
    c0 = rng.standard_normal((K, d)).astype(np.float32)
    c0 /= np.linalg.norm(c0, axis=1, keepdims=True)
    c0_max = np.maximum(np.max(np.abs(c0), axis=1), 1e-8)
    c0_scales = (c0_max / 127.0).astype(np.float16)
    c0_q = np.clip(np.rint(c0 / c0_scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)

    c1 = np.zeros((n_c1, d), dtype=np.float16)
    mu = np.zeros(d, dtype=np.float32)
    rot = generate_orthogonal_matrix(r_dims, seed=2026)
    P_q = np.zeros((d, r_dims), dtype=np.float16)
    P_q[:r_dims, :] = rot.astype(np.float16)
    slice_starts = np.array([0, 2, 4, 5, 6], dtype=np.uint32)

    codes, corr = rabitq_encode_residual(np.zeros((len(passages), r_dims), dtype=np.float32), rot)
    row_bytes = 1 + (r_dims // 8) + 2 + 4
    slab = np.zeros((len(passages), row_bytes), dtype=np.uint8)
    slab[:, 1 : 1 + (r_dims // 8)] = codes
    slab[:, 1 + (r_dims // 8) : 3 + (r_dims // 8)] = corr.view(np.uint8).reshape(len(passages), 2)
    slab[:, 3 + (r_dims // 8) :] = np.arange(len(passages), dtype=np.uint32).view(np.uint8).reshape(len(passages), 4)

    raw_frame = bytearray()
    for _, _, txt in passages:
        b = txt.encode("utf-8")
        raw_frame.extend(struct.pack("<H", len(b)))
        raw_frame.extend(b)
    cframe = lzma.compress(bytes(raw_frame), format=lzma.FORMAT_XZ)
    fidx = struct.pack("<2Q", 0, len(cframe))

    gkeys = [f"{t}\x1f{s}" for t, s, _ in passages]
    fc_keys = shrink_encode_front_coded(gkeys)
    macro_blob = CorpusMacroCodec([]).serialize()
    rle = b"".join(struct.pack("<H", 1) for _ in passages)
    raw_meta = struct.pack("<II", len(fc_keys), len(macro_blob)) + fc_keys + macro_blob + rle
    meta_blob = zstd.ZstdCompressor(level=3).compress(raw_meta)

    blobs = [
        ("c0_q", c0_q.tobytes()),
        ("c0_scales", c0_scales.tobytes()),
        ("c1", c1.tobytes()),
        ("pq", P_q.tobytes()),
        ("mu", mu.tobytes()),
        ("slice_starts", slice_starts.tobytes()),
        ("slab", slab.tobytes()),
        ("dict", b""),
        ("meta", meta_blob),
        ("frame_idx", fidx),
        ("frames", cframe),
    ]
    sections = {}
    cur = len(MAGIC_V2)
    for name, b in blobs:
        sections[name] = [cur, len(b)]
        cur += len(b)

    footer = json.dumps(
        {
            "format": "apack-v2-ivf-rabitq",
            "library_name": "Synthetic LZMA V2",
            "model": "voyageai/voyage-4-nano",
            "dims": d,
            "K": K,
            "n_c1": n_c1,
            "rabitq_dims": r_dims,
            "row_bytes": row_bytes,
            "num_passages": len(passages),
            "num_indexed": len(passages),
            "num_groups": len(passages),
            "passages_per_frame": 512,
            "num_frames": 1,
            "elided": False,
            "mode": "facts",
            "frame_codec": "lzma",
            "max_chars": 1200,
            "source": "Wikipedia",
            "licence": "CC BY-SA 4.0",
            "date": "2026-08",
            "sections": sections,
        }
    ).encode("utf-8")

    pack_path = str(tmp_path / "test_v2_lzma.apack")
    with open(pack_path, "wb") as f:
        f.write(MAGIC_V2)
        for _, b in blobs:
            f.write(b)
        f.write(footer)
        f.write(struct.pack("<Q", len(footer)))

    reader = AtomicPackV2Reader(pack_path)
    try:
        # Unsorted article() lookup finds both sections in LZMA frame
        art = reader.article("Alexandra Park, London")
        assert len(art) == 2
        assert "2013" in art[1]["text"]

        # Hybrid entity router finds exact, disambiguated, and prefix titles from natural-language questions
        assert 0 in reader._match_query_title_pids("First year James Vernon the Younger was envoy to Denmark?")
        # Disambiguation stub ("Alexandra Park may refer to:") must NOT block "Alexandra Park, London"
        ap_pids = reader._match_query_title_pids("Year Alexandra Park was declared a local nature reserve?")
        assert 3 in ap_pids
        assert 1 not in ap_pids
        assert 4 in reader._match_query_title_pids("Surname of the 1953 Faraday Lectureship winner?")
        assert 5 in reader._match_query_title_pids("Randolph College's new 2021 curriculum model?")
    finally:
        reader.close()
