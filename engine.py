"""Python bindings, HyperContext-M1 (200K-1M+ Virtual Context) & chat runtime for HyperNeutrino-M1."""
from __future__ import annotations

import array
import ctypes
import hashlib
import json
import os
import queue
import re
import struct
import threading
import unicodedata
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Generator, List, Optional, Dict, Any, Union, Tuple

import jinja2
import numpy as np
from tokenizers import Tokenizer

HN_VOCAB_SIZE = 200058

SPEED_MODES = {
    "lossless": 0,
    "balanced": 1,
    "ultra": 2,
}
SPEED_MODE_NAMES = {0: "lossless", 1: "balanced", 2: "ultra"}


def parse_speed_mode(mode: Union[str, int, None], default: int = 2) -> int:
    if mode is None:
        return default
    if isinstance(mode, int):
        return max(0, min(2, mode))
    s = str(mode).strip().lower()
    if s in SPEED_MODES:
        return SPEED_MODES[s]
    if s.isdigit():
        return max(0, min(2, int(s)))
    return default

# Neutrino-2 special control token IDs (verified from tokenizer.json)
TOK_MSG_USER    = 200000
TOK_MSG_MODEL   = 200001
TOK_MSG_SYS     = 200002
TOK_MSG_TOOL    = 200003
TOK_TEXT_OPEN   = 200004
TOK_EOS         = 200006
TOK_THINK_OPEN  = 200008
TOK_END_MSG     = 200010
TOK_EOS_ALT     = 200011
TOK_TOOL_ERROR  = 200022
TOK_XML_OPEN    = 200024
TOK_INVOKE_JSON = 200049
TOK_INVOKE_TEXT = 200057

_SPECIAL_TOK_MARKERS: Dict[int, str] = {
    TOK_MSG_MODEL:   "<|message_model|>",
    TOK_TEXT_OPEN:   "<|content_text|>",
    TOK_THINK_OPEN:  "<|content_thinking|>",
    TOK_END_MSG:     "<|end_message|>",
    TOK_INVOKE_JSON: "<|content_invoke_tool_json|>",
    TOK_INVOKE_TEXT: "<|content_invoke_tool_text|>",
    TOK_EOS:         "<|content_model_end_sampling|>",
    TOK_EOS_ALT:     "<|end_turn|>",
}

EFFORT_THINK_BUDGET = {
    "none": 0,
    "minimal": 512,
    "low": 2048,
    "medium": 4096,
    "high": 12288,
    "xhigh": 16384,
    "max": 16384,
}

# Vocab flags matching hyper_context.hpp
VF_NEWLINE    = 1 << 0
VF_PARA_BREAK = 1 << 1
VF_SENT_END   = 1 << 2
VF_STRUCT     = 1 << 3
VF_CONTENT    = 1 << 4
VF_DIGIT      = 1 << 5
VF_ENTITY     = 1 << 6
VF_STOPWORD   = 1 << 7

_STOPWORDS = frozenset({
    # English ultra-high-frequency stopwords
    "the", "of", "and", "to", "in", "is", "it", "for", "on", "with", "as", "at", "by",
    "this", "that", "from", "be", "are", "was", "were", "have", "has", "had", "not",
    "but", "or", "if", "an", "can", "will", "would", "could", "should", "been", "being",
    "they", "them", "their", "you", "your", "we", "our", "he", "she", "his", "her", "its",
    "which", "who", "what", "when", "where", "there", "here", "than", "then", "also",
    "into", "about", "over", "after", "before", "such", "some", "more", "most", "very",
    # Portuguese ultra-high-frequency stopwords
    "de", "da", "do", "dos", "das", "que", "em", "para", "com", "um", "uma", "uns", "umas",
    "por", "os", "as", "na", "no", "nos", "nas", "se", "ao", "aos", "ou", "mais", "como",
    "mas", "foi", "ser", "sao", "esta", "estao", "isso", "isto", "este", "esse", "essa",
    "ele", "ela", "eles", "elas", "voce", "voces", "seu", "sua", "seus", "suas", "meu",
    "minha", "pelo", "pela", "pelos", "pelas", "entre", "sobre", "sem", "ate", "ja",
    "tambem", "muito", "pode", "podem", "tem", "ter", "seu", "num", "numa", "qual",
})

_CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\b)|[0-9]+")


def parse_ctx_spec(spec: Union[int, str, None], default: int = 262144) -> int:
    """Parse context lengths like 200k, 256k, 512k, 1m, or integer token counts."""
    if spec is None:
        return default
    if isinstance(spec, int):
        return max(1024, min(spec, 1048576))
    s = str(spec).strip().lower()
    if not s:
        return default
    named = {
        "8k": 8192,
        "16k": 16384,
        "24k": 24576,
        "32k": 32768,
        "64k": 65536,
        "65k": 65536,
        "128k": 131072,
        "131k": 131072,
        "200k": 204800,
        "256k": 262144,
        "262k": 262144,
        "512k": 524288,
        "1m": 1048576,
    }
    if s in named:
        return named[s]
    if s.endswith("k") and s[:-1].isdigit():
        return max(1024, min(int(s[:-1]) * 1024, 1048576))
    if s.endswith("m") and s[:-1].isdigit():
        return max(1024, min(int(s[:-1]) * 1024 * 1024, 1048576))
    if s.isdigit():
        return max(1024, min(int(s), 1048576))
    raise ValueError(f"Invalid context length: {spec!r}. Examples: 16k, 200k, 256k, 512k, 1m.")


def _fnv1a_32(s: str) -> int:
    h = 2166136261
    for b in s.encode("ascii", errors="ignore"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _fold_ascii(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _build_or_load_vocab_meta(tok_dir: Path, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build or load cached compact normalized vocab table (~2 MB, loads in ~2 ms after first build)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_path = cache_dir / "vocab_meta_v1.bin"
    if bin_path.exists():
        try:
            raw = bin_path.read_bytes()
            if len(raw) >= 16 and raw[:8] == b"HNVM0001":
                vocab_n, total_stems = struct.unpack_from("<II", raw, 8)
                off = 16
                flags_end = off + vocab_n
                soff_end = flags_end + (vocab_n + 1) * 4
                sh_end = soff_end + total_stems * 4
                if vocab_n == HN_VOCAB_SIZE and sh_end == len(raw):
                    flags = np.frombuffer(raw, dtype=np.uint8, count=vocab_n, offset=off).copy()
                    stem_off = np.frombuffer(raw, dtype=np.uint32, count=vocab_n + 1, offset=flags_end).copy()
                    stem_hashes = np.frombuffer(raw, dtype=np.uint32, count=total_stems, offset=soff_end).copy()
                    return flags, stem_off, stem_hashes
        except Exception:
            pass

    # Build once from tokenizer.json (~0.25s)
    tok_json = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_map: Dict[str, int] = tok_json.get("model", {}).get("vocab", {})
    id_to_raw: List[str] = [""] * HN_VOCAB_SIZE
    for piece, tid in vocab_map.items():
        if 0 <= tid < HN_VOCAB_SIZE:
            id_to_raw[tid] = piece

    # Standard GPT-2 / tiktoken byte-level unicode decoder map
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs)}

    flags = np.zeros(HN_VOCAB_SIZE, dtype=np.uint8)
    stem_off = np.zeros(HN_VOCAB_SIZE + 1, dtype=np.uint32)
    stems_list: List[int] = []

    for tid in range(HN_VOCAB_SIZE):
        stem_off[tid] = len(stems_list)
        if tid >= 200000:
            flags[tid] = VF_STRUCT
            continue
        raw_p = id_to_raw[tid]
        if not raw_p:
            continue
        # Decode byte-level BPE piece safely
        if all(ch in u2b for ch in raw_p):
            try:
                text = bytes(u2b[ch] for ch in raw_p).decode("utf-8", errors="ignore")
            except Exception:
                text = raw_p
        else:
            text = raw_p.replace("Ġ", " ").replace("Ċ", "\n")

        fl = 0
        if "\n\n" in text:
            fl |= VF_PARA_BREAK | VF_NEWLINE
        elif "\n" in text:
            fl |= VF_NEWLINE
        if any(c in text for c in (".", "?", "!", ";")):
            fl |= VF_SENT_END
        stripped = text.strip()
        if stripped.startswith("#") or "```" in stripped or stripped in ("def", "class", "function", "struct", "fn"):
            fl |= VF_STRUCT

        has_alnum = any(c.isalnum() for c in text)
        if has_alnum:
            fl |= VF_CONTENT
            if any(c.isdigit() for c in text):
                fl |= VF_DIGIT
            if any(c.isupper() for c in stripped) or "_" in stripped:
                fl |= VF_ENTITY

            folded = _fold_ascii(stripped)
            low_clean = re.sub(r"[^a-zA-Z0-9]+", " ", folded).strip().lower()
            if low_clean in _STOPWORDS or len(low_clean) <= 1:
                if not (fl & VF_DIGIT):
                    fl |= VF_STOPWORD

            # Extract normalized stems (full folded lower + CamelCase/snake_case sub-words + 5-char morph prefix)
            seen_h: List[int] = []
            if len(low_clean) >= 2 and low_clean not in _STOPWORDS:
                h_full = _fnv1a_32(low_clean)
                seen_h.append(h_full)
                if len(low_clean) >= 6 and " " not in low_clean and low_clean.isalpha():
                    h_pref = _fnv1a_32("p:" + low_clean[:5])
                    if h_pref not in seen_h:
                        seen_h.append(h_pref)
            # CamelCase & snake_case sub-identifiers (critical for code search across 200K!)
            parts = _CAMEL_RE.findall(folded)
            if len(parts) >= 2:
                for pt in parts[:4]:
                    pl = pt.lower()
                    if len(pl) >= 2 and pl not in _STOPWORDS:
                        hp = _fnv1a_32(pl)
                        if hp not in seen_h:
                            seen_h.append(hp)
            stems_list.extend(seen_h[:4])

        flags[tid] = fl

    stem_off[HN_VOCAB_SIZE] = len(stems_list)
    stem_hashes = np.asarray(stems_list, dtype=np.uint32)

    try:
        tmp = bin_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write(b"HNVM0001")
            f.write(struct.pack("<II", HN_VOCAB_SIZE, len(stem_hashes)))
            f.write(flags.tobytes())
            f.write(stem_off.tobytes())
            f.write(stem_hashes.tobytes())
        tmp.replace(bin_path)
    except Exception:
        pass

    return flags, stem_off, stem_hashes


class _HnConfig(ctypes.Structure):
    _fields_ = [
        ("dylib_path", ctypes.c_char_p),
        ("model_path", ctypes.c_char_p),
        ("metallib_path", ctypes.c_char_p),
        ("draft_path", ctypes.c_char_p),
        ("kv_cache_dir", ctypes.c_char_p),
        ("kv_mode", ctypes.c_char_p),
        ("max_seq", ctypes.c_uint32),
        ("prefill_chunk", ctypes.c_uint32),
        ("gpu_mem_frac", ctypes.c_float),
        ("enable_eagle3", ctypes.c_int32),
        ("warm_psos", ctypes.c_int32),
        ("surgical_madvise", ctypes.c_int32),
        ("quiet", ctypes.c_int32),
        # HyperContext-M1 fields
        ("phys_max_seq", ctypes.c_uint32),
        ("active_ctx_budget", ctypes.c_uint32),
        ("page_size", ctypes.c_uint32),
        ("kv_blk_skip", ctypes.c_int32),
        ("enable_virtual_ctx", ctypes.c_int32),
        ("enable_semantic_ctx", ctypes.c_int32),
        ("enable_multihop_ctx", ctypes.c_int32),
        # Super Engine v2
        ("speed_mode", ctypes.c_int32),
        ("bridge_path", ctypes.c_char_p),
    ]


class _HnGenParams(ctypes.Structure):
    _fields_ = [
        ("max_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("rep_penalty", ctypes.c_float),
        ("rep_window", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
        ("has_seed", ctypes.c_int32),
        ("allow_eagle3", ctypes.c_int32),
        ("allow_suffix", ctypes.c_int32),
        ("force_m1_only", ctypes.c_int32),
        ("k_max_eagle3", ctypes.c_uint32),
        ("k_max_suffix", ctypes.c_uint32),
        ("stop_token_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("num_stop_tokens", ctypes.c_uint32),
        ("sys_prefix_len", ctypes.c_uint32),
        ("thinking_budget", ctypes.c_int32),
        ("think_start_tok", ctypes.c_uint32),
        ("think_end_tok", ctypes.c_uint32),
        ("text_open_tok", ctypes.c_uint32),
        ("model_open_tok", ctypes.c_uint32),
        ("query_ids", ctypes.POINTER(ctypes.c_uint32)),
        ("query_len", ctypes.c_uint32),
        ("active_budget_override", ctypes.c_uint32),
        ("speed_mode", ctypes.c_int32),
    ]


class _HnTelemetry(ctypes.Structure):
    _fields_ = [
        ("chip_name", ctypes.c_char * 64),
        ("gpu_cores", ctypes.c_uint32),
        ("cpu_p_cores", ctypes.c_uint32),
        ("cpu_e_cores", ctypes.c_uint32),
        ("total_ram_bytes", ctypes.c_uint64),
        ("gpu_budget_bytes", ctypes.c_uint64),
        ("gpu_allocated_bytes", ctypes.c_uint64),
        ("phys_footprint_bytes", ctypes.c_uint64),
        ("compressed_bytes", ctypes.c_uint64),
        ("os_available_bytes", ctypes.c_uint64),
        ("memory_pressure_level", ctypes.c_int32),
        ("max_seq", ctypes.c_uint32),
        ("phys_max_seq", ctypes.c_uint32),
        ("active_ctx_budget", ctypes.c_uint32),
        ("kv_pos", ctypes.c_uint32),
        ("kv_bytes", ctypes.c_uint64),
        ("kv_mode", ctypes.c_char * 16),
        ("kv_blk_skip_active", ctypes.c_int32),
        ("chunked_prefill_ready", ctypes.c_int32),
        ("eagle3_loaded", ctypes.c_int32),
        ("eagle3_active", ctypes.c_int32),
        ("eagle3_sleeping", ctypes.c_int32),
        ("init_time_s", ctypes.c_double),
        ("last_prompt_tokens", ctypes.c_uint32),
        ("last_cached_tokens", ctypes.c_uint32),
        ("last_prefilled_tokens", ctypes.c_uint32),
        ("last_prefill_s", ctypes.c_double),
        ("last_prefill_tok_s", ctypes.c_double),
        ("last_prefill_path", ctypes.c_char * 32),
        ("last_gen_tokens", ctypes.c_uint32),
        ("last_decode_s", ctypes.c_double),
        ("last_decode_tok_s", ctypes.c_double),
        ("last_ttft_ms", ctypes.c_double),
        ("last_t1_ema_ms", ctypes.c_double),
        ("last_draft_ema_ms", ctypes.c_double),
        ("last_avg_accepted", ctypes.c_double),
        ("last_eagle3_steps", ctypes.c_uint64),
        ("last_eagle3_accepted", ctypes.c_uint64),
        ("last_suffix_steps", ctypes.c_uint64),
        ("last_suffix_accepted", ctypes.c_uint64),
        ("last_m1_steps", ctypes.c_uint64),
        ("last_sampler_us", ctypes.c_uint64),
        ("last_suffix_us", ctypes.c_uint64),
        ("prefix_cache_hits", ctypes.c_uint64),
        # HyperContext-M1 telemetry
        ("virtual_ctx_enabled", ctypes.c_int32),
        ("last_virtual_active", ctypes.c_int32),
        ("last_virtual_input_tokens", ctypes.c_uint32),
        ("last_active_prompt_tokens", ctypes.c_uint32),
        ("last_total_pages", ctypes.c_uint32),
        ("last_selected_pages", ctypes.c_uint32),
        ("last_multihop_pages", ctypes.c_uint32),
        ("last_ctx_index_ms", ctypes.c_double),
        ("last_ctx_retrieve_ms", ctypes.c_double),
        ("ctx_ram_bytes", ctypes.c_uint64),
        ("ctx_nvme_spilled", ctypes.c_int32),
        ("last_ctx_compression", ctypes.c_double),
        # Super Engine v2 telemetry
        ("speed_mode", ctypes.c_int32),
        ("bridge_loaded", ctypes.c_int32),
        ("bridge_val_cos", ctypes.c_double),
        ("last_t2_gated_calls", ctypes.c_uint64),
        ("last_suffix64_accepted", ctypes.c_uint64),
    ]


class _HnPageHit(ctypes.Structure):
    _fields_ = [
        ("page_id", ctypes.c_uint32),
        ("start_tok", ctypes.c_uint32),
        ("end_tok", ctypes.c_uint32),
        ("role_tok", ctypes.c_uint32),
        ("score", ctypes.c_float),
        ("is_multihop", ctypes.c_int32),
    ]


class _HnHwProbe(ctypes.Structure):
    _fields_ = [
        ("device_name", ctypes.c_char * 64),
        ("gpu_cores", ctypes.c_uint32),
        ("cpu_p_cores", ctypes.c_uint32),
        ("cpu_e_cores", ctypes.c_uint32),
        ("total_ram_bytes", ctypes.c_uint64),
        ("recommended_working_set_bytes", ctypes.c_uint64),
        ("max_buffer_bytes", ctypes.c_uint64),
        ("max_threadgroup_mem_bytes", ctypes.c_uint64),
        ("measured_mem_bw_gbps", ctypes.c_double),
        ("measured_fp16_tflops", ctypes.c_double),
    ]


_TOKEN_CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p)


@dataclass
class HardwareProbe:
    device_name: str
    gpu_cores: int
    cpu_p_cores: int
    cpu_e_cores: int
    total_ram_gb: float
    recommended_working_set_gb: float
    max_buffer_gb: float
    max_threadgroup_kb: float
    measured_mem_bw_gbps: float
    measured_fp16_tflops: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PageHit:
    page_id: int
    start_tok: int
    end_tok: int
    role_tok: int
    score: float
    is_multihop: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Telemetry:
    chip_name: str
    gpu_cores: int
    cpu_p_cores: int
    cpu_e_cores: int
    total_ram_gb: float
    gpu_budget_gb: float
    gpu_allocated_gb: float
    phys_footprint_gb: float
    compressed_gb: float
    os_available_gb: float
    memory_pressure: str
    max_seq: int
    phys_max_seq: int
    active_ctx_budget: int
    kv_pos: int
    kv_mb: float
    kv_mode: str
    kv_blk_skip_active: bool
    chunked_prefill_ready: bool
    eagle3_loaded: bool
    eagle3_active: bool
    eagle3_sleeping: bool
    init_time_s: float
    last_prompt_tokens: int
    last_cached_tokens: int
    last_prefilled_tokens: int
    last_prefill_s: float
    last_prefill_tok_s: float
    last_prefill_path: str
    last_gen_tokens: int
    last_decode_s: float
    last_decode_tok_s: float
    last_ttft_ms: float
    last_t1_ema_ms: float
    last_draft_ema_ms: float
    last_avg_accepted: float
    last_eagle3_steps: int
    last_eagle3_accepted: int
    last_suffix_steps: int
    last_suffix_accepted: int
    last_m1_steps: int
    last_sampler_us: int
    last_suffix_us: int
    prefix_cache_hits: int
    # HyperContext-M1 metrics
    virtual_ctx_enabled: bool
    last_virtual_active: bool
    last_virtual_input_tokens: int
    last_active_prompt_tokens: int
    last_total_pages: int
    last_selected_pages: int
    last_multihop_pages: int
    last_ctx_index_ms: float
    last_ctx_retrieve_ms: float
    ctx_ram_mb: float
    ctx_nvme_spilled: bool
    last_ctx_compression: float
    # Super Engine v2 metrics
    speed_mode: str = "ultra"
    bridge_loaded: bool = False
    bridge_val_cos: float = 0.0
    last_t2_gated_calls: int = 0
    last_suffix64_accepted: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GenerationChunk:
    token_id: int
    text_delta: str
    thinking_delta: str
    source: str  # "m1" | "eagle3" | "suffix" | "bonus" | "control"
    done: bool = False
    telemetry: Optional[Telemetry] = None
    tool_call: Optional[Dict[str, Any]] = None
    stopped_by_stop_str: bool = False
    tool_delta: str = ""


def _sanitize_invalid_json_escapes(s: str) -> str:
    """Fix raw Python backslashes (e.g. \\x, \\a, \\y, \\#) inside JSON string literals."""
    return re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', s)


def parse_tool_payload(raw: str, fallback_name: str = "") -> Optional[Tuple[str, str]]:
    """Parse (name, arguments JSON string) from Neutrino-2 tool-call JSON, tolerating invalid escapes, trailing text, or missing braces."""
    s = (raw or "").strip()
    if not s:
        return None

    def _try_parse(cand: str) -> Optional[Any]:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        try:
            obj_dec, _end = json.JSONDecoder().raw_decode(cand)
            return obj_dec
        except json.JSONDecodeError:
            pass
        depth, in_str, esc = 0, False, False
        for ch in cand:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
        if 0 < depth <= 4 and not in_str:
            try:
                return json.loads(cand + "}" * depth)
            except json.JSONDecodeError:
                pass
        return None

    obj = _try_parse(s)
    if obj is None and "\\" in s:
        s_clean = _sanitize_invalid_json_escapes(s)
        if s_clean != s:
            obj = _try_parse(s_clean)
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or (fallback_name or "").strip()
    if not isinstance(name, str) or not name:
        return None
    if "args" in obj:
        args = obj["args"]
    elif "arguments" in obj:
        args = obj["arguments"]
    else:
        args = {k: v for k, v in obj.items() if k != "name"}
    # Unwrap accidental double-nesting like {"args": {"path": ...}}
    if isinstance(args, dict) and set(args.keys()) == {"args"} and isinstance(args["args"], dict):
        args = args["args"]
    if isinstance(args, str):
        try:
            json.loads(args)
        except json.JSONDecodeError:
            san = _sanitize_invalid_json_escapes(args)
            try:
                json.loads(san)
                return name, san
            except json.JSONDecodeError:
                return None
        return name, args
    return name, json.dumps(args, ensure_ascii=False)


class NeutrinoStreamParser:
    """Streaming parser turning Neutrino-2 raw output markers into OpenAI reasoning, content & tool_call events."""

    _MARKERS = [
        ("<|content_thinking|>", "START_TH"),
        ("<|content_text|>", "START_TX"),
        ("<|content_invoke_tool_json|>", "START_TL"),
        ("<|content_invoke_tool_text|>", "START_TL"),
        ("<|message_model|>", "START_HDR"),
        ("<|end_message|>", "END_MSG"),
        ("<|content_model_end_sampling|>", "DROP"),
        ("<|end_turn|>", "DROP"),
    ]

    def __init__(self, stops: Optional[List[str]] = None, initial_mode: str = "init", emit_tool_deltas: bool = False):
        self.stops = [x for x in (stops or []) if x]
        self.hold = max((len(x) for x in self.stops), default=1) - 1
        self.mode = initial_mode
        self.emit_tool_deltas = emit_tool_deltas
        self.pending = ""
        self.header = ""
        self.tool_buf = ""
        self.n_tool_calls = 0
        self.stopped = False
        self.content = ""
        self.content_tail = ""
        self.reasoning = ""
        self.tool_calls: List[Dict[str, Any]] = []

    def _content(self, txt: str, out: List[Tuple[str, Any]], final: bool = False) -> None:
        if self.stopped or (not txt and not final):
            return
        if not self.stops:
            if txt:
                self.content += txt
                out.append(("content", txt))
            return
        buf = self.content_tail + txt
        cut = -1
        for sx in self.stops:
            i = buf.find(sx)
            if i != -1 and (cut == -1 or i < cut):
                cut = i
        if cut != -1:
            send = buf[:cut]
            self.content_tail = ""
            self.stopped = True
        elif final:
            send, self.content_tail = buf, ""
        else:
            keep = min(self.hold, len(buf))
            send, self.content_tail = buf[: len(buf) - keep], buf[len(buf) - keep :]
        if send:
            self.content += send
            out.append(("content", send))

    def _tool(self, raw: str, out: List[Tuple[str, Any]]) -> None:
        parsed = parse_tool_payload(raw, self.header)
        if parsed is None:
            raw_s = (raw or "").strip()
            hdr_name = self.header.strip()
            m_name = re.search(r'"name"\s*:\s*"([^"]+)"', raw_s[:160])
            rec_name = (m_name.group(1).strip() if m_name else hdr_name)
            # Never leak broken/truncated JSON from an explicit tool-call block directly into user prose!
            if rec_name and (raw_s.startswith("{") or hdr_name):
                args_err = json.dumps(
                    {
                        "_malformed_json": True,
                        "_raw_preview": raw_s[:260],
                    },
                    ensure_ascii=False,
                )
                call = {
                    "index": self.n_tool_calls,
                    "id": f"call_{uuid.uuid4().hex[:24]}",
                    "type": "function",
                    "function": {"name": rec_name, "arguments": args_err},
                }
                self.tool_calls.append({"id": call["id"], "type": "function", "function": dict(call["function"])})
                self.n_tool_calls += 1
                out.append(("tool_call", call))
                return
            self._content(raw_s, out)
            return
        name, args = parsed
        call = {
            "index": self.n_tool_calls,
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        }
        self.tool_calls.append({"id": call["id"], "type": "function", "function": dict(call["function"])})
        self.n_tool_calls += 1
        out.append(("tool_call", call))

    def _emit(self, txt: str, out: List[Tuple[str, Any]]) -> None:
        if not txt:
            return
        if self.mode == "think":
            self.reasoning += txt
            out.append(("reasoning_content", txt))
        elif self.mode == "tool":
            self.tool_buf += txt
            if self.emit_tool_deltas:
                out.append(("tool_delta", txt))
        elif self.mode == "header":
            self.header += txt
        else:
            self._content(txt, out)

    def feed(self, s: str, final: bool = False) -> List[Tuple[str, Any]]:
        out: List[Tuple[str, Any]] = []
        if self.stopped:
            return out
        buf = self.pending + s
        self.pending = ""
        while buf:
            if not final:
                lt = buf.rfind("<|")
                if lt != -1 and "|>" not in buf[lt:]:
                    self.pending = buf[lt:]
                    buf = buf[:lt]
                    if not buf:
                        break
            hit = None
            for tag, act in self._MARKERS:
                i = buf.find(tag)
                if i != -1 and (hit is None or i < hit[0]):
                    hit = (i, tag, act)
            if hit is None:
                self._emit(buf, out)
                break
            i, tag, act = hit
            self._emit(buf[:i], out)
            buf = buf[i + len(tag) :]
            if act == "START_TH":
                self.mode, self.header = "think", ""
            elif act == "START_TX":
                self.mode, self.header = "text", ""
            elif act == "START_TL":
                self.mode, self.tool_buf = "tool", ""
                if self.emit_tool_deltas:
                    out.append(("tool_delta", f"\x00TOOL:{self.header.strip()}\x00"))
            elif act in ("START_HDR", "END_MSG"):
                if self.mode == "tool" and self.tool_buf:
                    self._tool(self.tool_buf, out)
                    self.tool_buf = ""
                self.mode, self.header = "header", ""
            if self.stopped:
                break
        return out

    def finish(self) -> List[Tuple[str, Any]]:
        out = self.feed("", final=True) if self.pending else []
        if self.mode == "tool" and self.tool_buf and not self.stopped:
            self._tool(self.tool_buf, out)
            self.tool_buf = ""
        self._content("", out, final=True)
        return out


def _telem_from_c(t: _HnTelemetry) -> Telemetry:
    pmap = {0: "normal", 1: "warn", 2: "critical"}
    return Telemetry(
        chip_name=t.chip_name.decode("utf-8", errors="ignore"),
        gpu_cores=int(t.gpu_cores),
        cpu_p_cores=int(t.cpu_p_cores),
        cpu_e_cores=int(t.cpu_e_cores),
        total_ram_gb=round(t.total_ram_bytes / 1e9, 2),
        gpu_budget_gb=round(t.gpu_budget_bytes / 1e9, 3),
        gpu_allocated_gb=round(t.gpu_allocated_bytes / 1e9, 3),
        phys_footprint_gb=round(t.phys_footprint_bytes / 1e9, 3),
        compressed_gb=round(t.compressed_bytes / 1e9, 3),
        os_available_gb=round(t.os_available_bytes / 1e9, 3),
        memory_pressure=pmap.get(int(t.memory_pressure_level), "unknown"),
        max_seq=int(t.max_seq),
        phys_max_seq=int(t.phys_max_seq),
        active_ctx_budget=int(t.active_ctx_budget),
        kv_pos=int(t.kv_pos),
        kv_mb=round(t.kv_bytes / 1e6, 2),
        kv_mode=t.kv_mode.decode("utf-8", errors="ignore"),
        kv_blk_skip_active=bool(t.kv_blk_skip_active),
        chunked_prefill_ready=bool(t.chunked_prefill_ready),
        eagle3_loaded=bool(t.eagle3_loaded),
        eagle3_active=bool(t.eagle3_active),
        eagle3_sleeping=bool(t.eagle3_sleeping),
        init_time_s=round(t.init_time_s, 3),
        last_prompt_tokens=int(t.last_prompt_tokens),
        last_cached_tokens=int(t.last_cached_tokens),
        last_prefilled_tokens=int(t.last_prefilled_tokens),
        last_prefill_s=round(t.last_prefill_s, 4),
        last_prefill_tok_s=round(t.last_prefill_tok_s, 2),
        last_prefill_path=t.last_prefill_path.decode("utf-8", errors="ignore"),
        last_gen_tokens=int(t.last_gen_tokens),
        last_decode_s=round(t.last_decode_s, 4),
        last_decode_tok_s=round(t.last_decode_tok_s, 2),
        last_ttft_ms=round(t.last_ttft_ms, 1),
        last_t1_ema_ms=round(t.last_t1_ema_ms, 2),
        last_draft_ema_ms=round(t.last_draft_ema_ms, 2),
        last_avg_accepted=round(t.last_avg_accepted, 3),
        last_eagle3_steps=int(t.last_eagle3_steps),
        last_eagle3_accepted=int(t.last_eagle3_accepted),
        last_suffix_steps=int(t.last_suffix_steps),
        last_suffix_accepted=int(t.last_suffix_accepted),
        last_m1_steps=int(t.last_m1_steps),
        last_sampler_us=int(t.last_sampler_us),
        last_suffix_us=int(t.last_suffix_us),
        prefix_cache_hits=int(t.prefix_cache_hits),
        virtual_ctx_enabled=bool(t.virtual_ctx_enabled),
        last_virtual_active=bool(t.last_virtual_active),
        last_virtual_input_tokens=int(t.last_virtual_input_tokens),
        last_active_prompt_tokens=int(t.last_active_prompt_tokens),
        last_total_pages=int(t.last_total_pages),
        last_selected_pages=int(t.last_selected_pages),
        last_multihop_pages=int(t.last_multihop_pages),
        last_ctx_index_ms=round(t.last_ctx_index_ms, 2),
        last_ctx_retrieve_ms=round(t.last_ctx_retrieve_ms, 2),
        ctx_ram_mb=round(t.ctx_ram_bytes / 1e6, 2),
        ctx_nvme_spilled=bool(t.ctx_nvme_spilled),
        last_ctx_compression=round(t.last_ctx_compression, 2),
        speed_mode=SPEED_MODE_NAMES.get(int(t.speed_mode), "ultra"),
        bridge_loaded=bool(t.bridge_loaded),
        bridge_val_cos=round(float(t.bridge_val_cos), 4),
        last_t2_gated_calls=int(t.last_t2_gated_calls),
        last_suffix64_accepted=int(t.last_suffix64_accepted),
    )


def _discover_paths() -> Dict[str, Path]:
    here = Path(__file__).resolve().parent
    hyper_dylib = here / "native" / "build" / "libhyper_neutrino_m1.dylib"

    candidates = [
        Path.home() / ".local/share/uv/tools/fermion-research/lib/python3.12/site-packages/fermion/_neutrino2",
    ]
    try:
        import fermion._neutrino2 as n2mod
        candidates.insert(0, Path(n2mod.__file__).resolve().parent)
    except Exception:
        pass

    n2_root = next((c for c in candidates if (c / "native" / "libfermion_n2.dylib").exists()), None)
    if n2_root is None:
        raise FileNotFoundError("Could not locate fermion._neutrino2 native assets. Ensure fermion-research is installed.")

    models_dir = Path(os.environ.get("FERMION_MODEL_DIR", str(Path.home() / ".fermion" / "models"))).expanduser()
    weights = models_dir / "neutrino-2-mac.weights"
    draft = models_dir / "neutrino-2-draft-mac-v4.weights"
    if not weights.exists():
        raise FileNotFoundError(f"Neutrino-2 weights not found at {weights}")

    bridge_v3 = here / "native" / "bridge_36l_v3.bin"
    bridge_v2 = here / "native" / "bridge_36l_v2.bin"
    bridge = bridge_v3 if bridge_v3.exists() else bridge_v2
    return {
        "hyper_dylib": hyper_dylib,
        "fv51_dylib": n2_root / "native" / "libfermion_n2.dylib",
        "metallib": n2_root / "native" / "fermion_n2.metallib",
        "tokenizer_dir": n2_root / "tokenizer",
        "weights": weights,
        "draft": draft if draft.exists() else Path(""),
        "bridge": bridge if bridge.exists() else Path(""),
        "kv_cache_dir": Path.home() / ".cache" / "hyper_neutrino" / "kvsnap",
        "meta_cache_dir": Path.home() / ".cache" / "hyper_neutrino",
    }


def _load_hyper_lib(dylib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dylib_path))
    lib.hn_create.argtypes = [ctypes.POINTER(_HnConfig)]
    lib.hn_create.restype = ctypes.c_void_p
    lib.hn_destroy.argtypes = [ctypes.c_void_p]
    lib.hn_destroy.restype = None
    lib.hn_reset_cache.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.hn_reset_cache.restype = None
    lib.hn_set_vocab_meta.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    lib.hn_set_vocab_meta.restype = None
    lib.hn_set_ctx_markers.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    lib.hn_set_ctx_markers.restype = None
    if hasattr(lib, "hn_set_agent_notice"):
        lib.hn_set_agent_notice.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_uint32,
        ]
        lib.hn_set_agent_notice.restype = None
    lib.hn_plan_virtual_context.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(_HnPageHit),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(_HnTelemetry),
    ]
    lib.hn_plan_virtual_context.restype = ctypes.c_int32
    lib.hn_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.POINTER(_HnGenParams),
        _TOKEN_CB,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(_HnTelemetry),
    ]
    lib.hn_generate.restype = ctypes.c_int32
    lib.hn_prefill_only.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.hn_prefill_only.restype = ctypes.c_int32
    lib.hn_step_token_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.hn_step_token_raw.restype = ctypes.c_int32
    lib.hn_get_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(_HnTelemetry)]
    lib.hn_get_telemetry.restype = None
    lib.hn_last_error.argtypes = [ctypes.c_void_p]
    lib.hn_last_error.restype = ctypes.c_char_p
    lib.hn_hardware_probe.argtypes = [ctypes.POINTER(_HnHwProbe)]
    lib.hn_hardware_probe.restype = ctypes.c_int32
    return lib


class NeutrinoChatTokenizer:
    """Exact Neutrino-2 chat template (with OpenAI tool calling & static-prefix detection) & streaming decoder."""

    DEFAULT_IDENTITY_LINE = "You are Neutrino-2, a model by Fermion Research."

    def __init__(self, tok_dir: Path):
        self.tok_dir = tok_dir
        self.tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False)
        env.globals["raise_exception"] = self._raise_exc
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **kw)
        raw_tmpl = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        clean_tmpl = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", raw_tmpl)
        self.tmpl = env.from_string(clean_tmpl)
        self._tool_tmpl = env.from_string(
            '{%- if tools -%}'
            '{%- set tool_state = namespace(specs=[]) -%}'
            '{%- for tool in tools -%}'
            '{%- set fn = tool.function if tool.function is defined else tool -%}'
            '{%- set spec = {"description": (fn.description if fn.description is defined and fn.description else ""), '
            '"name": fn.name, "parameters": (fn.parameters if fn.parameters is defined and fn.parameters else {}), '
            '"type": (tool.type if tool.type is defined and tool.type else "function")} -%}'
            '{%- set tool_state.specs = tool_state.specs + [spec] -%}'
            '{%- endfor -%}'
            '{{- "<|message_system|>tool_declare<|content_xml|>" -}}'
            '{{- tool_state.specs | tojson(sort_keys=true, separators=(",", ":")) -}}'
            '{{- "<|end_message|>" -}}'
            '{%- endif -%}'
        )
        self._seen_sys_prefixes: Dict[bytes, bool] = {}
        self._sys_prefix_cache: Dict[bytes, Tuple[List[int], int]] = {}

    @staticmethod
    def _raise_exc(msg: str):
        raise ValueError(msg)

    @classmethod
    def _normalize_messages(cls, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Normalize OpenAI/OpenCode messages (developer role, multipart text arrays, stringified tool args)."""
        norm: List[Dict[str, Any]] = []
        for m in messages:
            d = dict(m)
            if d.get("role") == "developer":
                d["role"] = "system"
            c = d.get("content")
            if isinstance(c, list):
                # Collapse pure-text multipart arrays into a single string for cleaner BPE & prefix caching
                if all(isinstance(p, str) or (isinstance(p, dict) and p.get("type", "text") in ("text", "input_text")) for p in c):
                    parts = [p if isinstance(p, str) else str(p.get("text") or "") for p in c]
                    d["content"] = "\n".join(p for p in parts if p)
            if d.get("role") == "assistant" and d.get("tool_calls"):
                new_tcs = []
                for tc in d["tool_calls"]:
                    tcd = dict(tc)
                    fn = dict(tcd.get("function") or {})
                    a = fn.get("arguments", {})
                    if isinstance(a, str):
                        try:
                            a = json.loads(a) if a.strip() else {}
                        except Exception:
                            a = {"raw": a}
                    if not isinstance(a, dict):
                        a = {"value": a}
                    fn["arguments"] = a
                    tcd["function"] = fn
                    new_tcs.append(tcd)
                d["tool_calls"] = new_tcs
            if d.get("content") is None:
                d["content"] = ""
            norm.append(d)
        return norm

    def _encode_safe(self, text: str) -> List[int]:
        """Encode text without Rust tokenizers' O(N) giant-arena RAM spike (saves ~450 MB on 1M-token prompts!)."""
        n = len(text)
        if n <= 65536:
            return list(self.tok.encode(text, add_special_tokens=False).ids)
        out: List[int] = []
        pos = 0
        chunk = 49152
        while pos < n:
            end = min(n, pos + chunk)
            if end < n:
                # Prefer paragraph boundary (\n\n), then newline (\n), then space, never inside <|...|> special token
                cut = text.rfind("\n\n", pos + 8192, end)
                if cut != -1:
                    cut += 2
                else:
                    cut = text.rfind("\n", pos + 8192, end)
                    if cut != -1:
                        cut += 1
                    else:
                        cut = text.rfind(" ", pos + 8192, end)
                        if cut == -1:
                            cut = end
                # Guard against splitting inside a special token marker "<|...|>"
                sp_open = text.rfind("<|", max(pos, cut - 64), cut)
                if sp_open != -1 and text.find("|>", sp_open, cut) == -1:
                    cut = sp_open if sp_open > pos else end
                end = cut
            out.extend(self.tok.encode(text[pos:end], add_special_tokens=False).ids)
            pos = end
        return out

    def encode_text(self, text: str) -> List[int]:
        return self._encode_safe(text)

    def encode_messages(
        self,
        messages: List[Dict[str, Any]],
        reasoning_effort: str = "low",
        enable_thinking: Optional[bool] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[List[int], int]:
        eff = "none" if enable_thinking is False else reasoning_effort
        if isinstance(eff, str) and eff not in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
            eff = "low"
        norm_msgs = self._normalize_messages(messages)
        rendered = self.tmpl.render(
            messages=norm_msgs,
            add_generation_prompt=True,
            reasoning_effort=eff,
            enable_thinking=False if eff == "none" else True,
            tools=tools or None,
        )
        ids = self._encode_safe(rendered)
        if tools and len(ids) >= 2 and ids[-1] == TOK_TEXT_OPEN and ids[-2] == TOK_MSG_MODEL:
            # Thinking off + tools: stop at <|message_model|> so the model can still invoke a tool!
            ids = ids[:-1]

        # Compute exact reusable static prefix (tool_declare + invariant system prompt up to dynamic env markers)
        # so OpenCode's ~8.4K-token tools + system instructions hit Slot 0 / NVMe KV cache in < 1 ms!
        # Memoized by (tools, static_sys, effort) to avoid re-rendering/re-tokenizing ~15K static tokens every turn.
        sys_prefix_len = 0
        has_sys = bool(norm_msgs and norm_msgs[0].get("role") == "system")
        static_sys = ""
        cut_pos = 0
        sys_full_len = 0
        if has_sys and len(norm_msgs) >= 2:
            sc = norm_msgs[0].get("content")
            if isinstance(sc, str) and len(sc) >= 32:
                sys_full_len = len(sc)
                dyn_markers = (
                    "\nHost:",
                    "\nCurrent working directory:",
                    "\nWorking directory:",
                    "\nConversation started:",
                    "\nSession ID:",
                    "\nToday's date:",
                    "\nHere is some useful information about the environment",
                    "\n<env>",
                    "\n# Memory",
                )
                cut_pos = len(sc)
                for mk in dyn_markers:
                    idx = sc.find(mk)
                    if idx != -1 and idx < cut_pos:
                        cut_pos = idx
                static_sys = sc[:cut_pos]

        if tools or static_sys:
            h_sig = hashlib.sha256()
            h_sig.update(str(eff).encode("utf-8"))
            h_sig.update(b"\x00")
            if tools:
                h_sig.update(json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
            h_sig.update(b"\x00")
            if static_sys:
                h_sig.update(static_sys.encode("utf-8"))
            sig_key = h_sig.digest()[:16]

            cached_pref = self._sys_prefix_cache.get(sig_key)
            if cached_pref is not None:
                pref_ids, pref_len = cached_pref
                if 0 < pref_len < len(ids) and ids[:pref_len] == pref_ids:
                    sys_prefix_len = pref_len
            else:
                cand_prefix_ids: List[int] = []
                if tools:
                    tool_rendered = self._tool_tmpl.render(tools=tools)
                    if tool_rendered:
                        t_ids = list(self.tok.encode(tool_rendered, add_special_tokens=False).ids)
                        if 0 < len(t_ids) < len(ids) and ids[: len(t_ids)] == t_ids:
                            sys_prefix_len = len(t_ids)
                            cand_prefix_ids = t_ids

                if static_sys:
                    cand_msgs = [{"role": "system", "content": static_sys}, {"role": "user", "content": "\x00"}]
                    cand_rendered = self.tmpl.render(
                        messages=cand_msgs,
                        add_generation_prompt=False,
                        reasoning_effort=eff,
                        enable_thinking=False if eff == "none" else True,
                        tools=tools or None,
                    )
                    cand_ids = list(self.tok.encode(cand_rendered, add_special_tokens=False).ids)
                    lim = min(len(cand_ids), len(ids) - 1)
                    lcp = 0
                    while lcp < lim and ids[lcp] == cand_ids[lcp]:
                        lcp += 1
                    if lcp > sys_prefix_len:
                        if tools or cut_pos == sys_full_len:
                            sys_prefix_len = lcp
                            cand_prefix_ids = ids[:lcp]
                        else:
                            key = hashlib.sha256(array.array("I", ids[:lcp]).tobytes()).digest()[:16]
                            if key in self._seen_sys_prefixes:
                                sys_prefix_len = lcp
                                cand_prefix_ids = ids[:lcp]
                            else:
                                self._seen_sys_prefixes[key] = True
                                if len(self._seen_sys_prefixes) > 256:
                                    self._seen_sys_prefixes.pop(next(iter(self._seen_sys_prefixes)))
                if sys_prefix_len > 0 and cand_prefix_ids:
                    self._sys_prefix_cache[sig_key] = (cand_prefix_ids, sys_prefix_len)
                    if len(self._sys_prefix_cache) > 64:
                        self._sys_prefix_cache.pop(next(iter(self._sys_prefix_cache)))
        return ids, sys_prefix_len

    def decode(self, ids: List[int]) -> str:
        clean = [t for t in ids if t < 200000]
        return self.tok.decode(clean, skip_special_tokens=False) if clean else ""


class HyperNeutrinoM1:
    """High-speed Apple M1-engineered inference engine with HyperContext-M1 (200K-1M+ Virtual Context)."""

    def __init__(
        self,
        max_seq: Union[int, str] = 262144,
        kv_mode: str = "k3v2",
        prefill_chunk: int = 256,
        gpu_mem_frac: float = 1.0,
        enable_eagle3: Optional[bool] = None,
        warm_psos: bool = True,
        surgical_madvise: bool = True,
        quiet: bool = False,
        # HyperContext-M1 ultra-long-context options
        phys_max_seq: int = 0,
        active_ctx_budget: int = 0,
        page_size: int = 256,
        kv_blk_skip: int = -1,
        enable_virtual_ctx: bool = True,
        enable_semantic_ctx: bool = True,
        enable_multihop_ctx: bool = True,
        # Super Engine v2 ("ultra" default | "balanced" | "lossless")
        speed_mode: Union[str, int] = "ultra",
        bridge_path: Optional[str] = None,
    ):
        self.paths = _discover_paths()
        self._lib = _load_hyper_lib(self.paths["hyper_dylib"])
        self.tokenizer = NeutrinoChatTokenizer(self.paths["tokenizer_dir"])
        self._lock = threading.Lock()
        self._handle: Optional[int] = None

        max_seq_int = parse_ctx_spec(max_seq, default=262144)
        speed_mode_int = parse_speed_mode(speed_mode, default=2)

        # Super Engine v2 enables EAGLE-3 v4 safely on 8 GB Apple M1 via PREFILL_CHUNK=64!
        if enable_eagle3 is None:
            enable_eagle3 = bool(str(self.paths["draft"]))

        kv_dir = self.paths["kv_cache_dir"]
        kv_dir.mkdir(parents=True, exist_ok=True)
        draft_bytes = str(self.paths["draft"]).encode("utf-8") if (enable_eagle3 and str(self.paths["draft"])) else None
        bpath_str = bridge_path if bridge_path else (str(self.paths["bridge"]) if str(self.paths["bridge"]) else "")
        bridge_bytes = bpath_str.encode("utf-8") if bpath_str else None

        cfg = _HnConfig(
            dylib_path=str(self.paths["fv51_dylib"]).encode("utf-8"),
            model_path=str(self.paths["weights"]).encode("utf-8"),
            metallib_path=str(self.paths["metallib"]).encode("utf-8"),
            draft_path=draft_bytes,
            kv_cache_dir=str(kv_dir).encode("utf-8"),
            kv_mode=kv_mode.encode("utf-8"),
            max_seq=int(max_seq_int),
            prefill_chunk=int(prefill_chunk),
            gpu_mem_frac=float(gpu_mem_frac),
            enable_eagle3=1 if enable_eagle3 else 0,
            warm_psos=1 if warm_psos else 0,
            surgical_madvise=1 if surgical_madvise else 0,
            quiet=1 if quiet else 0,
            phys_max_seq=int(phys_max_seq),
            active_ctx_budget=int(active_ctx_budget),
            page_size=int(page_size),
            kv_blk_skip=int(kv_blk_skip),
            enable_virtual_ctx=1 if enable_virtual_ctx else 0,
            enable_semantic_ctx=1 if enable_semantic_ctx else 0,
            enable_multihop_ctx=1 if enable_multihop_ctx else 0,
            speed_mode=int(speed_mode_int),
            bridge_path=bridge_bytes,
        )
        handle = self._lib.hn_create(ctypes.byref(cfg))
        if not handle:
            raise RuntimeError("Failed to initialize HyperNeutrino-M1 native engine")
        self._handle = int(handle)
        self._last_telemetry: Optional[Telemetry] = None

        # Load compact normalized vocabulary metadata (~2 MB, < 3 ms cached) + markers into C++17 HyperContext-M1
        if enable_virtual_ctx:
            try:
                flags, stem_off, stem_hashes = _build_or_load_vocab_meta(
                    self.paths["tokenizer_dir"], self.paths["meta_cache_dir"]
                )
                self._lib.hn_set_vocab_meta(
                    self._handle,
                    flags.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    len(flags),
                    stem_off.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    stem_hashes.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    len(stem_hashes),
                )
                gap_ids = self.tokenizer.encode_text("\n[... trecho omitido do contexto ...]\n")
                mh_ids = self.tokenizer.encode_text("\n[Mapa do contexto completo: ")
                me_ids = self.tokenizer.encode_text("]\n")
                g_arr = (ctypes.c_uint32 * len(gap_ids))(*gap_ids)
                mh_arr = (ctypes.c_uint32 * len(mh_ids))(*mh_ids)
                me_arr = (ctypes.c_uint32 * len(me_ids))(*me_ids)
                self._lib.hn_set_ctx_markers(
                    self._handle, g_arr, len(gap_ids), mh_arr, len(mh_ids), me_arr, len(me_ids)
                )
                if hasattr(self._lib, "hn_set_agent_notice"):
                    notice_ids = self.tokenizer.encode_text(
                        "[Earlier conversation turns omitted to stay within fast GPU KV window. "
                        "Continue directly from the recent turns below without repeating completed actions.]"
                    )
                    n_arr = (ctypes.c_uint32 * len(notice_ids))(*notice_ids)
                    self._lib.hn_set_agent_notice(self._handle, n_arr, len(notice_ids))
            except Exception as exc:
                if not quiet:
                    print(f"[HyperNeutrino-M1] Note: vocab meta init skipped ({exc})", flush=True)
        self._last_telemetry = self.telemetry()

    @classmethod
    def hardware_probe(cls) -> HardwareProbe:
        paths = _discover_paths()
        lib = _load_hyper_lib(paths["hyper_dylib"])
        p = _HnHwProbe()
        rc = lib.hn_hardware_probe(ctypes.byref(p))
        if rc != 0:
            raise RuntimeError(f"Hardware probe failed (rc={rc})")
        return HardwareProbe(
            device_name=p.device_name.decode("utf-8", errors="ignore"),
            gpu_cores=int(p.gpu_cores),
            cpu_p_cores=int(p.cpu_p_cores),
            cpu_e_cores=int(p.cpu_e_cores),
            total_ram_gb=round(p.total_ram_bytes / 1e9, 2),
            recommended_working_set_gb=round(p.recommended_working_set_bytes / 1e9, 3),
            max_buffer_gb=round(p.max_buffer_bytes / 1e9, 3),
            max_threadgroup_kb=round(p.max_threadgroup_mem_bytes / 1024.0, 1),
            measured_mem_bw_gbps=round(p.measured_mem_bw_gbps, 2),
            measured_fp16_tflops=round(p.measured_fp16_tflops, 2),
        )

    def reset_cache(self, clear_snapshots: bool = False) -> None:
        with self._lock:
            if self._handle:
                self._lib.hn_reset_cache(self._handle, 1 if clear_snapshots else 0)

    def telemetry(self) -> Telemetry:
        t = _HnTelemetry()
        with self._lock:
            self._lib.hn_get_telemetry(self._handle, ctypes.byref(t))
        tel = _telem_from_c(t)
        self._last_telemetry = tel
        return tel

    def telemetry_cached(self) -> Telemetry:
        """Non-blocking telemetry snapshot safe to call from /health & /api/status during active GPU generation."""
        if self._lock.acquire(blocking=False):
            try:
                t = _HnTelemetry()
                self._lib.hn_get_telemetry(self._handle, ctypes.byref(t))
                tel = _telem_from_c(t)
                self._last_telemetry = tel
                return tel
            finally:
                self._lock.release()
        return self._last_telemetry if self._last_telemetry is not None else self.telemetry()

    def plan_virtual_context(
        self,
        prompt_ids: List[int],
        sys_prefix_len: int = 0,
        reserve_gen_tokens: int = 1024,
        query_ids: Optional[List[int]] = None,
        active_budget: int = 0,
    ) -> tuple[List[int], List[PageHit], Telemetry]:
        """Dry-run HyperContext-M1 virtual paging without running GPU inference (0.05-0.15s for 200K+ tokens)."""
        p_arr = np.asarray(prompt_ids, dtype=np.uint32)
        q_arr = np.asarray(query_ids, dtype=np.uint32) if query_ids else None
        base_phys = self.telemetry_cached().phys_max_seq
        out_cap = max(2048, base_phys, int(active_budget) + 512)
        out_ids = np.zeros(out_cap, dtype=np.uint32)
        pages_cap = 256
        out_pages = (_HnPageHit * pages_cap)()
        out_npages = ctypes.c_uint32(0)
        telem_c = _HnTelemetry()

        with self._lock:
            n = int(self._lib.hn_plan_virtual_context(
                self._handle,
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(p_arr),
                int(sys_prefix_len),
                int(reserve_gen_tokens),
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if q_arr is not None else None,
                len(q_arr) if q_arr is not None else 0,
                int(active_budget),
                out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_cap,
                out_pages,
                pages_cap,
                ctypes.byref(out_npages),
                ctypes.byref(telem_c),
            ))
            if n > out_cap:
                out_cap = n
                out_ids = np.zeros(out_cap, dtype=np.uint32)
                n = int(self._lib.hn_plan_virtual_context(
                    self._handle,
                    p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    len(p_arr),
                    int(sys_prefix_len),
                    int(reserve_gen_tokens),
                    q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if q_arr is not None else None,
                    len(q_arr) if q_arr is not None else 0,
                    int(active_budget),
                    out_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    out_cap,
                    out_pages,
                    pages_cap,
                    ctypes.byref(out_npages),
                    ctypes.byref(telem_c),
                ))
        if n < 0:
            err = self._lib.hn_last_error(self._handle)
            raise RuntimeError(f"hn_plan_virtual_context failed (rc={n}): {err.decode('utf-8', 'ignore') if err else ''}")
        hits = [
            PageHit(
                page_id=int(out_pages[i].page_id),
                start_tok=int(out_pages[i].start_tok),
                end_tok=int(out_pages[i].end_tok),
                role_tok=int(out_pages[i].role_tok),
                score=round(float(out_pages[i].score), 4),
                is_multihop=bool(out_pages[i].is_multihop),
            )
            for i in range(int(out_npages.value))
        ]
        tel = _telem_from_c(telem_c)
        self._last_telemetry = tel
        return out_ids[:n].tolist(), hits, tel

    def prefill_only(self, token_ids: List[int], mode: int = 0, need_logits: bool = True) -> tuple[int, Optional[np.ndarray], float]:
        arr = np.asarray(token_ids, dtype=np.uint32)
        logits = np.zeros(HN_VOCAB_SIZE, dtype=np.float32) if need_logits else None
        lptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if need_logits else None
        dt = ctypes.c_double(0.0)
        with self._lock:
            tok = int(self._lib.hn_prefill_only(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(arr),
                int(mode),
                1 if need_logits else 0,
                lptr,
                ctypes.byref(dt),
            ))
        return tok, logits, float(dt.value)

    def step_token_raw(self, token_id: int, need_logits: bool = True) -> tuple[int, Optional[np.ndarray]]:
        logits = np.zeros(HN_VOCAB_SIZE, dtype=np.float32) if need_logits else None
        lptr = logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if need_logits else None
        with self._lock:
            tok = int(self._lib.hn_step_token_raw(self._handle, int(token_id), 1 if need_logits else 0, lptr))
        return tok, logits

    def generate_ids(
        self,
        prompt_ids: List[int],
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        rep_penalty: float = 1.0,
        rep_window: int = 256,
        seed: Optional[int] = None,
        allow_eagle3: bool = True,
        allow_suffix: bool = True,
        force_m1_only: bool = False,
        k_max_eagle3: int = 15,
        k_max_suffix: int = 15,
        sys_prefix_len: int = 0,
        thinking_budget: int = -1,
        stop_token_ids: Optional[List[int]] = None,
        on_token: Optional[Callable[[int, int], bool]] = None,
        query_ids: Optional[List[int]] = None,
        active_budget: int = 0,
        tools_present: bool = False,
        speed_mode: Optional[Union[str, int]] = None,
    ) -> tuple[List[int], Telemetry]:
        max_tokens = max(1, int(max_tokens))
        stops = stop_token_ids if stop_token_ids is not None else [TOK_EOS, TOK_EOS_ALT]
        stop_arr = (ctypes.c_uint32 * len(stops))(*stops)
        # Use numpy contiguous uint32 zero-copy buffer instead of Python ctypes tuple unpacking (100x faster on 256K tokens!)
        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.uint32)
        q_arr = np.ascontiguousarray(query_ids, dtype=np.uint32) if query_ids else None
        out_arr = (ctypes.c_uint32 * max_tokens)()
        telem_c = _HnTelemetry()

        def _cb(tok: int, tag: int, _ud) -> int:
            if on_token is not None:
                cont = on_token(int(tok), int(tag))
                return 0 if cont else 1
            return 0

        cb_fn = _TOKEN_CB(_cb) if on_token is not None else _TOKEN_CB(0)
        params = _HnGenParams(
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            rep_penalty=float(rep_penalty),
            rep_window=int(rep_window),
            seed=int(seed) if seed is not None else 0,
            has_seed=1 if seed is not None else 0,
            allow_eagle3=1 if allow_eagle3 else 0,
            allow_suffix=1 if allow_suffix else 0,
            force_m1_only=1 if force_m1_only else 0,
            k_max_eagle3=int(k_max_eagle3),
            k_max_suffix=int(k_max_suffix),
            stop_token_ids=stop_arr,
            num_stop_tokens=len(stops),
            sys_prefix_len=int(sys_prefix_len),
            thinking_budget=int(thinking_budget),
            think_start_tok=TOK_THINK_OPEN,
            think_end_tok=TOK_END_MSG,
            # When tools are present, omit TOK_TEXT_OPEN on thinking-budget wrap so the model can still call a tool!
            text_open_tok=0 if tools_present else TOK_TEXT_OPEN,
            model_open_tok=TOK_MSG_MODEL,
            query_ids=q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if q_arr is not None else None,
            query_len=len(q_arr) if q_arr is not None else 0,
            active_budget_override=int(active_budget),
            speed_mode=parse_speed_mode(speed_mode, default=-1) if speed_mode is not None else -1,
        )

        with self._lock:
            n = int(self._lib.hn_generate(
                self._handle,
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                len(p_arr),
                ctypes.byref(params),
                cb_fn,
                None,
                out_arr,
                ctypes.byref(telem_c),
            ))
        if n < 0:
            err = self._lib.hn_last_error(self._handle)
            raise RuntimeError(f"hn_generate failed (rc={n}): {err.decode('utf-8', 'ignore') if err else ''}")
        tel = _telem_from_c(telem_c)
        self._last_telemetry = tel
        return [int(out_arr[i]) for i in range(n)], tel

    def _run_deep_map_reduce(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        rep_penalty: float,
        reasoning_effort: str,
        seed: Optional[int],
        allow_eagle3: bool,
        allow_suffix: bool,
        force_m1_only: bool,
        cancel_event: Optional[threading.Event],
        active_budget: int,
        map_chunk_tokens: int = 3072,
        max_map_windows: int = 16,
        speed_mode: Optional[Union[str, int]] = None,
        stops: Optional[List[str]] = None,
    ) -> Generator[GenerationChunk, None, None]:
        """Hierarchical Map-Reduce Deep Scan across 200K+ tokens with flat < 0.6 GB RAM!
        Extracts dense evidence from macro-windows resetting GPU KV between passes, then synthesizes final answer.
        """
        # Separate long corpus content from final user instruction
        user_query = ""
        full_corpus_parts: List[str] = []
        for idx, m in enumerate(messages):
            role = m.get("role", "user")
            content = str(m.get("content") or "")
            if idx == len(messages) - 1 and role == "user":
                if len(content) > 2000:
                    # Huge one-shot message: last paragraph is usually the query, rest is corpus
                    parts = content.rsplit("\n\n", 1)
                    if len(parts) == 2 and len(parts[1]) <= 1200:
                        full_corpus_parts.append(parts[0])
                        user_query = parts[1].strip()
                    else:
                        full_corpus_parts.append(content)
                        user_query = content[:600].strip() + "\n...\n" + content[-600:].strip()
                else:
                    user_query = content.strip()
            elif role != "system":
                full_corpus_parts.append(f"[{role}]\n{content}")

        corpus_text = "\n\n".join(full_corpus_parts)
        corpus_ids = self.tokenizer.encode_text(corpus_text)
        total_toks = len(corpus_ids)

        # Build evenly-covering macro-windows bounded by max_map_windows
        stride = max(map_chunk_tokens, (total_toks + max_map_windows - 1) // max_map_windows)
        windows: List[tuple[int, int]] = []
        pos = 0
        while pos < total_toks and len(windows) < max_map_windows:
            end = min(total_toks, pos + map_chunk_tokens)
            windows.append((pos, end))
            pos += stride

        notes: List[str] = []
        for wi, (ws, we) in enumerate(windows):
            if cancel_event is not None and cancel_event.is_set():
                return
            snippet = self.tokenizer.decode(corpus_ids[ws:we])
            map_msgs = [
                {
                    "role": "system",
                    "content": (
                        "Você é um extrator de evidências exatas. Dado um segmento de um documento longo e uma pergunta, "
                        "extraia APENAS fatos, códigos, nomes, números, trechos e pontos relevantes à pergunta em tópicos curtos. "
                        "Se o segmento não tiver nada relevante, responda exatamente: NADA_RELEVANTE."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Segmento {wi + 1}/{len(windows)} (tokens {ws:,}-{we:,} de {total_toks:,}):\n"
                        f"{snippet}\n\n"
                        f"Pergunta / Objetivo:\n{user_query}"
                    ),
                },
            ]
            m_ids, m_sys = self.tokenizer.encode_messages(map_msgs, reasoning_effort="none")
            self.reset_cache(clear_snapshots=False)
            gen_ids, _ = self.generate_ids(
                prompt_ids=m_ids,
                max_tokens=160,
                temperature=0.0,
                top_p=1.0,
                rep_penalty=1.0,
                allow_eagle3=allow_eagle3,
                allow_suffix=allow_suffix,
                force_m1_only=force_m1_only,
                sys_prefix_len=m_sys,
                thinking_budget=0,
                speed_mode=speed_mode,
            )
            note_txt = self.tokenizer.decode(gen_ids).strip()
            if note_txt and "NADA_RELEVANTE" not in note_txt.upper():
                notes.append(f"[Trecho {wi + 1}/{len(windows)} | tok {ws:,}-{we:,}]\n{note_txt}")

        # Final Reduce synthesis pass (combining all macro-window findings!)
        self.reset_cache(clear_snapshots=False)
        reduce_msgs: List[Dict[str, Any]] = []
        if messages and messages[0].get("role") == "system":
            reduce_msgs.append(messages[0])
        joined_notes = "\n\n".join(notes) if notes else "(Nenhuma evidência direta encontrada nos segmentos.)"
        reduce_msgs.append({
            "role": "user",
            "content": (
                f"Abaixo estão as evidências extraídas por varredura completa (Deep Map-Reduce) de um contexto de {total_toks:,} tokens "
                f"({len(windows)} macro-segmentos):\n\n{joined_notes}\n\n"
                f"Com base em todas as evidências acima, responda de forma completa e precisa à solicitação:\n{user_query}"
            ),
        })
        yield from self.stream_chat(
            messages=reduce_msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            rep_penalty=rep_penalty,
            reasoning_effort=reasoning_effort,
            seed=seed,
            allow_eagle3=allow_eagle3,
            allow_suffix=allow_suffix,
            force_m1_only=force_m1_only,
            cancel_event=cancel_event,
            context_mode="paged",
            active_budget=active_budget,
            stops=stops,
            speed_mode=speed_mode,
        )

    def stream_chat(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        rep_penalty: float = 1.05,
        reasoning_effort: str = "low",
        seed: Optional[int] = None,
        allow_eagle3: bool = True,
        allow_suffix: bool = True,
        force_m1_only: bool = False,
        cancel_event: Optional[threading.Event] = None,
        context_mode: str = "paged",  # "paged" (HyperContext-M1 native C++17) | "deep" (Map-Reduce sweep)
        active_budget: int = 0,
        query_hint: Optional[str] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        stops: Optional[List[str]] = None,
        append_prompt_text: Optional[str] = None,
        seed_parser_text: Optional[str] = None,
        speed_mode: Optional[Union[str, int]] = None,
        emit_tool_deltas: bool = False,
    ) -> Generator[GenerationChunk, None, None]:
        prompt_ids, sys_prefix_len = self.tokenizer.encode_messages(
            messages, reasoning_effort=reasoning_effort, tools=tools
        )
        if append_prompt_text:
            extra_ids = self.tokenizer.encode_text(append_prompt_text)
            # Guard against duplicate <|message_model|> opener if caller already prefixed it
            if extra_ids and prompt_ids and extra_ids[0] == TOK_MSG_MODEL and prompt_ids[-1] == TOK_MSG_MODEL:
                extra_ids = extra_ids[1:]
            prompt_ids = prompt_ids + extra_ids

        telem_cur = self.telemetry_cached()
        # Clamp max_tokens safely within physical GPU window
        max_tokens = max(1, min(int(max_tokens), max(512, telem_cur.phys_max_seq - 512)))

        # Route to Deep Map-Reduce Sweep if explicitly requested and prompt exceeds physical GPU KV window!
        if context_mode == "deep" and not tools and len(prompt_ids) > max(2048, telem_cur.phys_max_seq - max_tokens - 64):
            yield from self._run_deep_map_reduce(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                rep_penalty=rep_penalty,
                reasoning_effort=reasoning_effort,
                seed=seed,
                allow_eagle3=allow_eagle3,
                allow_suffix=allow_suffix,
                force_m1_only=force_m1_only,
                cancel_event=cancel_event,
                active_budget=active_budget,
                speed_mode=speed_mode,
                stops=stops,
            )
            return

        query_ids = self.tokenizer.encode_text(query_hint) if query_hint else None

        think_budget = EFFORT_THINK_BUDGET.get(reasoning_effort, 2048)
        if reasoning_effort == "none":
            think_budget = 0
        elif think_budget > 0 and max_tokens > 0:
            safe_cap = max(128, max_tokens - max(256, int(max_tokens * 0.22)))
            think_budget = min(think_budget, safe_cap)

        q: queue.Queue = queue.Queue()
        src_map = {0: "m1", 1: "eagle3", 2: "suffix", 3: "bonus", 4: "control"}

        # Determine initial NeutrinoStreamParser state based on prompt ending (supports text/JSON prefill!)
        last_special = next((tid for tid in reversed(prompt_ids) if tid >= 200000), -1)
        if prompt_ids and prompt_ids[-1] == TOK_TEXT_OPEN:
            init_mode = "text"
        elif prompt_ids and prompt_ids[-1] == TOK_MSG_MODEL:
            init_mode = "header"
        elif append_prompt_text and last_special == TOK_TEXT_OPEN:
            init_mode = "text"
        else:
            init_mode = "init"

        parser = NeutrinoStreamParser(stops=stops, initial_mode=init_mode, emit_tool_deltas=emit_tool_deltas)
        if seed_parser_text:
            for ev_kind, ev_val in parser.feed(seed_parser_text):
                if ev_kind == "content":
                    q.put(GenerationChunk(0, ev_val, "", "control"))
                elif ev_kind == "reasoning_content":
                    q.put(GenerationChunk(0, "", ev_val, "control"))
                elif ev_kind == "tool_call":
                    q.put(GenerationChunk(0, "", "", "control", tool_call=ev_val))
                elif ev_kind == "tool_delta":
                    q.put(GenerationChunk(0, "", "", "control", tool_delta=ev_val))

        seg_ids: List[int] = []
        seg_emitted_len = 0

        def _emit_events(events: List[Tuple[str, Any]], tok: int, src: str) -> None:
            for ev_kind, ev_val in events:
                if ev_kind == "content":
                    q.put(GenerationChunk(tok, ev_val, "", src))
                elif ev_kind == "reasoning_content":
                    q.put(GenerationChunk(tok, "", ev_val, src))
                elif ev_kind == "tool_call":
                    q.put(GenerationChunk(tok, "", "", src, tool_call=ev_val))
                elif ev_kind == "tool_delta":
                    q.put(GenerationChunk(tok, "", "", src, tool_delta=ev_val))

        def _flush_seg(tok: int, src: str) -> None:
            nonlocal seg_ids, seg_emitted_len
            if seg_ids:
                full = self.tokenizer.tok.decode(seg_ids, skip_special_tokens=False)
                rem = full[seg_emitted_len:]
                if rem:
                    _emit_events(parser.feed(rem), tok, src)
                seg_ids = []
                seg_emitted_len = 0

        local_cancel = threading.Event()

        def _on_tok(tok: int, tag: int) -> bool:
            nonlocal seg_ids, seg_emitted_len
            if local_cancel.is_set() or (cancel_event is not None and cancel_event.is_set()):
                return False
            src = src_map.get(tag, "m1")
            if tok in (TOK_EOS, TOK_EOS_ALT):
                _flush_seg(tok, src)
                return False
            if tok >= 200000:
                _flush_seg(tok, src)
                marker = _SPECIAL_TOK_MARKERS.get(tok)
                if marker:
                    _emit_events(parser.feed(marker), tok, src)
                return not parser.stopped

            seg_ids.append(tok)
            full = self.tokenizer.tok.decode(seg_ids, skip_special_tokens=False)
            # Hold back trailing replacement char (\ufffd) from split multi-byte UTF-8 sequences
            safe_end = len(full)
            while safe_end > seg_emitted_len and full[safe_end - 1] == "\ufffd":
                safe_end -= 1
            if safe_end > seg_emitted_len:
                delta = full[seg_emitted_len:safe_end]
                seg_emitted_len = safe_end
                _emit_events(parser.feed(delta), tok, src)
                if parser.stopped:
                    return False
                # O(1) amortized incremental window compaction (prevents O(N^2) decode on long outputs!)
                if safe_end == len(full) and len(seg_ids) >= 64:
                    tail = seg_ids[-8:]
                    tail_txt = self.tokenizer.tok.decode(tail, skip_special_tokens=False)
                    if tail_txt and full.endswith(tail_txt):
                        seg_ids = tail
                        seg_emitted_len = len(tail_txt)
            return True

        err_box: List[Exception] = []
        telem_box: List[Telemetry] = []

        def _worker():
            try:
                _, telem = self.generate_ids(
                    prompt_ids=prompt_ids,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    rep_penalty=rep_penalty,
                    seed=seed,
                    allow_eagle3=allow_eagle3,
                    allow_suffix=allow_suffix,
                    force_m1_only=force_m1_only,
                    sys_prefix_len=sys_prefix_len,
                    thinking_budget=think_budget,
                    on_token=_on_tok,
                    query_ids=query_ids,
                    active_budget=active_budget,
                    tools_present=bool(tools),
                    speed_mode=speed_mode,
                )
                _flush_seg(TOK_EOS, "control")
                _emit_events(parser.finish(), TOK_EOS, "control")
                telem_box.append(telem)
            except Exception as exc:
                err_box.append(exc)
            finally:
                q.put(None)

        th = threading.Thread(target=_worker, daemon=True)
        th.start()

        aborted = False
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                yield item
        except BaseException:
            aborted = True
            local_cancel.set()
            if cancel_event is not None:
                cancel_event.set()
            raise
        finally:
            if not aborted:
                local_cancel.set()
            th.join()

        if err_box:
            raise err_box[0]
        yield GenerationChunk(
            token_id=TOK_EOS,
            text_delta="",
            thinking_delta="",
            source="control",
            done=True,
            telemetry=telem_box[0] if telem_box else self.telemetry(),
            stopped_by_stop_str=parser.stopped,
        )

    def close(self) -> None:
        with self._lock:
            if self._handle:
                self._lib.hn_destroy(self._handle)
                self._handle = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
