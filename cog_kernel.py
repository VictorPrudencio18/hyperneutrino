"""HyperCog-M1: Persistent Model-Native Cognitive Coprocessor for HyperNeutrino Super Engine v2.

Designed specifically for Neutrino-2 26.4B's cognition (CodeAct / Tool-Integrated Reasoning):
- Single ultra-compact tool (`kernel`) -> minimal schema tax (~120 tok), 0 tool-selection confusion.
- Persistent warm Python worker (~0.5-4 ms execution latency; pre-loaded NumPy/SymPy/SciPy/mpmath).
- Stateful REPL namespace + verified lemma blackboard (`memo`/`recall`) across reasoning steps.
- Built-in symbolic/numeric/falsification/code-test/1M-document primitives with zero boilerplate.
- Hard import/builtin sandbox + per-call SIGALRM + parent watchdog timeout + auto-respawn.
- Ultra-dense machine-readable output compactor -> preserves Metal KV cache & maximizes 99% live KV hits.
"""
from __future__ import annotations

import json
import os
import select
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

# =============================================================================
# 1. MODEL-NATIVE TOOL SCHEMA & ULTRA-COMPACT PROTOCOL (~260 tokens total!)
# =============================================================================

COG_TOOL_SPEC: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "kernel",
            "description": (
                "Warm Python+Web+Science REPL (state persists). Preloaded: "
                "WEB: web_research(q,n=3,lang='pt',deep=True), web_search(q,n=5,lang='pt'), web_read(url,query=None), "
                "wiki(topic,lang='pt',query=None), news_search(q,n=5,lang='pt'), arxiv_search(q,n=4,recent=False), "
                "pubmed_search(q,n=4), openalex_search(q,n=4,from_year=None), tech_search(q,n=4). "
                "LOCAL: now(), unit_conv(v,u1,u2), const(name), chem_mass(formula), stats_check(data,test='summary',data2=None), "
                "finance(op,...), verify_logic(e1,e2=None), fast_search(txt,q), book_search(q,top_k=4), book_topics(). "
                "MATH/DOC: np, sp, la, opt, integrate, stats, mp, syms, grad, hess, lap, taylor, min_ex, max_ex, "
                "prove_eq, check_ineq, falsify, diff_geom, solve_ex, diff_ex, int_ex, lim_ex, ser_ex, verify_code, "
                "doc_info, doc_grep, doc_slice, memo, recall. Use explicit '*' (x*y). Last expr auto-returned."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Compact Python code for the cognitive/web kernel.",
                    },
                    "reset": {
                        "type": "boolean",
                        "description": "Optional: clear variables (default false).",
                    },
                },
                "required": ["code"],
            },
        },
    }
]

COG_SYSTEM_PROMPT = (
    "[HYPERCOG-M1 · LOCAL APPLE SILICON ENGINE]\n"
    "You are Neutrino-2 running 100% locally on the user's Apple Silicon Mac via HyperNeutrino-M1, with tool `kernel(code)`.\n"
    "Rules:\n"
    "1. For simple chat/greetings, reply directly WITHOUT calling `kernel`.\n"
    "2. Never guess live events, dates, URLs, algebra, stats, chemistry, finance, or code: batch checks in 1 `kernel` call (do NOT re-import np/sp; match query language to `lang`; use explicit `*`).\n"
    "3. Examples: `web_research('tema 2026', n=3, lang='pt')` | `t=syms('t',real=True); min_ex(t**4+t+1, t)`.\n"
    "4. Cite real source titles/URLs returned by `kernel`. After 1-3 calls, stop calling `kernel` and write the final answer."
)


# =============================================================================
# 2. ISOLATED PERSISTENT WORKER SCRIPT (RUNS IN DEDICATED WARM SUBPROCESS)
# =============================================================================

_WORKER_SCRIPT = r'''
import ast
import bisect
import builtins
import cmath
import collections
import concurrent.futures as _cf
import copy
import datetime as _dt
import decimal
import enum
import fractions
import functools
import gzip as _gzip
import heapq
import html as _html
import html.parser as _html_parser
import io
import ipaddress as _ipaddress
import itertools
import json
import math
import numbers
import operator
import os as _os
import random
import re
import signal
import socket as _socket
import statistics
import string
import sys
import time
import traceback
import typing
import unicodedata as _udata
import urllib.parse as _uparse
import urllib.request as _ureq
import xml.etree.ElementTree as _ET
import zlib as _zlib

# Protect IPC pipe from any stray C/OpenBLAS stdout writes by duplicating fd 1 before imports
_IPC_FD = _os.dup(1)
_DEVNULL_FD = _os.open(_os.devnull, _os.O_WRONLY)
_os.dup2(_DEVNULL_FD, 1)
_os.close(_DEVNULL_FD)
_REAL_STDOUT = _os.fdopen(_IPC_FD, "w", encoding="utf-8", buffering=1)
_REAL_STDIN = sys.stdin

class _LazyMod:
    """Zero-RAM on-demand scientific module proxy (~35ms worker boot, saves ~280 MB RAM on 8 GB Macs!)."""
    def __init__(self, mod_name):
        object.__setattr__(self, "_mod_name", mod_name)
        object.__setattr__(self, "_mod", None)
    def _load(self):
        m = object.__getattribute__(self, "_mod")
        if m is None:
            import importlib
            m = importlib.import_module(object.__getattribute__(self, "_mod_name"))
            object.__setattr__(self, "_mod", m)
        return m
    def __getattr__(self, item):
        return getattr(self._load(), item)
    def __dir__(self):
        return dir(self._load())
    def __repr__(self):
        return f"<lazy module {object.__getattribute__(self, '_mod_name')!r}>"


np = _LazyMod("numpy")
sp = _LazyMod("sympy")
mp = _LazyMod("mpmath")
scipy = _LazyMod("scipy")
la = _LazyMod("scipy.linalg")
opt = _LazyMod("scipy.optimize")
integrate = _LazyMod("scipy.integrate")
sp_stats = _LazyMod("scipy.stats")

_OPEN_RO = builtins.open
_BOOK_JSON_PATH = _os.environ.get("HYPER_BOOK_JSON", "")
_BOOK_CACHE = {"mtime": -1.0, "data": None}


def _book_load():
    if not _BOOK_JSON_PATH or not _os.path.exists(_BOOK_JSON_PATH):
        return None
    try:
        mt = _os.path.getmtime(_BOOK_JSON_PATH)
        if _BOOK_CACHE["data"] is not None and _BOOK_CACHE["mtime"] == mt:
            return _BOOK_CACHE["data"]
        with _OPEN_RO(_BOOK_JSON_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        _BOOK_CACHE["mtime"] = mt
        _BOOK_CACHE["data"] = data
        return data
    except Exception:
        return None


def _book_fold(s):
    return "".join(ch for ch in _udata.normalize("NFKD", str(s or "")) if not _udata.combining(ch)).lower()


def _book_terms(s):
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(s or ""))
    return [t for t in re.findall(r"[a-z0-9]{2,}", _book_fold(spaced)) if len(t) >= 2]


def _book_search(query, top_k=4, topic=None):
    """Search verified facts in the persistent Knowledge Book (<1 ms, auto-reloads on disk updates)."""
    data = _book_load()
    if not data:
        return {"found": 0, "facts": [], "note": "Knowledge Book ainda vazio"}
    facts = data.get("facts") or []
    if topic:
        tf_fold = _book_fold(topic)
        facts = [f for f in facts if _book_fold(f.get("topic", "")) == tf_fold]
    if not facts:
        return {"found": 0, "facts": []}
    q_terms = set(_book_terms(query))
    if not q_terms:
        chosen = facts[-max(1, int(top_k)):]
    else:
        docs = [_book_terms(f"{f.get('topic','')} {f.get('title','')} {f.get('claim','')} {f.get('explanation','')} {' '.join(f.get('tags') or [])}") for f in facts]
        n_d = len(docs)
        df = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        avg_dl = sum(len(d) for d in docs) / max(1, n_d)
        idf_floor = 0.85 if n_d <= 12 else 0.45
        scored = []
        for f, d in zip(facts, docs):
            tf = collections.Counter(d)
            dl = len(d)
            sc = 0.0
            matched = 0
            for qt in q_terms:
                freq = tf.get(qt, 0)
                if freq > 0:
                    matched += 1
                    idf = max(math.log((n_d - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0), idf_floor)
                    sc += idf * (((freq * 2.5) / (freq + 1.5 * (0.25 + 0.75 * dl / max(1.0, avg_dl)))) + 0.25)
            if matched > 0:
                scored.append((sc * (0.65 + 0.70 * (matched / len(q_terms))), f))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [f for _, f in scored[: max(1, int(top_k))]]
    out = []
    for f in chosen:
        out.append({
            "id": f.get("id", ""),
            "topic": f.get("topic", ""),
            "pillar": f.get("pillar", ""),
            "title": str(f.get("title", ""))[:100],
            "operational_rule": str(f.get("operational_rule", ""))[:260],
            "claim": str(f.get("claim", ""))[:240],
            "triggers": list(f.get("triggers") or [])[:6],
            "conf": f.get("confidence", 0.85),
            "exp_result": str(f.get("experiment_result", ""))[:140],
            "sources": [{"title": str(s.get("title", ""))[:60], "url": str(s.get("url", ""))[:110]} for s in (f.get("sources") or [])[:2]],
        })
    return {"found": len(out), "facts": out}


def _book_topics():
    data = _book_load()
    if not data:
        return {}
    out = {}
    for f in (data.get("facts") or []):
        t = f.get("topic", "geral")
        out[t] = out.get(t, 0) + 1
    return out


def _book_stats():
    data = _book_load()
    if not data:
        return {"facts": 0, "refuted": 0, "open_questions": 0, "cycles": 0}
    m = data.get("meta") or {}
    return {
        "facts": len(data.get("facts") or []),
        "refuted": len(data.get("refuted") or []),
        "open_questions": sum(1 for q in (data.get("open_questions") or []) if q.get("status") == "open"),
        "cycles": m.get("total_study_cycles", 0),
        "experiments": m.get("total_experiments", 0),
    }

_ALLOWED_MODULES = {
    "math", "cmath", "fractions", "decimal", "itertools", "functools", "collections",
    "re", "json", "statistics", "heapq", "bisect", "random", "string", "typing",
    "dataclasses", "enum", "operator", "copy", "time", "array", "numbers", "ast",
    "numpy", "sympy", "scipy", "mpmath", "abc", "warnings", "contextlib",
}

_PRELOADED_TOOL_NAMES = {
    "web_research", "web_search", "web_read", "wiki", "news_search", "arxiv_search",
    "pubmed_search", "openalex_search", "tech_search", "fast_search",
    "now", "unit_conv", "const", "chem_mass", "stats_check", "finance", "verify_logic",
    "book_search", "book_topics", "book_stats",
    "syms", "grad", "hess", "lap", "taylor", "min_ex", "max_ex", "prove_eq",
    "check_ineq", "falsify", "diff_geom", "solve_ex", "diff_ex", "int_ex", "lim_ex",
    "ser_ex", "verify_code", "doc_info", "doc_grep", "doc_slice", "memo", "recall",
}

_ORIG_IMPORT = builtins.__import__


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level > 0:
        pkg = (globals or {}).get("__package__") or ""
        pkg_root = str(pkg).split(".", 1)[0]
        if pkg_root not in _ALLOWED_MODULES:
            raise ImportError(f"Blocked relative import in cognitive sandbox: pkg={pkg!r} name={name!r}")
        return _ORIG_IMPORT(name, globals, locals, fromlist, level)
    root = name.split(".", 1)[0]
    if root in _PRELOADED_TOOL_NAMES:
        raise ImportError(f"'{name}' is ALREADY a preloaded global function in the kernel — DO NOT import it! Call {root}(...) directly.")
    if root not in _ALLOWED_MODULES:
        raise ImportError(f"Blocked module in cognitive sandbox: {name!r}")
    return _ORIG_IMPORT(name, globals, locals, fromlist, level)


_SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes", "callable",
        "chr", "classmethod", "complex", "dict", "dir", "divmod", "enumerate", "filter",
        "float", "format", "frozenset", "getattr", "hasattr", "hash", "hex", "id",
        "int", "isinstance", "issubclass", "iter", "len", "list", "map", "max", "min",
        "next", "object", "oct", "ord", "pow", "print", "property", "range", "repr",
        "reversed", "round", "set", "setattr", "slice", "sorted", "staticmethod", "str",
        "sum", "super", "tuple", "type", "vars", "zip",
        "Exception", "ArithmeticError", "AssertionError", "AttributeError",
        "FloatingPointError", "IndexError", "KeyError", "LookupError", "NameError",
        "NotImplementedError", "OverflowError", "RuntimeError", "StopIteration",
        "SyntaxError", "TypeError", "ValueError", "ZeroDivisionError",
    )
}
_SAFE_BUILTINS["__import__"] = _safe_import


def _compact_obj(obj, max_len=1450):
    try:
        if obj is None:
            return ""
        if "numpy" in sys.modules and isinstance(obj, sys.modules["numpy"].ndarray):
            _np = sys.modules["numpy"]
            if obj.size <= 16:
                s = _np.array2string(obj, precision=6, suppress_small=True, separator=",")
                return s if len(s) <= max_len else s[:max_len] + "..."
            finite = obj[_np.isfinite(obj)] if _np.issubdtype(obj.dtype, _np.number) else obj
            if finite.size > 0 and _np.issubdtype(obj.dtype, _np.number):
                return (
                    f"ndarray(shape={obj.shape}, dtype={obj.dtype}, "
                    f"min={float(_np.min(finite)):.6g}, max={float(_np.max(finite)):.6g}, "
                    f"norm={float(_np.linalg.norm(finite)):.6g})"
                )
            return f"ndarray(shape={obj.shape}, dtype={obj.dtype})"
        if "sympy" in sys.modules and isinstance(obj, sys.modules["sympy"].MatrixBase) and obj.rows * obj.cols <= 16:
            s = str(obj.tolist())
            return s if len(s) <= max_len else s[:max_len] + "..."
        if isinstance(obj, (dict, list)):
            try:
                s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
            except Exception:
                s = repr(obj)
            return s if len(s) <= max_len else s[:max_len] + f"...(+{len(s)-max_len}c)"
        s = repr(obj)
        if len(s) > max_len:
            return s[:max_len] + f"...(+{len(s)-max_len}c)"
        return s
    except Exception:
        return f"<{type(obj).__name__}>"


# Document store + verified-lemma blackboard
_DOC_TEXT = ""
_DOC_LINES = []
_MEMO = {}


def _doc_info():
    return {
        "loaded": bool(_DOC_TEXT),
        "chars": len(_DOC_TEXT),
        "lines": len(_DOC_LINES),
    }


def _doc_grep(pattern, max_hits=8, ctx_chars=120, ignore_case=True):
    if not _DOC_TEXT:
        return {"error": "no document loaded"}
    flags = re.IGNORECASE if ignore_case else 0
    rx = re.compile(pattern, flags)
    hits = []
    for m in rx.finditer(_DOC_TEXT):
        s = max(0, m.start() - ctx_chars)
        e = min(len(_DOC_TEXT), m.end() + ctx_chars)
        hits.append({
            "pos": m.start(),
            "match": m.group(0)[:120],
            "snippet": _DOC_TEXT[s:e].replace("\n", "\\n"),
        })
        if len(hits) >= max_hits:
            break
    return {"hits": len(hits), "results": hits}


def _doc_slice(start, end):
    if not _DOC_TEXT:
        return ""
    s = max(0, int(start))
    e = min(len(_DOC_TEXT), max(s, int(end)))
    if e - s > 2000:
        e = s + 2000
    return _DOC_TEXT[s:e]


def _memo(key, value):
    _MEMO[str(key)] = _compact_obj(value, 240) if not isinstance(value, str) else value[:240]
    return f"MEMO[{key}]={_MEMO[key]}"


def _recall(key=None):
    if key is None:
        return dict(_MEMO)
    return _MEMO.get(str(key), None)


def _syms(names, **kw):
    return sp.symbols(names, **kw)


def _to_expr(x):
    if isinstance(x, str):
        return sp.sympify(x)
    return sp.sympify(x)


def _prove_eq(lhs, rhs, vars=None, n=48):
    e_l = _to_expr(lhs)
    e_r = _to_expr(rhs)
    diff = e_l - e_r
    free = list(vars) if vars is not None else sorted(diff.free_symbols, key=lambda s: s.name)

    # Fast exact symbolic checks
    for fn in (lambda d: d, sp.expand, sp.together, sp.cancel, sp.factor, sp.simplify, sp.trigsimp):
        try:
            cand = fn(diff)
            if cand == 0 or cand is sp.S.Zero:
                return {"status": "PROVED_EXACT", "diff": "0"}
        except Exception:
            pass

    # Fast numerical falsification (48 random real/positive points)
    if not free:
        try:
            v = complex(diff.evalf(30))
            if abs(v) < 1e-20:
                return {"status": "PROVED_NUM", "err": float(abs(v))}
            return {"status": "FALSE", "diff_val": str(v)}
        except Exception as exc:
            return {"status": "UNKNOWN", "err": str(exc)}

    try:
        f_num = sp.lambdify(free, diff, modules=["numpy", "mpmath"])
    except Exception:
        f_num = None

    rng = np.random.default_rng(42)
    max_err = 0.0
    tested = 0
    for i in range(n):
        pt = []
        for s in free:
            if s.is_positive or s.is_nonnegative:
                pt.append(float(rng.uniform(0.15, 3.5)))
            elif s.is_integer:
                pt.append(int(rng.integers(1, 9)))
            else:
                pt.append(float(rng.uniform(-3.0, 3.0)))
        try:
            val = f_num(*pt) if f_num is not None else complex(diff.subs(dict(zip(free, pt))).evalf())
            val_c = complex(val)
            if not (math.isfinite(val_c.real) and math.isfinite(val_c.imag)):
                continue
            err = abs(val_c)
            tested += 1
            if err > 1e-6:
                ce = {s.name: round(v, 4) if isinstance(v, float) else v for s, v in zip(free, pt)}
                return {
                    "status": "FALSE",
                    "diff": float(err),
                    "counterexample": ce,
                }
            if err > max_err:
                max_err = err
        except Exception:
            continue

    if tested > 0:
        return {"status": "NUM_EQ", "tested": tested, "max_err": float(max_err)}
    return {"status": "UNKNOWN", "simplified": _compact_obj(diff, 200)}


def _check_ineq(expr, vars=None, domain="real", n=2000):
    e = _to_expr(expr)
    free = list(vars) if vars is not None else sorted(e.free_symbols, key=lambda s: s.name)
    try:
        if e.is_nonnegative is True:
            return {"status": "PROVED_EXACT", "min_val": 0.0}
    except Exception:
        pass
    if not free:
        v = float(e.evalf(30))
        return {"status": "PROVED_EXACT" if v >= -1e-15 else "FALSIFIED", "val": v}

    f_num = sp.lambdify(free, e, modules=["numpy"])
    rng = np.random.default_rng(12345)
    d = len(free)

    if domain == "pos":
        X = np.exp(rng.uniform(-4.0, 3.0, size=(n, d)))
    elif domain == "unit":
        X = rng.uniform(0.0, 1.0, size=(n, d))
    elif domain == "prob":
        X = rng.dirichlet(np.ones(d), size=n)
    else:
        X = rng.standard_normal(size=(n, d)) * rng.choice([0.1, 1.0, 5.0], size=(n, 1))

    # Add adversarial boundary points
    if domain == "real":
        extras = np.array([[0.0] * d, [1.0] * d, [-1.0] * d, [1e-4] * d])
    elif domain == "pos":
        extras = np.array([[1e-4] * d, [1.0] * d, [10.0] * d])
    elif domain == "unit":
        extras = np.array([[1e-6] * d, [0.5] * d, [1.0 - 1e-6] * d])
    else:
        extras = np.array([[1.0 / d] * d])
    X = np.vstack([extras, X])

    try:
        vals = np.asarray(f_num(*[X[:, i] for i in range(d)]), dtype=np.float64)
        if vals.ndim == 0:
            vals = np.full(X.shape[0], float(vals))
    except Exception:
        vals_l = []
        for row in X:
            try:
                vals_l.append(float(f_num(*row)))
            except Exception:
                vals_l.append(np.nan)
        vals = np.asarray(vals_l, dtype=np.float64)

    mask = np.isfinite(vals)
    if not np.any(mask):
        return {"status": "ERROR", "msg": "no finite evaluations"}
    valid_vals = vals[mask]
    valid_X = X[mask]
    idx = int(np.argmin(valid_vals))
    min_v = float(valid_vals[idx])
    pt = {s.name: round(float(valid_X[idx, i]), 6) for i, s in enumerate(free)}
    if min_v < -1e-9:
        return {"status": "FALSIFIED", "tested": int(valid_vals.size), "min_val": min_v, "counterexample": pt}
    return {"status": "HOLDS_NUM", "tested": int(valid_vals.size), "min_val": min_v, "argmin": pt}


def _falsify(fn, gen=None, n=2000):
    rng = np.random.default_rng(2026)
    worst = None
    worst_x = None
    for i in range(n):
        if gen is not None:
            try:
                x = gen(rng)
            except TypeError:
                x = gen()
        else:
            x = float(rng.standard_normal() * 3.0)
        res = fn(x)
        if isinstance(res, (bool, np.bool_)):
            if not res:
                return {"status": "FALSIFIED", "trial": i, "counterexample": _compact_obj(x, 220)}
        else:
            v = float(res)
            if worst is None or v < worst:
                worst = v
                worst_x = x
            if v < -1e-9:
                return {"status": "FALSIFIED", "trial": i, "val": v, "counterexample": _compact_obj(x, 220)}
    if worst is not None:
        return {"status": "HOLDS", "trials": n, "min_val": worst, "at": _compact_obj(worst_x, 180)}
    return {"status": "HOLDS", "trials": n}


def _diff_geom(expr, coords):
    e = _to_expr(expr)
    cs = list(coords)
    grad = sp.Matrix([sp.diff(e, c) for c in cs])
    H = sp.hessian(e, cs)
    lap = sp.simplify(sum(H[i, i] for i in range(len(cs))))
    g2 = sp.simplify(sum(g**2 for g in grad))
    h2 = sp.simplify(sum(H[i, j]**2 for i in range(len(cs)) for j in range(len(cs))))
    # Kato gap: |Hess u|^2 - |grad(|grad u|)|^2 = |H|^2 - |H grad u|^2 / |grad u|^2
    Hg = H * grad
    Hg2 = sp.simplify(sum(v**2 for v in Hg))
    kato_gap = sp.simplify(h2 * g2 - Hg2)  # >= 0 iff |grad|grad u||^2 <= |Hess u|^2
    grad_lap = sp.Matrix([sp.diff(lap, c) for c in cs])
    lap_g2 = sp.simplify(sum(sp.diff(g2, c, 2) for c in cs))
    bochner_euclid = sp.simplify(sp.Rational(1, 2) * lap_g2 - h2 - sum(grad[i] * grad_lap[i] for i in range(len(cs))))
    return {
        "grad": grad.T.tolist()[0],
        "lap": lap,
        "grad_norm2": g2,
        "hess_frob2": h2,
        "kato_num_gap": kato_gap,
        "bochner_euclid_resid": bochner_euclid,
    }


def _grad(expr, coords):
    e = _to_expr(expr)
    return sp.Matrix([sp.diff(e, c) for c in coords])


def _hess(expr, coords):
    return sp.hessian(_to_expr(expr), list(coords))


def _lap(expr, coords):
    e = _to_expr(expr)
    return sp.simplify(sum(sp.diff(e, c, 2) for c in coords))


def _taylor(expr, x, x0=0, n=8):
    return sp.series(_to_expr(expr), x, x0, int(n)).removeO()


def _extrema_ex(expr, var, lo=None, hi=None, find_max=False):
    e = _to_expr(expr)
    if lo is None:
        lo = -sp.oo
    if hi is None:
        hi = sp.oo
    if isinstance(var, (tuple, list)):
        var = var[0]
    dom = sp.Interval(lo, hi)
    # 1) Try exact SymPy calculus extremum
    try:
        fn = sp.calculus.util.maximum if find_max else sp.calculus.util.minimum
        ex_val = sp.simplify(fn(e, var, dom))
        if ex_val is not None and not isinstance(ex_val, (sp.AccumBounds,)):
            val_f = None
            try:
                val_f = float(ex_val.evalf())
            except Exception:
                pass
            # Also locate argmin/argmax via stationary points
            crit = []
            try:
                sols = sp.solve(sp.diff(e, var), var)
                for s in sols:
                    try:
                        sf = complex(s.evalf())
                        if abs(sf.imag) < 1e-9:
                            xv = sf.real
                            lo_f = -math.inf if lo == -sp.oo else float(sp.N(lo))
                            hi_f = math.inf if hi == sp.oo else float(sp.N(hi))
                            if lo_f - 1e-9 <= xv <= hi_f + 1e-9:
                                crit.append(str(sp.simplify(s)))
                    except Exception:
                        pass
            except Exception:
                pass
            key = "max" if find_max else "min"
            out = {"status": "EXACT", key: str(ex_val)}
            if val_f is not None and math.isfinite(val_f):
                out[key + "_num"] = round(val_f, 10)
            if crit:
                out["crit_pts"] = crit[:4]
            return out
    except Exception:
        pass
    # 2) Robust multi-start numerical fallback (SciPy)
    f_num = sp.lambdify(var, e, modules=["numpy"])
    lo_f = -50.0 if lo == -sp.oo else float(sp.N(lo))
    hi_f = 50.0 if hi == sp.oo else float(sp.N(hi))
    grid = np.linspace(lo_f, hi_f, 4001)
    vals = np.asarray(f_num(grid), dtype=np.float64)
    if vals.ndim == 0:
        vals = np.full_like(grid, float(vals))
    mask = np.isfinite(vals)
    if not np.any(mask):
        return {"status": "ERR", "msg": "no finite values on domain"}
    vg, gg = vals[mask], grid[mask]
    idx = int(np.argmax(vg) if find_max else np.argmin(vg))
    x0 = float(gg[idx])
    b_lo = max(lo_f, x0 - (hi_f - lo_f) / 40.0)
    b_hi = min(hi_f, x0 + (hi_f - lo_f) / 40.0)
    obj = (lambda z: -float(f_num(z))) if find_max else (lambda z: float(f_num(z)))
    res = opt.minimize_scalar(obj, bounds=(b_lo, b_hi), method="bounded")
    best_x = float(res.x)
    best_v = float(-res.fun if find_max else res.fun)
    key = "max" if find_max else "min"
    return {"status": "NUM", key: round(best_v, 12), "at": round(best_x, 10)}


def _min_ex(expr, var, lo=None, hi=None):
    return _extrema_ex(expr, var, lo=lo, hi=hi, find_max=False)


def _max_ex(expr, var, lo=None, hi=None):
    return _extrema_ex(expr, var, lo=lo, hi=hi, find_max=True)


def _solve_ex(eqs, vars=None):
    return sp.solve(eqs, vars) if vars is not None else sp.solve(eqs)


def _diff_ex(expr, *args):
    return sp.diff(_to_expr(expr), *args)


def _int_ex(expr, *args):
    return sp.integrate(_to_expr(expr), *args)


def _lim_ex(expr, x, x0, dir="+"):
    return sp.limit(_to_expr(expr), x, x0, dir=dir)


def _ser_ex(expr, x, x0=0, n=6):
    return sp.series(_to_expr(expr), x, x0, n)


def _verify_code(code_str, tests_str=""):
    ns = {"__builtins__": _SAFE_BUILTINS, "math": math, "np": np, "sp": sp, "re": re, "json": json, "itertools": itertools, "collections": collections, "fractions": fractions, "heapq": heapq, "bisect": bisect}
    buf = io.StringIO()
    old_out = sys.stdout
    t0 = time.perf_counter()
    try:
        sys.stdout = buf
        exec(compile(code_str, "<candidate>", "exec"), ns)
        n_asserts = 0
        if tests_str and tests_str.strip():
            tree = ast.parse(tests_str, "<tests>", "exec")
            n_asserts = sum(isinstance(node, ast.Assert) for node in ast.walk(tree))
            exec(compile(tree, "<tests>", "exec"), ns)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = buf.getvalue().strip()
        res = {"status": "PASS", "asserts": n_asserts, "ms": round(dt_ms, 2)}
        if out:
            res["stdout"] = out[:360]
        return res
    except Exception as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        tb = traceback.format_exc().strip().splitlines()
        short_tb = " | ".join(tb[-3:])
        return {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}", "trace": short_tb[:420], "ms": round(dt_ms, 2)}
    finally:
        sys.stdout = old_out


# =============================================================================
# LIVE MULTI-SOURCE WEB RESEARCH & FAST PRECISION TOOLS (SSRF-SAFE, ZERO-BLOAT)
# =============================================================================

_WEB_UA = "HyperNeutrino-M1/2.0 (Local Cognitive Research Engine)"
_WEB_CACHE = collections.OrderedDict()  # Bounded LRU URL/query cache (max 256 entries)
_WEB_CACHE_MAX = 256


def _web_cache_set(k, v):
    _WEB_CACHE[k] = v
    _WEB_CACHE.move_to_end(k)
    while len(_WEB_CACHE) > _WEB_CACHE_MAX:
        _WEB_CACHE.popitem(last=False)


def _validate_public_url(url):
    p = _uparse.urlparse(str(url or "").strip())
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError(f"Blocked non-public URL scheme/host: {url!r}")
    host = p.hostname.lower().strip(".")
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        raise ValueError(f"Blocked local host: {host}")
    try:
        infos = _socket.getaddrinfo(host, p.port or (443 if p.scheme == "https" else 80), type=_socket.SOCK_STREAM)
    except Exception as exc:
        raise ValueError(f"DNS lookup failed for {host}: {exc}")
    for fam, _st, _pr, _cn, sa in infos:
        ip_s = sa[0]
        ip = _ipaddress.ip_address(ip_s)
        chk = ip.ipv4_mapped if getattr(ip, "ipv4_mapped", None) is not None else ip
        if (not chk.is_global) or chk.is_private or chk.is_loopback or chk.is_link_local or chk.is_multicast or chk.is_reserved or chk.is_unspecified:
            raise ValueError(f"Blocked non-public/internal IP: {ip_s}")
    return p.geturl()


class _SafeRedirectHandler(_ureq.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        full = _uparse.urljoin(req.full_url, newurl)
        _validate_public_url(full)
        return super().redirect_request(req, fp, code, msg, headers, full)


_SAFE_OPENER = _ureq.build_opener(_SafeRedirectHandler())


def _http_get_text(url, timeout=5.0, max_bytes=262144, extra_headers=None):
    safe_url = _validate_public_url(url)
    hdrs = {"User-Agent": _WEB_UA, "Accept-Encoding": "gzip"}
    if extra_headers:
        hdrs.update(extra_headers)
    req = _ureq.Request(safe_url, headers=hdrs)
    cap = int(max_bytes)
    with _SAFE_OPENER.open(req, timeout=float(timeout)) as resp:
        is_gz = (resp.headers.get("Content-Encoding") or "").lower() == "gzip"
        if is_gz:
            dec = _zlib.decompressobj(16 + _zlib.MAX_WBITS)
            out_chunks = []
            tot_out = 0
            tot_in = 0
            while tot_out < cap and tot_in < cap * 2:
                blk = resp.read(16384)
                if not blk:
                    break
                tot_in += len(blk)
                try:
                    piece = dec.decompress(blk, cap - tot_out)
                except Exception:
                    break
                if piece:
                    out_chunks.append(piece)
                    tot_out += len(piece)
                if dec.eof:
                    break
            raw = b"".join(out_chunks)
        else:
            raw = resp.read(cap)
        ctype = resp.headers.get("Content-Type") or ""
        m_enc = re.search(r"charset=([A-Za-z0-9_\-]+)", ctype, re.IGNORECASE)
        enc = m_enc.group(1) if m_enc else "utf-8"
        try:
            text = raw.decode(enc, errors="replace")
        except Exception:
            text = raw.decode("utf-8", errors="replace")
        return text, resp.geturl(), ctype


class _CleanTextHTML(_html_parser.HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "iframe", "form"}
    _BLOCK = {"p", "div", "section", "article", "li", "tr", "h1", "h2", "h3", "h4", "br", "pre", "blockquote"}

    def __init__(self):
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self.title = ""
        self._parts = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in self._SKIP:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif self._skip_depth == 0 and t in self._BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in self._BLOCK:
            self._parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self):
        raw = "".join(self._parts)
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        lines = [ln for ln in lines if len(ln) >= 24]
        return "\n".join(lines)


def _strip_tags(s):
    return re.sub(r"\s+", " ", _html.unescape(re.sub(r"<[^>]+>", " ", str(s or "")))).strip()


def _fast_search(text, query, top_k=5, max_chars=1400):
    """Ultra-fast (<1ms) accent-folded BM25 paragraph ranker over any text block."""
    if not text:
        return ""
    q_terms = [w for w in _book_terms(query) if len(w) >= 3]
    paras = [p.strip() for p in re.split(r"\n{1,}", str(text)) if len(p.strip()) >= 25]
    if not paras:
        return str(text)[: int(max_chars)]
    if not q_terms:
        return "\n".join(paras)[: int(max_chars)]
    n_p = len(paras)
    df = {}
    p_toks = []
    for p in paras:
        toks = [w for w in _book_terms(p) if len(w) >= 3]
        p_toks.append(toks)
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    avg_dl = sum(len(x) for x in p_toks) / max(1, n_p)
    scored = []
    for idx, (p, toks) in enumerate(zip(paras, p_toks)):
        tf = collections.Counter(toks)
        sc = 0.0
        dl = len(toks)
        for qt in set(q_terms):
            f = tf.get(qt, 0)
            if f > 0:
                idf = math.log((n_p - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5) + 1.0)
                sc += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / max(1.0, avg_dl)))
        if sc > 0.0:
            scored.append((sc, idx, p))
    if not scored:
        return "\n".join(paras[: int(top_k)])[: int(max_chars)]
    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = sorted(scored[: int(top_k)], key=lambda x: x[1])
    out = "\n".join(x[2] for x in chosen)
    return out[: int(max_chars)]


def _lexical_relevant(query, text):
    """Filter out off-topic spam results by requiring overlap with meaningful query keywords."""
    stop = {"the", "and", "for", "with", "from", "that", "this", "what", "how", "why", "who",
            "para", "com", "sobre", "como", "qual", "quais", "uma", "dos", "das", "nos", "nas",
            "definicao", "formal", "breakthrough", "recent", "latest", "2024", "2025", "2026"}
    q_toks = [t for t in _book_terms(query) if len(t) >= 3 and t not in stop]
    if not q_toks:
        return True
    t_set = set(_book_terms(text))
    hits = sum(1 for qt in set(q_toks) if qt in t_set)
    need = 1 if len(set(q_toks)) <= 2 else 2
    return hits >= min(need, len(set(q_toks)))


def _wiki_search_list(query, n=4, lang="pt"):
    lg = "pt" if str(lang).lower().startswith("pt") else str(lang).lower()[:2]
    # Also prepare a shorter 3-keyword fallback query when long 7-word queries miss Wikipedia search
    q_words = [w for w in re.findall(r"[A-Za-zÀ-ÿ0-9\-]{3,}", str(query or "")) if _book_fold(w) not in {"regras", "excecoes", "casos", "sobre", "como", "quais", "para", "rules", "exceptions"}]
    short_q = " ".join(q_words[:3]) if len(q_words) > 3 else ""
    out = []
    seen_t = set()
    for cur_lg in ([lg, "en"] if lg != "en" else ["en"]):
        for q_try in ([query, short_q] if short_q else [query]):
            try:
                su = f"https://{cur_lg}.wikipedia.org/w/api.php?action=query&list=search&srsearch={_uparse.quote_plus(q_try)}&srlimit={n}&format=json"
                txt, _, _ = _http_get_text(su, timeout=4.5)
                hits = (json.loads(txt).get("query", {}).get("search") or [])
                for h in hits:
                    title = str(h.get("title") or "").strip()
                    snip = _strip_tags(h.get("snippet") or "")[:200]
                    url = f"https://{cur_lg}.wikipedia.org/wiki/{_uparse.quote(title.replace(' ', '_'))}"
                    if title and url not in seen_t:
                        seen_t.add(url)
                        out.append({"title": f"{title} (Wikipedia {cur_lg.upper()})", "url": url, "snippet": snip})
                if len(out) >= n:
                    return out[:n]
            except Exception:
                continue
    return out[:n]


def _web_search(query, n=5, lang="pt"):
    """Live general web search (BYOK Brave API if set, or zero-CAPTCHA parallel Wikipedia + Google News with relevance filter)."""
    q = str(query or "").strip()
    if not q:
        return []
    n = max(1, min(int(n), 8))
    ck = ("ws", q, n, lang)
    if ck in _WEB_CACHE:
        return _WEB_CACHE[ck]

    results = []
    brave_key = _os.environ.get("BRAVE_API_KEY", "").strip()
    if brave_key:
        try:
            u = f"https://api.search.brave.com/res/v1/web/search?q={_uparse.quote_plus(q)}&count={n}"
            txt, _, _ = _http_get_text(u, timeout=5.0, extra_headers={"X-Subscription-Token": brave_key, "Accept": "application/json"})
            data = json.loads(txt)
            for item in (data.get("web", {}).get("results") or [])[:n]:
                results.append({
                    "title": str(item.get("title") or "")[:110],
                    "url": str(item.get("url") or ""),
                    "snippet": _strip_tags(item.get("description") or "")[:200],
                })
        except Exception:
            results = []

    # Default zero-key open aggregator (replaces broken/poisoned Bing RSS):
    # parallel Wikipedia (PT+EN when query looks English) + Google News filtered strictly for lexical relevance!
    if not results:
        q_low = f" {q.lower()} "
        _en_hints = sum(1 for w in (" the ", " of ", " in ", " most ", " how ", " what ", " history", " death", " world", " model", " parameters") if w in q_low)
        _pt_hints = sum(1 for w in (" da ", " do ", " de ", " dos ", " das ", " mais ", " como ", " qual ", " história", " equação", " grau", " mundo") if w in q_low) or any(ord(c) > 127 for c in q)
        wiki_lang = "en" if (str(lang).lower().startswith("pt") and _en_hints >= 2 and not _pt_hints) else lang
        ex = _cf.ThreadPoolExecutor(max_workers=3)
        try:
            f_wk = ex.submit(_wiki_search_list, q, max(3, n), wiki_lang)
            f_n1 = ex.submit(_news_search, q, max(3, n), wiki_lang)
            f_n2 = ex.submit(_news_search, q, 3, "en") if str(wiki_lang).lower().startswith("pt") else None
            wk_hits = f_wk.result() or []
            n1_hits = f_n1.result() or []
            n2_hits = f_n2.result() if f_n2 is not None else []
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        seen_u = set()
        merged = []
        for item in wk_hits:
            u = item.get("url", "")
            if u and u not in seen_u and _lexical_relevant(q, f"{item.get('title','')} {item.get('snippet','')}"):
                seen_u.add(u)
                merged.append(item)
        for item in (n1_hits + n2_hits):
            if not isinstance(item, dict) or not item.get("title"):
                continue
            u = item.get("url", "")
            if u and u not in seen_u and _lexical_relevant(q, f"{item.get('title','')} {item.get('source','')}"):
                seen_u.add(u)
                merged.append({
                    "title": item["title"],
                    "url": u,
                    "snippet": f"{item.get('source','')} ({item.get('date','')})".strip(),
                })
        results = merged[:n] if merged else (wk_hits[:n] or [])

    _web_cache_set(ck, results)
    return results


def _web_read(url, query=None, max_chars=1200):
    """Fetch & clean a public webpage (SSRF-safe, 256KB cap) and return the most relevant passages."""
    ck = ("wr", str(url), str(query or ""), int(max_chars))
    if ck in _WEB_CACHE:
        return _WEB_CACHE[ck]
    try:
        body, final_url, ctype = _http_get_text(url, timeout=5.5, max_bytes=262144)
        low = body[:2000].lower()
        if ("verify you are human" in low or "cf-turnstile" in low or "just a moment..." in low or
            ("captcha" in low and len(body) < 8000 and "<article" not in body.lower())):
            return {"url": final_url, "error": "blocked_by_antibot_or_captcha"}
        if "json" in ctype.lower():
            txt = body[: int(max_chars)]
            title = ""
        elif "html" in ctype.lower() or "<html" in low or "<body" in low:
            p = _CleanTextHTML()
            p.feed(body)
            title = _strip_tags(p.title)[:110]
            cleaned = p.get_text()
            txt = _fast_search(cleaned, query, top_k=5, max_chars=int(max_chars)) if query else cleaned[: int(max_chars)]
        else:
            title = ""
            txt = _fast_search(body, query, top_k=5, max_chars=int(max_chars)) if query else body[: int(max_chars)]
        res = {"url": final_url, "title": title, "excerpt": txt}
        _WEB_CACHE[ck] = res
        return res
    except Exception as exc:
        return {"url": str(url), "error": str(exc)[:180]}


def _wiki(topic, lang="pt", query=None, max_chars=1800):
    """Official Wikipedia API lookup: fetches FULL plaintext article (&redirects=1), lists sections,
    and extracts the densest rule/mechanism passages via accent-folded BM25 (instead of only the history intro!)."""
    t = str(topic or "").strip()
    if not t:
        return {}
    lg = "pt" if str(lang).lower().startswith("pt") else str(lang).lower()[:2]
    ck = ("wiki2", t, lg, str(query or ""), int(max_chars))
    if ck in _WEB_CACHE:
        return _WEB_CACHE[ck]
    try:
        su = f"https://{lg}.wikipedia.org/w/api.php?action=query&list=search&srsearch={_uparse.quote_plus(t)}&srlimit=3&format=json"
        txt, _, _ = _http_get_text(su, timeout=5.0)
        hits = (json.loads(txt).get("query", {}).get("search") or [])
        if not hits and lg != "en":
            lg = "en"
            su = f"https://{lg}.wikipedia.org/w/api.php?action=query&list=search&srsearch={_uparse.quote_plus(t)}&srlimit=3&format=json"
            txt, _, _ = _http_get_text(su, timeout=5.0)
            hits = (json.loads(txt).get("query", {}).get("search") or [])
        if not hits:
            return {"found": False, "query": t}
        best_title = hits[0]["title"]
        ext_u = (
            f"https://{lg}.wikipedia.org/w/api.php?action=query&redirects=1&prop=extracts&explaintext=1"
            f"&titles={_uparse.quote(best_title.replace(' ', '_'))}&format=json"
        )
        rtxt, _, _ = _http_get_text(ext_u, timeout=6.0)
        pages = (json.loads(rtxt).get("query", {}).get("pages") or {})
        full_text = ""
        resolved_title = best_title
        for _pid, pinfo in pages.items():
            full_text = str(pinfo.get("extract") or "").strip()
            if pinfo.get("title"):
                resolved_title = str(pinfo["title"])
            if full_text:
                break

        # Strip References / External links / Ver também tail
        cut_m = re.search(r"(?im)^==\s*(refer[eê]ncias|ver tamb[eé]m|liga[cç][oõ]es externas|bibliografia|see also|references|external links)\s*==", full_text)
        clean_body = full_text[: cut_m.start()].strip() if cut_m else full_text
        sections = [
            s.strip() for s in re.findall(r"(?m)^==+\s*(.+?)\s*==+$", clean_body)
            if len(s.strip()) >= 2
        ][:10]

        cap = int(max_chars)
        if len(clean_body) <= cap:
            extract = clean_body
        else:
            # Keep concise intro + pull the densest substantive rule/mechanism sections from the full article!
            first_sec = re.search(r"(?m)^==\s+", clean_body)
            intro = (clean_body[: first_sec.start()].strip() if first_sec else clean_body[:420])[:380]
            rest = clean_body[first_sec.start():] if first_sec else clean_body[380:]
            focus_q = str(query).strip() if query else f"{resolved_title} regras casos obrigatoria proibida facultativa excecoes exemplos usos definicao mecanismo"
            deep_part = _fast_search(rest, focus_q, top_k=7, max_chars=max(500, cap - len(intro) - 24)) if rest.strip() else ""
            extract = (intro + ("\n...\n" + deep_part if deep_part else ""))[:cap]

        page_url = f"https://{lg}.wikipedia.org/wiki/{_uparse.quote(resolved_title.replace(' ', '_'))}"
        related = [
            {"title": h["title"], "url": f"https://{lg}.wikipedia.org/wiki/{_uparse.quote(h['title'].replace(' ', '_'))}"}
            for h in hits[1:3]
        ]
        res = {
            "found": True,
            "title": resolved_title,
            "url": page_url,
            "sections": sections,
            "extract": extract,
            "related": related,
        }
        _WEB_CACHE[ck] = res
        return res
    except Exception as exc:
        return {"found": False, "error": str(exc)[:160]}


def _news_search(query, n=5, lang="pt"):
    """Live Google News RSS search (~500ms, clean dates + publishers + headlines, zero protobuf URL bloat)."""
    q = str(query or "").strip()
    n = max(1, min(int(n), 8))
    if str(lang).lower().startswith("pt"):
        u = f"https://news.google.com/rss/search?q={_uparse.quote_plus(q)}&hl=pt-BR&gl=BR&ceid=BR:pt-419"
    else:
        u = f"https://news.google.com/rss/search?q={_uparse.quote_plus(q)}&hl=en-US&gl=US&ceid=US:en"
    try:
        xml_txt, _, _ = _http_get_text(u, timeout=5.0)
        root = _ET.fromstring(xml_txt)
        out = []
        for it in root.findall(".//item")[:n]:
            src_el = it.find("source")
            src_name = (src_el.text if src_el is not None and src_el.text else "")[:50]
            src_url = (src_el.attrib.get("url", "") if src_el is not None else "").strip()
            raw_link = (it.findtext("link") or "").strip()
            # Avoid 380-char opaque Google News protobuf URLs blowing out KV context budget
            clean_url = src_url if (src_url and "news.google.com/rss/articles/" in raw_link) else raw_link[:140]
            out.append({
                "title": _strip_tags(it.findtext("title") or "")[:125],
                "date": (it.findtext("pubDate") or "")[:22],
                "source": src_name,
                "url": clean_url,
            })
        return out
    except Exception as exc:
        return [{"error": str(exc)[:160]}]


def _arxiv_search(query, n=4, recent=False):
    """Official arXiv API search (CS/Physics/Math preprints). Auto-sorts by newest when recent=True or query mentions 2024-2026."""
    q = str(query or "").strip()
    n = max(1, min(int(n), 6))
    wants_recent = bool(recent) or bool(re.search(r"\b(202[4-7]|recent|latest|recente|recentes|novo|novos)\b", q, re.IGNORECASE))
    # Strip year/recency tokens so arXiv doesn't treat '2025' as a required keyword in abstracts
    clean_q = re.sub(r"\b(202[0-7]|recent|latest|recente|recentes|breakthrough|experimental|violation)\b", " ", q, flags=re.IGNORECASE)
    terms = [w for w in re.findall(r"[A-Za-z0-9\-]{2,}", clean_q) if w.lower() not in {"the", "and", "for", "with", "from", "that", "this", "derivation", "paper", "papers"}]
    if not terms:
        terms = re.findall(r"[A-Za-z0-9\-]{2,}", q)[:4]

    def _run_arxiv(sq, sort_recent):
        sort_qs = "&sortBy=submittedDate&sortOrder=descending" if sort_recent else ""
        u = f"https://export.arxiv.org/api/query?search_query={_uparse.quote(sq)}&start=0&max_results={n}{sort_qs}"
        xml_txt, _, _ = _http_get_text(u, timeout=6.0)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        root = _ET.fromstring(xml_txt)
        out = []
        for entry in root.findall("a:entry", ns)[:n]:
            aid = (entry.findtext("a:id", "", ns) or "").strip()
            title = _strip_tags(entry.findtext("a:title", "", ns))[:130]
            pub = (entry.findtext("a:published", "", ns) or "")[:10]
            summ = _strip_tags(entry.findtext("a:summary", "", ns))[:220]
            auths = [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)[:3]]
            if title and aid:
                out.append({"title": title, "date": pub, "authors": ", ".join(auths), "url": aid, "abstract": summ})
        return out

    try:
        and_sq = " AND ".join(f"all:{t}" for t in terms[:3]) if terms else f"all:{q}"
        res = _run_arxiv(and_sq, wants_recent)
        if not res and len(terms) > 2:
            res = _run_arxiv(" AND ".join(f"all:{t}" for t in terms[:2]), wants_recent)
        if not res:
            res = _run_arxiv(f"all:{' '.join(terms[:4]) or q}", False)
        return res
    except Exception as exc:
        return [{"error": str(exc)[:160]}]


def _pubmed_search(query, n=4):
    """Official NCBI PubMed E-utilities search (peer-reviewed clinical/biomedical literature)."""
    q = str(query or "").strip()
    n = max(1, min(int(n), 6))
    try:
        u1 = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={_uparse.quote_plus(q)}&retmax={n}&retmode=json"
        t1, _, _ = _http_get_text(u1, timeout=5.0)
        ids = json.loads(t1).get("esearchresult", {}).get("idlist") or []
        if not ids:
            return []
        u2 = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&id={','.join(ids)}&retmode=json"
        t2, _, _ = _http_get_text(u2, timeout=5.0)
        res = json.loads(t2).get("result") or {}
        out = []
        for pmid in ids:
            item = res.get(pmid) or {}
            out.append({
                "pmid": pmid,
                "title": _strip_tags(item.get("title") or "")[:140],
                "journal": str(item.get("source") or "")[:50],
                "date": str(item.get("pubdate") or "")[:20],
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            })
        return out
    except Exception as exc:
        return [{"error": str(exc)[:160]}]


def _openalex_search(query, n=4, from_year=None):
    """Official OpenAlex scholarly search (all scientific disciplines + citation counts; supports recent year filtering)."""
    q = str(query or "").strip()
    n = max(1, min(int(n), 6))
    yr = from_year
    if yr is None:
        ym = re.search(r"\b(202[3-7])\b", q)
        if ym:
            yr = int(ym.group(1))
    clean_q = re.sub(r"\b202[0-7]\b", " ", q).strip() or q

    def _run_oa(use_yr):
        filt = f"&filter=from_publication_date:{int(use_yr)}-01-01&sort=cited_by_count:desc" if use_yr else ""
        u = f"https://api.openalex.org/works?search={_uparse.quote_plus(clean_q)}&per-page={n}{filt}&select=id,title,publication_year,cited_by_count,doi,primary_location"
        txt, _, _ = _http_get_text(u, timeout=5.5)
        items = json.loads(txt).get("results") or []
        out = []
        for w in items[:n]:
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            out.append({
                "title": str(w.get("title") or "")[:130],
                "year": w.get("publication_year"),
                "cites": w.get("cited_by_count"),
                "venue": str(src)[:50],
                "url": w.get("doi") or w.get("id") or "",
            })
        return out

    try:
        res = _run_oa(yr)
        if not res and yr:
            res = _run_oa(None)
        return res
    except Exception as exc:
        return [{"error": str(exc)[:160]}]


def _tech_search(query, n=3):
    """Parallel search across GitHub repos, StackOverflow and Hacker News Algolia."""
    q = str(query or "").strip()
    n = max(1, min(int(n), 5))
    def _gh():
        try:
            t, _, _ = _http_get_text(f"https://api.github.com/search/repositories?q={_uparse.quote_plus(q)}&per_page={n}", timeout=5.0)
            return [{"repo": x["full_name"], "stars": x["stargazers_count"], "desc": str(x.get("description") or "")[:110], "url": x["html_url"]} for x in (json.loads(t).get("items") or [])[:n]]
        except Exception:
            return []
    def _so():
        try:
            t, _, _ = _http_get_text(f"https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&q={_uparse.quote_plus(q)}&site=stackoverflow&pagesize={n}", timeout=5.0)
            return [{"title": _html.unescape(x["title"])[:110], "score": x["score"], "answered": x["is_answered"], "url": x["link"]} for x in (json.loads(t).get("items") or [])[:n]]
        except Exception:
            return []
    def _hn():
        try:
            t, _, _ = _http_get_text(f"https://hn.algolia.com/api/v1/search?query={_uparse.quote_plus(q)}&hitsPerPage={n}", timeout=5.0)
            return [{"title": str(x.get("title") or "")[:110], "pts": x.get("points"), "url": x.get("url") or f"https://news.ycombinator.com/item?id={x.get('objectID')}"} for x in (json.loads(t).get("hits") or [])[:n] if x.get("title")]
        except Exception:
            return []
    ex = _cf.ThreadPoolExecutor(max_workers=3)
    try:
        f_gh, f_so, f_hn = ex.submit(_gh), ex.submit(_so), ex.submit(_hn)
        return {"github": f_gh.result(), "stackoverflow": f_so.result(), "hn": f_hn.result()}
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def _web_research(query, n=3, lang="pt", deep=True):
    """Parallel Multi-Source Researcher (Wikipedia PT/EN + Google News + OpenAlex scholarly check).
    Returns a compact, high-authority, zero-spam cited brief with real URLs."""
    q = str(query or "").strip()
    n = max(1, min(int(n), 4))
    ex = _cf.ThreadPoolExecutor(max_workers=4)
    try:
        f_wk_list = ex.submit(_wiki_search_list, q, max(4, n + 1), lang)
        f_wik = ex.submit(_wiki, q, lang, q, 650)
        f_nws = ex.submit(_news_search, q, 4, lang)
        f_oa = ex.submit(_openalex_search, q, 2)
        wk_hits = f_wk_list.result() or []
        wik_res = f_wik.result()
        nws_res = f_nws.result()
        oa_res = f_oa.result()
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    web_hits = [h for h in wk_hits if _lexical_relevant(q, f"{h.get('title','')} {h.get('snippet','')}")][:max(4, n + 1)] or wk_hits[:n]

    out = {"query": q, "date": _dt.datetime.now().strftime("%Y-%m-%d")}

    clean_news = [
        x for x in (nws_res or [])
        if isinstance(x, dict) and x.get("title") and _lexical_relevant(q, f"{x.get('title','')} {x.get('source','')}")
    ]
    if clean_news:
        out["news"] = [
            {"title": x["title"][:100], "date": x["date"][:16], "src": x["source"][:30], "url": x.get("url", "")[:90]}
            for x in clean_news[:3]
        ]

    if isinstance(wik_res, dict) and wik_res.get("found"):
        out["wiki"] = {"title": wik_res["title"], "url": wik_res["url"][:120], "text": wik_res["extract"][:340]}

    clean_hits = [h for h in (web_hits or []) if isinstance(h, dict) and h.get("url")]
    if clean_hits:
        out["web"] = [{"title": h["title"][:85], "url": h["url"][:120], "info": h.get("snippet", "")[:170]} for h in clean_hits[:n]]

    clean_oa = [x for x in (oa_res or []) if isinstance(x, dict) and x.get("title") and x.get("url")]
    if clean_oa:
        out["papers"] = clean_oa[:2]
    return out


# =============================================================================
# ULTRA-FAST LOCAL PRECISION & FACT-CHECKING TOOLS (< 2 ms, ZERO NETWORK)
# =============================================================================

def _now():
    dt = _dt.datetime.now().astimezone()
    return {
        "iso": dt.isoformat(timespec="seconds"),
        "date": dt.strftime("%Y-%m-%d"),
        "time": dt.strftime("%H:%M:%S"),
        "weekday": dt.strftime("%A"),
        "tz": str(dt.tzinfo),
        "unix": int(dt.timestamp()),
    }


_CODATA_CONSTS = {
    "c": (299792458.0, "m/s", "Speed of light in vacuum"),
    "h": (6.62607015e-34, "J*s", "Planck constant"),
    "hbar": (1.0545718176461565e-34, "J*s", "Reduced Planck constant"),
    "G": (6.67430e-11, "m^3/(kg*s^2)", "Newtonian constant of gravitation"),
    "k_B": (1.380649e-23, "J/K", "Boltzmann constant"),
    "N_A": (6.02214076e23, "1/mol", "Avogadro constant"),
    "e": (1.602176634e-19, "C", "Elementary charge"),
    "m_e": (9.1093837139e-31, "kg", "Electron mass"),
    "m_p": (1.67262192595e-27, "kg", "Proton mass"),
    "R": (8.31446261815324, "J/(mol*K)", "Molar gas constant"),
    "alpha": (7.2973525643e-3, "1", "Fine-structure constant"),
    "sigma": (5.670374419e-8, "W/(m^2*K^4)", "Stefan-Boltzmann constant"),
    "eps0": (8.8541878188e-12, "F/m", "Vacuum electric permittivity"),
    "mu0": (1.25663706127e-6, "N/A^2", "Vacuum magnetic permeability"),
    "g0": (9.80665, "m/s^2", "Standard gravity"),
    "au": (1.495978707e11, "m", "Astronomical unit"),
    "ly": (9.4607304725808e15, "m", "Light-year"),
    "pc": (3.085677581491367e16, "m", "Parsec"),
    "M_sun": (1.988416e30, "kg", "Solar mass"),
    "R_earth": (6.371e6, "m", "Mean Earth radius"),
}


def _const(name=None):
    if not name:
        return list(_CODATA_CONSTS.keys())
    k = str(name).strip()
    if k in _CODATA_CONSTS:
        v, u, d = _CODATA_CONSTS[k]
        return {"name": k, "value": v, "unit": u, "desc": d}
    for ck, (v, u, d) in _CODATA_CONSTS.items():
        if ck.lower() == k.lower():
            return {"name": ck, "value": v, "unit": u, "desc": d}
    return {"error": f"Unknown constant {name!r}", "available": list(_CODATA_CONSTS.keys())}


_UNIT_GROUPS = {
    "len": {"m": 1.0, "km": 1e3, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344, "nmi": 1852.0},
    "mass": {"kg": 1.0, "g": 1e-3, "mg": 1e-6, "ug": 1e-9, "t": 1e3, "lb": 0.45359237, "oz": 0.028349523125},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "min": 60.0, "h": 3600.0, "d": 86400.0, "yr": 31557600.0},
    "energy": {"J": 1.0, "kJ": 1e3, "MJ": 1e6, "cal": 4.184, "kcal": 4184.0, "Wh": 3600.0, "kWh": 3.6e6, "eV": 1.602176634e-19, "MeV": 1.602176634e-13},
    "press": {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "bar": 1e5, "atm": 101325.0, "mmHg": 133.322387415, "torr": 133.322368421, "psi": 6894.757293168},
    "speed": {"m/s": 1.0, "km/h": 1.0 / 3.6, "mph": 0.44704, "kt": 1852.0 / 3600.0, "c": 299792458.0},
    "data": {"B": 1.0, "KB": 1024.0, "MB": 1024.0**2, "GB": 1024.0**3, "TB": 1024.0**4, "bit": 0.125},
    "glu": {"mg/dL_glu": 1.0, "mmol/L_glu": 18.0182},
    "chol": {"mg/dL_chol": 1.0, "mmol/L_chol": 38.67},
    "trig": {"mg/dL_trig": 1.0, "mmol/L_trig": 88.57},
    "creat": {"mg/dL_creat": 1.0, "umol/L_creat": 0.011312},
}


def _unit_conv(val, from_u, to_u):
    v = float(val)
    fu, tu = str(from_u).strip(), str(to_u).strip()
    if fu in ("C", "F", "K") and tu in ("C", "F", "K"):
        k = v + 273.15 if fu == "C" else ((v - 32.0) * 5.0 / 9.0 + 273.15 if fu == "F" else v)
        res = k - 273.15 if tu == "C" else ((k - 273.15) * 9.0 / 5.0 + 32.0 if tu == "F" else k)
        return {"value": round(res, 10), "unit": tu}
    for _g, tbl in _UNIT_GROUPS.items():
        if fu in tbl and tu in tbl:
            res = v * tbl[fu] / tbl[tu]
            return {"value": round(res, 10), "unit": tu}
    raise ValueError(f"Unsupported unit conversion: {from_u!r} -> {to_u!r}")


_ATOMIC_MASS = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Ne": 20.180, "Na": 22.990, "Mg": 24.305, "Al": 26.982, "Si": 28.085, "P": 30.974, "S": 32.06,
    "Cl": 35.45, "Ar": 39.948, "K": 39.098, "Ca": 40.078, "Ti": 47.867, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845,
    "Co": 58.933, "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Br": 79.904, "Ag": 107.868, "I": 126.904,
    "Ba": 137.327, "Pt": 195.084, "Au": 196.967, "Hg": 200.592, "Pb": 207.2, "U": 238.029,
}


def _chem_mass(formula):
    s = str(formula or "").strip()
    if not s:
        raise ValueError("Empty chemical formula")
    tokens = []
    pos = 0
    for m in re.finditer(r"([A-Z][a-z]?|\(|\)|\d+)", s):
        if m.start() != pos:
            bad = s[pos:m.start()].strip()
            if bad:
                raise ValueError(f"Invalid chemical token {bad!r} in {formula!r}")
        tokens.append(m.group(1))
        pos = m.end()
    if s[pos:].strip():
        raise ValueError(f"Invalid trailing token {s[pos:].strip()!r} in {formula!r}")
    stack = [collections.Counter()]
    i = 0
    while i < len(tokens):
        tk = tokens[i]
        if tk == "(":
            stack.append(collections.Counter())
            i += 1
        elif tk == ")":
            if len(stack) <= 1:
                raise ValueError(f"Unmatched ')' in {formula!r}")
            grp = stack.pop()
            mult = 1
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                mult = int(tokens[i + 1])
                i += 1
            for el, cnt in grp.items():
                stack[-1][el] += cnt * mult
            i += 1
        elif tk in _ATOMIC_MASS:
            cnt = 1
            if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                cnt = int(tokens[i + 1])
                i += 1
            if cnt > 0:
                stack[-1][tk] += cnt
            i += 1
        else:
            raise ValueError(f"Unknown chemical token {tk!r} in {formula!r}")
    if len(stack) != 1:
        raise ValueError(f"Unclosed '(' in {formula!r}")
    counts = {el: cnt for el, cnt in stack[0].items() if cnt > 0}
    total = sum(_ATOMIC_MASS[el] * cnt for el, cnt in counts.items())
    if total <= 0.0:
        raise ValueError(f"Zero total mass for formula {formula!r}")
    pct = {el: round(100.0 * _ATOMIC_MASS[el] * cnt / total, 2) for el, cnt in counts.items()}
    aw = {el: _ATOMIC_MASS[el] for el in counts}
    return {"formula": formula, "molar_mass_g_mol": round(total, 4), "atoms": counts, "atomic_weights": aw, "mass_pct": pct}


def _stats_check(data, test="summary", data2=None, conf=0.95):
    x_raw = np.asarray(data, dtype=np.float64)
    x = x_raw[np.isfinite(x_raw)]
    if x.size == 0:
        raise ValueError("stats_check requires at least one finite value in data")
    t = str(test or "summary").lower()
    if t in ("summary", "ci"):
        n = int(x.size)
        mu = float(np.mean(x))
        sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n > 1 else 0.0
        lo, hi = sp_stats.t.interval(conf, n - 1, loc=mu, scale=se) if n > 1 and se > 0 else (mu, mu)
        return {"n": n, "mean": round(mu, 6), "median": round(float(np.median(x)), 6), "std": round(sd, 6), "min": round(float(np.min(x)), 6), "max": round(float(np.max(x)), 6), f"ci_{int(conf*100)}": [round(float(lo), 6), round(float(hi), 6)]}
    if data2 is None:
        raise ValueError(f"stats_check test={t!r} requires data2")
    y_raw = np.asarray(data2, dtype=np.float64)
    if t == "ttest":
        y = y_raw[np.isfinite(y_raw)]
        if y.size == 0:
            raise ValueError("stats_check ttest requires finite values in data2")
        r = sp_stats.ttest_ind(x, y, equal_var=False)
        return {"t_stat": round(float(r.statistic), 6), "p_value": float(f"{r.pvalue:.6g}"), "mean_diff": round(float(np.mean(x) - np.mean(y)), 6)}
    if x_raw.shape != y_raw.shape:
        raise ValueError(f"stats_check {t} requires equal-length data and data2 ({x_raw.shape} vs {y_raw.shape})")
    pmask = np.isfinite(x_raw) & np.isfinite(y_raw)
    xp, yp = x_raw[pmask], y_raw[pmask]
    if xp.size < 2:
        raise ValueError(f"stats_check {t} requires at least 2 finite pairs")
    if t == "corr":
        pr = sp_stats.pearsonr(xp, yp)
        sr = sp_stats.spearmanr(xp, yp)
        return {"pearson_r": round(float(pr.statistic), 6), "pearson_p": float(f"{pr.pvalue:.6g}"), "spearman_rho": round(float(sr.statistic), 6), "spearman_p": float(f"{sr.pvalue:.6g}")}
    if t == "linreg":
        r = sp_stats.linregress(xp, yp)
        return {"slope": round(float(r.slope), 6), "intercept": round(float(r.intercept), 6), "r2": round(float(r.rvalue**2), 6), "p_value": float(f"{r.pvalue:.6g}")}
    if t == "chi2":
        r = sp_stats.chisquare(xp, f_exp=yp)
        return {"chi2": round(float(r.statistic), 6), "p_value": float(f"{r.pvalue:.6g}")}
    raise ValueError(f"Unknown stats_check test: {test!r}")


def _finance(op, rate=0.0, nper=0, pv=0.0, fv=0.0, pmt=0.0, cashflows=None, n_comp=1):
    op = str(op or "").lower()
    r = float(rate)
    if op == "compound":
        nc = float(n_comp)
        if nc <= 0.0:
            raise ValueError("n_comp must be > 0")
        return {"fv": round(float(pv) * (1.0 + r / nc) ** (nc * float(nper)), 6)}
    if op == "fv":
        if abs(r) < 1e-12:
            val = float(pv) + float(pmt) * float(nper)
        else:
            val = float(pv) * ((1 + r) ** nper) + float(pmt) * (((1 + r) ** nper - 1) / r)
        return {"fv": round(val, 6)}
    if op == "pv":
        if abs(r) < 1e-12:
            val = float(fv) + float(pmt) * float(nper)
        else:
            val = float(fv) / ((1 + r) ** nper) + float(pmt) * ((1 - (1 + r) ** (-nper)) / r)
        return {"pv": round(val, 6)}
    if op == "pmt":
        if float(nper) == 0.0:
            raise ValueError("nper must be non-zero for pmt")
        if abs(r) < 1e-12:
            val = float(pv) / float(nper)
        else:
            denom = (1 + r) ** nper - 1
            if abs(denom) < 1e-15:
                raise ValueError("degenerate pmt denominator")
            val = float(pv) * (r * (1 + r) ** nper) / denom
        return {"pmt": round(val, 6), "total_paid": round(val * float(nper), 6), "total_interest": round(val * float(nper) - float(pv), 6)}
    if op == "cagr":
        if float(pv) == 0.0 or float(nper) == 0.0:
            raise ValueError("pv and nper must be non-zero for cagr")
        ratio = float(fv) / float(pv)
        if ratio <= 0.0:
            raise ValueError("fv/pv must be > 0 for real cagr")
        return {"cagr": round(ratio ** (1.0 / float(nper)) - 1.0, 8)}
    if op == "npv":
        cfs = [float(c) for c in (cashflows or [])]
        return {"npv": round(sum(c / ((1 + r) ** t) for t, c in enumerate(cfs)), 6)}
    if op == "irr":
        cfs = [float(c) for c in (cashflows or [])]
        if len(cfs) < 2:
            raise ValueError("irr requires at least 2 cashflows")
        def _npv_fn(x):
            return sum(c / ((1.0 + x) ** t) for t, c in enumerate(cfs))
        lo_x, hi_x = -0.95, 10.0
        for cand_lo, cand_hi in ((-0.95, 5.0), (-0.99, 20.0), (-0.999, 100.0)):
            try:
                if _npv_fn(cand_lo) * _npv_fn(cand_hi) <= 0:
                    lo_x, hi_x = cand_lo, cand_hi
                    break
            except OverflowError:
                continue
        sol = opt.brentq(_npv_fn, lo_x, hi_x)
        return {"irr": round(float(sol), 8)}
    raise ValueError(f"Unknown finance op: {op!r}")


def _parse_bool_formula(expr):
    """Parse formal logic strings supporting ->, <->, ~, !, &, &&, |, ||, ^ (and Unicode ¬ ∧ ∨ → ↔ ⊕) into SymPy boolean AST."""
    if not isinstance(expr, str):
        return expr
    s = str(expr).strip()
    for a, b in (("↔", "<->"), ("<=>", "<->"), ("→", "->"), ("=>", "->"), ("¬", "~"), ("∧", "&"), ("∨", "|"), ("⊕", "^"), ("&&", "&"), ("||", "|"), ("!", "~")):
        s = s.replace(a, b)
    s = re.sub(r"\bNOT\b", "~", s, flags=re.IGNORECASE)
    s = re.sub(r"\bAND\b", "&", s, flags=re.IGNORECASE)
    s = re.sub(r"\bOR\b", "|", s, flags=re.IGNORECASE)
    s = re.sub(r"\bXOR\b", "^", s, flags=re.IGNORECASE)

    toks = []
    pos_s = 0
    for m in re.finditer(r"<->|->|[()~&|^]|[A-Za-z_][A-Za-z0-9_]*", s):
        gap = s[pos_s:m.start()].strip()
        if gap:
            raise ValueError(f"Unexpected token {gap!r} in boolean formula {expr!r}")
        toks.append(m.group(0))
        pos_s = m.end()
    if s[pos_s:].strip():
        raise ValueError(f"Unexpected trailing token {s[pos_s:].strip()!r} in boolean formula {expr!r}")
    pos = [0]

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take(expected=None):
        t = peek()
        if expected is not None and t != expected:
            raise ValueError(f"Expected {expected!r}, got {t!r}")
        pos[0] += 1
        return t

    def parse_iff():
        left = parse_imp()
        while peek() == "<->":
            take("<->")
            left = sp.Equivalent(left, parse_imp())
        return left

    def parse_imp():
        left = parse_or()
        if peek() == "->":
            take("->")
            return sp.Implies(left, parse_imp())
        return left

    def parse_or():
        left = parse_xor()
        while peek() == "|":
            take("|")
            left = sp.Or(left, parse_xor())
        return left

    def parse_xor():
        left = parse_and()
        while peek() == "^":
            take("^")
            left = sp.Xor(left, parse_and())
        return left

    def parse_and():
        left = parse_not()
        while peek() == "&":
            take("&")
            left = sp.And(left, parse_not())
        return left

    def parse_not():
        if peek() == "~":
            take("~")
            return sp.Not(parse_not())
        if peek() == "(":
            take("(")
            node = parse_iff()
            take(")")
            return node
        t = take()
        if t is None:
            raise ValueError("Unexpected end of boolean formula")
        if t.lower() == "true":
            return sp.true
        if t.lower() == "false":
            return sp.false
        return sp.Symbol(t)

    res = parse_iff()
    if pos[0] != len(toks):
        raise ValueError(f"Unexpected token {toks[pos[0]]!r} in boolean formula")
    return res


def _verify_logic(expr1, expr2=None):
    e1 = _parse_bool_formula(expr1)
    sat1 = sp.logic.inference.satisfiable(e1)
    taut1 = not sp.logic.inference.satisfiable(sp.Not(e1))
    out = {"expr1": str(e1), "satisfiable": bool(sat1), "tautology": bool(taut1), "contradiction": not bool(sat1)}
    if isinstance(sat1, dict):
        out["witness"] = {str(k): bool(v) for k, v in sat1.items()}
    if expr2 is not None:
        e2 = _parse_bool_formula(expr2)
        diff = sp.logic.inference.satisfiable(sp.Xor(e1, e2))
        out["equivalent"] = (diff is False)
        if isinstance(diff, dict):
            out["counterexample"] = {str(k): bool(v) for k, v in diff.items()}
    return out


def _make_base_env():
    return {
        "__builtins__": _SAFE_BUILTINS,
        # Core scientific modules
        "math": math, "cmath": cmath, "fractions": fractions, "Fraction": fractions.Fraction,
        "decimal": decimal, "Decimal": decimal.Decimal, "itertools": itertools,
        "functools": functools, "collections": collections, "re": re, "json": json,
        "statistics": statistics, "heapq": heapq, "bisect": bisect, "random": random,
        "np": np, "sp": sp, "scipy": scipy, "la": la, "opt": opt, "integrate": integrate,
        "stats": sp_stats, "mp": mp,
        # Live Web & Multi-Source Research tools (SSRF-safe, parallel, cited)
        "web_research": _web_research,
        "web_search": _web_search,
        "web_read": _web_read,
        "wiki": _wiki,
        "news_search": _news_search,
        "arxiv_search": _arxiv_search,
        "pubmed_search": _pubmed_search,
        "openalex_search": _openalex_search,
        "tech_search": _tech_search,
        "fast_search": _fast_search,
        # Fast Local Precision tools (<2ms, zero network)
        "now": _now,
        "unit_conv": _unit_conv,
        "const": _const,
        "chem_mass": _chem_mass,
        "stats_check": _stats_check,
        "finance": _finance,
        "verify_logic": _verify_logic,
        "book_search": _book_search,
        "book_topics": _book_topics,
        "book_stats": _book_stats,
        # Model-native symbolic/numeric/code/doc cognitive primitives
        "syms": _syms,
        "grad": _grad,
        "hess": _hess,
        "lap": _lap,
        "taylor": _taylor,
        "min_ex": _min_ex,
        "max_ex": _max_ex,
        "prove_eq": _prove_eq,
        "check_ineq": _check_ineq,
        "falsify": _falsify,
        "diff_geom": _diff_geom,
        "solve_ex": _solve_ex,
        "diff_ex": _diff_ex,
        "int_ex": _int_ex,
        "lim_ex": _lim_ex,
        "ser_ex": _ser_ex,
        "verify_code": _verify_code,
        "doc_info": _doc_info,
        "doc_grep": _doc_grep,
        "doc_slice": _doc_slice,
        "memo": _memo,
        "recall": _recall,
    }


_BASE_KEYS = set(_make_base_env().keys())
_ENV = _make_base_env()
_STEP = 0


class _KernelTimeout(BaseException):
    pass


def _alarm_handler(_signum, _frame):
    raise _KernelTimeout("Execution timed out")


signal.signal(signal.SIGALRM, _alarm_handler)


def _diagnose_error_hint(exc, code, env):
    msg = str(exc)
    if isinstance(exc, NameError):
        m = re.search(r"name '([A-Za-z_][A-Za-z0-9_]*)' is not defined", msg)
        if m:
            nm = m.group(1)
            # Check implicit multiplication like 'xy', 'xyz', 'ax' where parts exist in env
            if len(nm) >= 2:
                for split in range(1, len(nm)):
                    left, right = nm[:split], nm[split:]
                    if left in env and right in env:
                        return f"HINT: implicit multiplication not valid in Python; write '{left}*{right}' instead of '{nm}'"
                if all(ch in env for ch in nm):
                    return f"HINT: write explicit multiplication '{'*'.join(nm)}' instead of '{nm}'"
            if len(nm) == 1 and nm.isalpha():
                return f"HINT: declare symbol first: {nm} = syms('{nm}', real=True)"
    elif isinstance(exc, AttributeError):
        if "sympy" in msg and "'grad'" in msg:
            return "HINT: use preloaded grad(u, (x,y,z)) or diff_geom(u, (x,y,z))"
        if "sympy.logic" in msg and "'simplify'" in msg:
            return "HINT: use sp.simplify_logic(expr) or preloaded verify_logic('P -> Q', '~P | Q')"
    elif isinstance(exc, TypeError):
        if "'<'" in msg and "tuple" in msg and ("min(" in code or "max(" in code):
            return "HINT: Python min()/max() do not accept symbolic intervals; use min_ex(expr, t, lo, hi) or max_ex(expr, t, lo, hi)"
        if "@" in msg and "list" in msg:
            return "HINT: convert lists with np.array(...) before '@' or use sp.Matrix(...)"
    return ""


def _exec_code(code, timeout_s=6.0):
    global _STEP
    _STEP += 1
    buf = io.StringIO()
    old_out = sys.stdout
    t0 = time.perf_counter()
    val = None
    err = None
    try:
        tree = ast.parse(code, "<kernel>", "exec")
        auto_assign_names = []
        if tree.body and isinstance(tree.body[-1], ast.Assign):
            for tgt in tree.body[-1].targets:
                if isinstance(tgt, ast.Name):
                    auto_assign_names.append(tgt.id)
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            auto_assign_names.append(elt.id)
        elif tree.body and isinstance(tree.body[-1], ast.AnnAssign) and isinstance(tree.body[-1].target, ast.Name):
            auto_assign_names.append(tree.body[-1].target.id)

        sys.stdout = buf
        signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
        expr_vals = []
        # Execute statements in order, silently resolving redundant imports of preloaded globals
        # (e.g. `import web_search` or `from syms import syms`) AND capturing ALL top-level bare expression values!
        for node in tree.body:
            if isinstance(node, ast.Import):
                remaining = []
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in _PRELOADED_TOOL_NAMES and root in _ENV:
                        if alias.asname:
                            _ENV[alias.asname] = _ENV[root]
                    else:
                        remaining.append(alias)
                if remaining:
                    imp_node = ast.copy_location(ast.Import(names=remaining), node)
                    mod_node = ast.fix_missing_locations(ast.Module(body=[imp_node], type_ignores=[]))
                    exec(compile(mod_node, "<kernel>", "exec"), _ENV)
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".", 1)[0] in _PRELOADED_TOOL_NAMES:
                root = (node.module or "").split(".", 1)[0]
                for alias in node.names:
                    target_name = alias.asname or alias.name
                    src_key = alias.name if alias.name in _ENV else root
                    if src_key in _ENV:
                        _ENV[target_name] = _ENV[src_key]
            elif isinstance(node, ast.Expr):
                ev = eval(compile(ast.Expression(body=node.value), "<kernel>", "eval"), _ENV)
                if ev is not None:
                    expr_vals.append(ev)
            else:
                exec(compile(ast.Module(body=[node], type_ignores=[]), "<kernel>", "exec"), _ENV)
        if len(expr_vals) == 1:
            val = expr_vals[0]
        elif len(expr_vals) > 1:
            val = expr_vals
        elif auto_assign_names and not buf.getvalue().strip():
            if len(auto_assign_names) == 1:
                val = _ENV.get(auto_assign_names[0])
            else:
                val = {nm: _ENV.get(nm) for nm in auto_assign_names}
    except _KernelTimeout:
        err = f"TimeoutError: exceeded {timeout_s:.1f}s (simplify, bound loop, or vectorize)"
    except Exception as exc:
        tb = traceback.format_exc().strip().splitlines()
        tail = " | ".join(tb[-2:]) if len(tb) >= 2 else str(exc)
        hint = _diagnose_error_hint(exc, code, _ENV)
        err = f"{type(exc).__name__}: {exc} [{tail[:220]}]"
        if hint:
            err += f" | {hint}"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        sys.stdout = old_out

    dt_ms = (time.perf_counter() - t0) * 1000.0
    out_txt = buf.getvalue().strip()
    # Proactive model-ergonomic note if sp.expand(expr, N) was mistakenly used for Taylor series
    if err is None and re.search(r"expand\s*\([^;\n]*\*\*[^;\n]*,\s*\d+\s*\)", code):
        note = "NOTE: sp.expand(expr, n) does NOT compute Taylor series; use taylor(expr, x, 0, n)."
        out_txt = (out_txt + "\n" + note).strip()
    if len(out_txt) > 1200:
        out_txt = out_txt[:1200] + f"\n...(+{len(out_txt)-1200}c truncated)"
    val_txt = _compact_obj(val, 2100) if val is not None else ""
    user_vars = [k for k in _ENV.keys() if k not in _BASE_KEYS and not k.startswith("_")]
    return {
        "ok": err is None,
        "step": _STEP,
        "ms": round(dt_ms, 2),
        "out": out_txt,
        "val": val_txt,
        "err": err,
        "vars": user_vars[-14:],
    }


# Signal ready
_REAL_STDOUT.write(json.dumps({"ready": True}) + "\n")
_REAL_STDOUT.flush()

for _line in _REAL_STDIN:
    _line = _line.strip()
    if not _line:
        continue
    try:
        req = json.loads(_line)
    except Exception as exc:
        _REAL_STDOUT.write(json.dumps({"ok": False, "err": f"bad ipc json: {exc}"}) + "\n")
        _REAL_STDOUT.flush()
        continue

    cmd = req.get("cmd", "exec")
    if cmd == "quit":
        break
    elif cmd == "reset":
        _ENV = _make_base_env()
        _MEMO.clear()
        _WEB_CACHE.clear()
        _STEP = 0
        resp = {"ok": True, "reset": True}
    elif cmd == "set_doc":
        _DOC_TEXT = str(req.get("text") or "")
        _DOC_LINES = _DOC_TEXT.splitlines()
        resp = {"ok": True, "chars": len(_DOC_TEXT), "lines": len(_DOC_LINES)}
    else:
        if req.get("reset"):
            _ENV = _make_base_env()
            _MEMO.clear()
            _WEB_CACHE.clear()
            _STEP = 0
        resp = _exec_code(str(req.get("code") or ""), float(req.get("timeout_s", 6.0)))

    _REAL_STDOUT.write(json.dumps(resp, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()
'''


# =============================================================================
# 3. PERSISTENT WARM WORKER CONTROLLER (ZERO GPU OVERHEAD, ~2MS EXECUTION)
# =============================================================================

@dataclass
class KernelExecResult:
    ok: bool
    step: int
    ms: float
    out: str = ""
    val: str = ""
    err: Optional[str] = None
    vars: List[str] = field(default_factory=list)

    def to_model_text(self) -> str:
        """Ultra-compact machine-dense observation formatted specifically for LLM attention."""
        status = "OK" if self.ok else "ERR"
        lines = [f"[K#{self.step} {status} {self.ms:.1f}ms]"]
        if self.out:
            lines.append(f"out: {self.out}")
        if self.val:
            lines.append(f"val: {self.val}")
        if self.err:
            lines.append(f"err: {self.err}")
        if self.vars:
            lines.append(f"env: {','.join(self.vars)}")
        if len(lines) == 1:
            lines.append("val: (none)")
        text = "\n".join(lines)
        return text if len(text) <= 2400 else text[:2390] + "...[trunc]"


class PersistentCogKernel:
    """Manages a single warm Python+SymPy+NumPy+SciPy+Web worker process with hard timeout & auto-respawn."""

    def __init__(self, python_bin: Optional[str] = None, timeout_s: float = 14.0, book_json_path: Optional[Any] = None):
        self.python_bin = python_bin or sys.executable
        self.timeout_s = float(timeout_s)
        if book_json_path is not None:
            self.book_json_path = str(book_json_path)
        else:
            self.book_json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "knowledge_book", "book.json")
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._doc_text: str = ""
        self._step_fallback = 0

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["VECLIB_MAXIMUM_THREADS"] = "2"
        env["HYPER_BOOK_JSON"] = self.book_json_path
        self._proc = subprocess.Popen(
            [self.python_bin, "-u", "-c", _WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            env=env,
        )
        self._rx_buf = bytearray()
        # Wait up to 12s for initial SciPy/SymPy warm import and validate ready handshake
        line = self._readline_with_timeout(12.0)
        ready_ok = False
        if line:
            try:
                ready_ok = bool(json.loads(line).get("ready"))
            except Exception:
                ready_ok = False
        if not ready_ok:
            self._kill_locked()
            raise RuntimeError("HyperCog-M1 worker failed to start or handshake failed")
        if self._doc_text:
            self._send_locked({"cmd": "set_doc", "text": self._doc_text}, timeout_s=4.0)

    def _kill_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._rx_buf = bytearray()
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except Exception:
                pass
            for pipe in (proc.stdin, proc.stdout):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass

    def _readline_with_timeout(self, timeout_s: float) -> Optional[str]:
        if self._proc is None or self._proc.stdout is None:
            return None
        fd = self._proc.stdout.fileno()
        deadline = time.monotonic() + float(timeout_s)
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl >= 0:
                raw = bytes(self._rx_buf[: nl + 1])
                del self._rx_buf[: nl + 1]
                return raw.decode("utf-8", errors="replace")
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return None
            rlist, _, _ = select.select([fd], [], [], rem)
            if not rlist:
                return None
            chunk = os.read(fd, 65536)
            if not chunk:
                return None
            self._rx_buf.extend(chunk)

    def _send_locked(self, payload: Dict[str, Any], timeout_s: float) -> Optional[Dict[str, Any]]:
        self._start_locked()
        assert self._proc is not None and self._proc.stdin is not None
        wire = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            self._proc.stdin.write(wire)
            self._proc.stdin.flush()
        except Exception:
            self._kill_locked()
            self._start_locked()
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(wire)
            self._proc.stdin.flush()

        line = self._readline_with_timeout(timeout_s + 1.5)
        if not line:
            self._kill_locked()
            return None
        try:
            return json.loads(line)
        except Exception:
            self._kill_locked()
            return None

    def warm(self) -> float:
        t0 = time.perf_counter()
        with self._lock:
            self._start_locked()
        return (time.perf_counter() - t0) * 1000.0

    def warm_async(self) -> None:
        """Warm NumPy+SymPy+SciPy worker in background thread (0 ms added to Metal boot!)."""
        def _bg():
            try:
                self.warm()
            except Exception:
                pass
        threading.Thread(target=_bg, daemon=True).start()

    def set_document(self, text: str) -> None:
        with self._lock:
            self._doc_text = text or ""
            if self._proc is not None and self._proc.poll() is None:
                self._send_locked({"cmd": "set_doc", "text": self._doc_text}, timeout_s=4.0)

    def reset(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._send_locked({"cmd": "reset"}, timeout_s=4.0)

    def execute(self, code: str, reset: bool = False, timeout_s: Optional[float] = None) -> KernelExecResult:
        t_lim = float(timeout_s if timeout_s is not None else self.timeout_s)
        with self._lock:
            resp = self._send_locked(
                {"cmd": "exec", "code": code, "reset": bool(reset), "timeout_s": t_lim},
                timeout_s=t_lim,
            )
            if resp is None:
                self._step_fallback += 1
                # Auto-respawn warm worker for next call
                try:
                    self._start_locked()
                except Exception:
                    pass
                return KernelExecResult(
                    ok=False,
                    step=self._step_fallback,
                    ms=t_lim * 1000.0,
                    err=f"HardTimeout({t_lim:.1f}s): worker restarted cleanly (state cleared)",
                )
            self._step_fallback = int(resp.get("step", self._step_fallback + 1))
            return KernelExecResult(
                ok=bool(resp.get("ok", False)),
                step=self._step_fallback,
                ms=float(resp.get("ms", 0.0)),
                out=str(resp.get("out") or ""),
                val=str(resp.get("val") or ""),
                err=resp.get("err"),
                vars=list(resp.get("vars") or []),
            )

    def close(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._rx_buf = bytearray()
            if proc is not None:
                if proc.poll() is None:
                    try:
                        assert proc.stdin is not None
                        proc.stdin.write(b'{"cmd":"quit"}\n')
                        proc.stdin.flush()
                        proc.wait(timeout=1.5)
                    except Exception:
                        try:
                            proc.kill()
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass


# =============================================================================
# 4. MODEL-NATIVE MULTI-STEP COGNITIVE ORCHESTRATOR (LIVE KV CACHE REUSE!)
# =============================================================================

@dataclass
class CognitiveEvent:
    kind: str  # "thinking" | "text" | "kernel_call" | "kernel_result" | "step_done" | "done"
    delta: str = ""
    step: int = 0
    code: str = ""
    result: Optional[KernelExecResult] = None
    telemetry: Any = None
    kernel_calls: int = 0
    total_gen_tokens: int = 0
    total_kernel_ms: float = 0.0
    final_messages: Optional[List[Dict[str, Any]]] = None


def inject_cog_system_prompt(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prepend/merge the ultra-compact HyperCog-M1 protocol into the system message without duplicating."""
    out = [dict(m) for m in messages]
    if out and out[0].get("role") in ("system", "developer"):
        existing = str(out[0].get("content") or "")
        if "[HYPERCOG-M1" not in existing:
            out[0]["content"] = (existing.rstrip() + "\n\n" + COG_SYSTEM_PROMPT).strip()
        return out
    return [{"role": "system", "content": COG_SYSTEM_PROMPT}] + out


def stream_cognitive_chat(
    engine: Any,
    messages: List[Dict[str, Any]],
    kernel: PersistentCogKernel,
    max_tokens: int = 4096,
    max_steps: int = 8,
    temperature: float = 0.4,
    top_p: float = 0.95,
    rep_penalty: float = 1.04,
    reasoning_effort: str = "low",
    seed: Optional[int] = None,
    allow_eagle3: bool = True,
    allow_suffix: bool = True,
    force_m1_only: bool = False,
    context_mode: str = "paged",
    active_budget: int = 0,
    query_hint: Optional[str] = None,
    stops: Optional[List[str]] = None,
    speed_mode: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Generator[CognitiveEvent, None, None]:
    """Run Neutrino-2 in a native Thought <-> Kernel <-> Observation loop with ~99% Live KV Cache reuse!

    Important KV-cache invariant:
    - Each assistant turn appends exact `reasoning_content` + `tool_calls` matching chat_template.jinja.
    - Each tool result appends exact `role="tool", name="kernel", tool_call_id=...`.
    - Result: every kernel round-trip hits the live Metal KV cache and resumes in < 1 second!
    """
    work_msgs = inject_cog_system_prompt(messages)
    total_gen_tokens = 0
    total_kernel_ms = 0.0
    kernel_calls = 0
    last_telem = None
    seen_codes: Dict[str, int] = {}

    # Do NOT block step 1 with eager kernel.warm() — lazy worker boots on-demand in ~35ms with zero RAM bloat!

    # Reserve at least ~45% of max_tokens (min 640 tok) for the final verified written answer
    reserve_answer_toks = min(max_tokens // 2, max(640, int(max_tokens * 0.45)))

    emitted_final_text = False
    for step_idx in range(1, max_steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            break
        remaining = max_tokens - total_gen_tokens
        if remaining < 64:
            if kernel_calls >= 1 and not emitted_final_text:
                remaining = 192
            else:
                break

        # Guarantee clean synthesis WITHOUT busting the live Metal KV cache!
        # CRITICAL KV-CACHE INVARIANT: NEVER pass tools=None or change reasoning_effort on the
        # synthesis step — doing so mutates token 0..1071 (<|message_system|>tool_declare / effort)
        # and drops KV cache hit from ~98% to 0% (causing a 60+ second full re-prefill!).
        # Instead, keep tools=COG_TOOL_SPEC and reasoning_effort UNCHANGED, and append
        # `<|message_model|><|content_text|>` so:
        #   1) Prefix tokens 0..N-1 stay ~98-99% live KV cached (TTFT ~1s instead of 68s!), AND
        #   2) The model is structurally locked into final-answer text mode (no extra tool calls
        #      and no redundant <thinking> burning the remaining answer token budget!).
        must_synthesize = (step_idx >= max_steps) or (kernel_calls >= 1 and remaining <= reserve_answer_toks)
        allow_step_tools = not must_synthesize
        step_budget = remaining
        synth_opener = "<|message_model|><|content_text|>" if must_synthesize else None

        step_think: List[str] = []
        step_text: List[str] = []
        step_tool_calls: List[Dict[str, Any]] = []

        step_text_emitted = False
        held_prefix_chunks: List[str] = []
        _LEAK_PREFIX = '{"name":'

        for ch in engine.stream_chat(
            messages=work_msgs,
            max_tokens=step_budget,
            temperature=temperature,
            top_p=top_p,
            rep_penalty=rep_penalty,
            reasoning_effort=reasoning_effort,
            seed=seed,
            allow_eagle3=allow_eagle3,
            allow_suffix=allow_suffix,
            force_m1_only=force_m1_only,
            cancel_event=cancel_event,
            context_mode=context_mode,
            active_budget=active_budget,
            query_hint=query_hint,
            tools=COG_TOOL_SPEC,
            stops=stops,
            append_prompt_text=synth_opener,
            speed_mode=speed_mode,
        ):
            if ch.done:
                last_telem = ch.telemetry
                if last_telem is not None:
                    total_gen_tokens += int(getattr(last_telem, "last_gen_tokens", 0))
                yield CognitiveEvent(
                    kind="step_done",
                    step=step_idx,
                    telemetry=last_telem,
                    kernel_calls=kernel_calls,
                    total_gen_tokens=total_gen_tokens,
                    total_kernel_ms=total_kernel_ms,
                )
                break
            if ch.thinking_delta:
                step_think.append(ch.thinking_delta)
                yield CognitiveEvent(kind="thinking", delta=ch.thinking_delta, step=step_idx)
            if ch.text_delta:
                step_text.append(ch.text_delta)
                if not allow_step_tools or step_text_emitted:
                    emitted_final_text = True
                    yield CognitiveEvent(kind="text", delta=ch.text_delta, step=step_idx)
                else:
                    # Hold back leading whitespace / prefix ONLY while it could still be a leaked {"name":"kernel"...}
                    held_prefix_chunks.append(ch.text_delta)
                    joined_l = "".join(held_prefix_chunks).lstrip()
                    is_possible_leak = (
                        not joined_l
                        or _LEAK_PREFIX.startswith(joined_l)
                        or joined_l.startswith(_LEAK_PREFIX)
                    )
                    if not is_possible_leak:
                        step_text_emitted = True
                        emitted_final_text = True
                        yield CognitiveEvent(kind="text", delta="".join(held_prefix_chunks), step=step_idx)
                        held_prefix_chunks.clear()
            if ch.tool_call and allow_step_tools:
                step_tool_calls.append(ch.tool_call)

        full_think = "".join(step_think)
        full_text = "".join(step_text)

        # Fallback: if model emitted bare {"name":"kernel","args":{...}} in text during a tool-enabled step, parse it!
        leaked_looks_like_tool = (
            allow_step_tools
            and not step_tool_calls
            and (
                full_text.lstrip().startswith(_LEAK_PREFIX)
                or full_text.lstrip().startswith('{ "name":')
                or full_text.lstrip().startswith('{"name" :')
            )
        )
        if leaked_looks_like_tool:
            from hyper_neutrino.engine import parse_tool_payload as _parse_tp
            parsed_fb = _parse_tp(full_text.strip(), fallback_name="kernel")
            if parsed_fb is not None:
                fb_name, fb_args_str = parsed_fb
                try:
                    fb_args = json.loads(fb_args_str) if isinstance(fb_args_str, str) else {}
                except Exception:
                    fb_args = {}
                step_tool_calls.append({
                    "id": f"k_fb_{step_idx}",
                    "type": "function",
                    "function": {"name": fb_name, "arguments": fb_args},
                })
                full_text = ""
                held_prefix_chunks.clear()
            else:
                # Truncated or malformed leaked tool JSON — NEVER dump raw JSON garbage to the user or history!
                step_tool_calls.append({
                    "id": f"k_fb_{step_idx}",
                    "type": "function",
                    "function": {
                        "name": "kernel",
                        "arguments": {"_malformed_json": True, "_raw_preview": full_text.strip()[:220]},
                    },
                })
                full_text = ""
                held_prefix_chunks.clear()

        # If held text was NOT a kernel call (e.g. a legitimate JSON answer!), flush it cleanly!
        if held_prefix_chunks and not step_tool_calls:
            yield CognitiveEvent(kind="text", delta="".join(held_prefix_chunks), step=step_idx)
            held_prefix_chunks.clear()

        if not step_tool_calls or must_synthesize:
            # Final answer completed!
            asst_msg: Dict[str, Any] = {"role": "assistant", "content": full_text}
            if full_think:
                asst_msg["reasoning_content"] = full_think
            work_msgs.append(asst_msg)
            break

        # Build canonical assistant message preserving reasoning_content + parsed dict args for 100% KV cache hit!
        canon_tcs: List[Dict[str, Any]] = []
        exec_items: List[Tuple[str, str, Dict[str, Any]]] = []
        for idx, tc in enumerate(step_tool_calls):
            tc_id = tc.get("id") or f"k_{step_idx}_{idx}"
            fn = tc.get("function") or {}
            fn_name = str(fn.get("name") or "kernel")
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                except Exception:
                    parsed_args = {"code": raw_args}
            elif isinstance(raw_args, dict):
                parsed_args = dict(raw_args)
            else:
                parsed_args = {"code": str(raw_args)}
            canon_tcs.append({
                "id": tc_id,
                "type": "function",
                "function": {"name": fn_name, "arguments": parsed_args},
            })
            exec_items.append((tc_id, fn_name, parsed_args))

        asst_turn: Dict[str, Any] = {
            "role": "assistant",
            "content": full_text if full_text else "",
            "tool_calls": canon_tcs,
        }
        if full_think:
            asst_turn["reasoning_content"] = full_think
        work_msgs.append(asst_turn)

        # Preloaded tool names that models occasionally invoke directly as tool names instead of inside kernel(code=...)
        _DIRECT_WEB_FNS = {
            "web_search", "web_research", "wiki", "news_search", "web_read",
            "arxiv_search", "pubmed_search", "openalex_search", "tech_search",
            "book_search", "book_topics", "now", "unit_conv", "const", "chem_mass",
        }

        # Execute each kernel call in the persistent warm worker (~2ms!)
        for tc_id, fn_name, parsed_args in exec_items:
            malformed = bool(parsed_args.get("_malformed_json"))
            code = str(
                parsed_args.get("code")
                or parsed_args.get("raw")
                or parsed_args.get("python")
                or parsed_args.get("script")
                or parsed_args.get("command")
                or ""
            ).strip()
            do_reset = bool(parsed_args.get("reset", False))

            # Auto-recover when the model called a preloaded helper directly (e.g. web_search(query=...))
            if not malformed and not code:
                if fn_name in _DIRECT_WEB_FNS:
                    q_val = parsed_args.get("query") or parsed_args.get("q") or parsed_args.get("topic") or parsed_args.get("url")
                    kw_parts = []
                    for ak, av in parsed_args.items():
                        if ak in ("query", "q", "topic", "url") and q_val is not None:
                            continue
                        if ak in ("n", "lang", "deep", "recent", "top_k", "from_year"):
                            kw_parts.append(f"{ak}={av!r}")
                    if q_val is not None:
                        arg_list = ", ".join([repr(str(q_val))] + kw_parts)
                        code = f"{fn_name}({arg_list})"
                    elif fn_name in ("now", "book_topics"):
                        code = f"{fn_name}()"
                elif parsed_args.get("query") or parsed_args.get("q"):
                    qv = str(parsed_args.get("query") or parsed_args.get("q"))
                    lang_v = str(parsed_args.get("lang") or "pt")
                    code = f"web_research({qv!r}, n=3, lang={lang_v!r})"

            kernel_calls += 1
            yield CognitiveEvent(kind="kernel_call", step=kernel_calls, code=code)

            if malformed:
                kres = KernelExecResult(
                    ok=False,
                    step=kernel_calls,
                    ms=0.0,
                    err="MalformedToolJSON: tool call JSON was truncated or had invalid escapes. Keep code brief, avoid repetitive comments, or answer directly without tools.",
                )
            elif not code:
                kres = KernelExecResult(
                    ok=False,
                    step=kernel_calls,
                    ms=0.0,
                    err="EmptyCodeError: kernel() requires non-empty Python code in {'code': '...'} (e.g. web_search('...', lang='pt') or SymPy code).",
                )
            else:
                # Anti-duplicate loop guard
                norm_code = " ".join(code.split())
                seen_codes[norm_code] = seen_codes.get(norm_code, 0) + 1
                if seen_codes[norm_code] >= 3:
                    kres = KernelExecResult(
                        ok=False,
                        step=kernel_calls,
                        ms=0.0,
                        err="DuplicateCall: already ran identical code twice; proceed to conclusion or try a different test.",
                    )
                else:
                    kres = kernel.execute(code, reset=do_reset)
                    kres.step = kernel_calls
                    total_kernel_ms += kres.ms

            yield CognitiveEvent(kind="kernel_result", step=kernel_calls, code=code, result=kres)
            obs_text = kres.to_model_text()
            # If the next step will be the final synthesis step, append a terse model-native stop-tools cue
            next_rem = max_tokens - total_gen_tokens
            if (step_idx + 1 >= max_steps) or (next_rem <= reserve_answer_toks):
                obs_text += "\n[SYNTHESIS_NOW: Kernel phase complete. Do NOT call kernel again; output the complete verified final answer.]"
            work_msgs.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "name": fn_name,
                "content": obs_text,
            })

    yield CognitiveEvent(
        kind="done",
        telemetry=last_telem,
        kernel_calls=kernel_calls,
        total_gen_tokens=total_gen_tokens,
        total_kernel_ms=total_kernel_ms,
        final_messages=work_msgs,
    )
