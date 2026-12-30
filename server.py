"""Ultra-lightweight OpenAI-compatible API Server & Studio UI host for HyperNeutrino-M1 (200K-1M+ HyperContext)."""
from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .engine import HyperNeutrinoM1, parse_ctx_spec
from .cog_kernel import PersistentCogKernel, stream_cognitive_chat

STUDIO_HTML_PATH = Path(__file__).resolve().parent / "studio.html"


def _read_exact(rfile, n: int) -> bytes:
    """Safely read exact Content-Length bytes even for multi-MB 200K-1M token JSON requests."""
    if n <= 0:
        return b""
    chunks: List[bytes] = []
    rem = n
    while rem > 0:
        chunk = rfile.read(min(rem, 1 << 20))
        if not chunk:
            break
        chunks.append(chunk)
        rem -= len(chunk)
    return b"".join(chunks)


def _read_body(headers, rfile) -> Optional[bytes]:
    """Read HTTP/1.1 request body supporting both Content-Length and Transfer-Encoding: chunked."""
    max_body = 64 * 1024 * 1024
    te = str(headers.get("Transfer-Encoding") or "").lower()
    if "chunked" in te:
        out: List[bytes] = []
        total = 0
        while True:
            line = rfile.readline(65536)
            if not line:
                break
            size_str = line.strip().split(b";", 1)[0]
            if not size_str:
                continue
            try:
                sz = int(size_str, 16)
            except ValueError:
                return None
            if sz < 0 or total + sz > max_body:
                return None
            if sz == 0:
                while True:
                    trailer = rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            chunk = _read_exact(rfile, sz)
            out.append(chunk)
            total += len(chunk)
            rfile.readline(65536)  # trailing CRLF
        return b"".join(out)
    try:
        clen = int(headers.get("Content-Length", "0") or 0)
    except (TypeError, ValueError):
        return None
    if clen < 0 or clen > max_body:
        return None
    return _read_exact(rfile, clen) if clen > 0 else b"{}"


def _append_to_last_user(messages: List[Dict[str, Any]], text: str) -> List[Dict[str, Any]]:
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str) or c is None:
                m["content"] = ((c or "") + "\n\n" + text).strip()
            elif isinstance(c, list):
                m["content"] = list(c) + [{"type": "text", "text": text}]
            return out
    out.append({"role": "user", "content": text})
    return out


def _convert_legacy_functions(body: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize legacy OpenAI `functions`/`function_call` fields to modern `tools`/`tool_choice`."""
    fns = body.get("functions")
    if not fns or body.get("tools"):
        return body
    out = dict(body)
    if isinstance(fns, list):
        out["tools"] = [{"type": "function", "function": f} for f in fns if isinstance(f, dict)]
    fc = body.get("function_call")
    if fc is not None and "tool_choice" not in body:
        if fc in ("none", "auto"):
            out["tool_choice"] = fc
        elif isinstance(fc, dict) and isinstance(fc.get("name"), str):
            out["tool_choice"] = {"type": "function", "function": {"name": fc["name"]}}
    return out


def _forced_tool_call_text(name: str) -> str:
    # encode_messages(..., tools=tools) ALREADY terminates with <|message_model|> (200001)!
    # Returning suffix without leading <|message_model|> avoids double <|message_model|><|message_model|>.
    return (
        f"{name}<|content_invoke_tool_json|>"
        + '{"name":' + json.dumps(name, ensure_ascii=False) + ',"args":'
    )


_MODEL_PRESETS = [
    ("neutrino-2",      "Neutrino-2 26.4B · HyperContext-M1 (Balanced Reasoning + Tools)"),
    ("neutrino-2-cog",  "Neutrino-2 26.4B · HyperCog-M1 (Persistent SymPy/NumPy/Verify Cognitive Kernel)"),
    ("neutrino-2-fast", "Neutrino-2 26.4B · HyperContext-M1 (Instant Zero-Thinking Tools & Edits)"),
    ("neutrino-2-high", "Neutrino-2 26.4B · HyperContext-M1 (Deep Reasoning Effort=High)"),
    ("neutrino-2-deep", "Neutrino-2 26.4B · HyperContext-M1 (Deep Map-Reduce Corpus Sweep)"),
]


class HyperServerState:
    def __init__(
        self,
        engine: HyperNeutrinoM1,
        default_effort: str = "low",
        default_temp: float = 0.6,
        hw_probe: Optional[Dict[str, Any]] = None,
        default_cog: bool = False,
    ):
        self.engine = engine
        self.default_effort = default_effort
        self.default_temp = default_temp
        self.default_cog = default_cog
        self.cog_kernel = PersistentCogKernel()
        if default_cog:
            self.cog_kernel.warm_async()
        self.start_time = time.time()
        self.req_lock = threading.Lock()
        self.cancel_lock = threading.Lock()
        self.active_cancel: Optional[threading.Event] = None
        self.hw_probe = hw_probe
        self.studio_html = STUDIO_HTML_PATH.read_bytes() if STUDIO_HTML_PATH.exists() else b"<h1>HyperNeutrino-M1</h1>"


def _make_handler(state: HyperServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if os.environ.get("HYPER_NO_LOG") != "1":
                sys.stderr.write(f"[HyperNeutrino-M1 HTTP] {self.address_string()} - {fmt % args}\n")

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _send_json(self, obj: Any, status: int = 200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self._cors()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                body = state.studio_html
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if path in ("/api/status", "/api/telemetry", "/health"):
                # Non-blocking cached telemetry while generation is active so /health NEVER stalls!
                telem = state.engine.telemetry_cached().to_dict()
                telem["status"] = "ok"
                telem["generating"] = state.req_lock.locked()
                telem["engine"] = "HyperNeutrino-M1"
                telem["model"] = "neutrino-2"
                telem["uptime_s"] = round(time.time() - state.start_time, 1)
                telem["default_effort"] = state.default_effort
                telem["default_temperature"] = state.default_temp
                telem["default_cog"] = bool(state.default_cog)
                telem["default_speed_mode"] = str(telem.get("speed_mode") or "ultra")
                if state.hw_probe:
                    telem["hardware_probe"] = state.hw_probe
                self._send_json(telem)
                return

            if path in ("/v1/models", "/models") or path.startswith("/v1/models/") or path.startswith("/models/"):
                telem = state.engine.telemetry_cached()
                models_list = [
                    {
                        "id": mid,
                        "object": "model",
                        "created": int(state.start_time),
                        "owned_by": "FermionResearch / HyperNeutrino-M1",
                        "description": mdesc,
                        "context_window": telem.max_seq,
                        "physical_kv_window": telem.phys_max_seq,
                        "max_output_tokens": max(2048, telem.phys_max_seq // 2),
                        "hyper_context": telem.virtual_ctx_enabled,
                        "capabilities": {"tool_call": True, "reasoning": True},
                    }
                    for mid, mdesc in _MODEL_PRESETS
                ]
                if path.startswith("/v1/models/") or path.startswith("/models/"):
                    want_id = path.rsplit("/", 1)[-1]
                    hit = next((m for m in models_list if m["id"] == want_id), None)
                    if hit:
                        self._send_json(hit)
                    else:
                        self._send_json({"error": {"message": f"Model not found: {want_id}", "type": "invalid_request_error"}}, status=404)
                    return
                self._send_json({"object": "list", "data": models_list})
                return

            self._send_json({"error": f"Not found: {path}"}, status=404)

        def do_POST(self):
            path = self.path.split("?", 1)[0]
            raw = _read_body(self.headers, self.rfile)
            if raw is None:
                self._send_json({"error": "Invalid Content-Length header"}, status=400)
                return
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
                return

            if path == "/api/reset":
                with state.cancel_lock:
                    if state.active_cancel:
                        state.active_cancel.set()
                with state.req_lock:
                    state.engine.reset_cache(clear_snapshots=bool(body.get("clear_snapshots", True)))
                    state.cog_kernel.reset()
                self._send_json({"ok": True})
                return

            if path == "/api/stop":
                with state.cancel_lock:
                    if state.active_cancel:
                        state.active_cancel.set()
                self._send_json({"ok": True})
                return

            if path == "/api/context/inspect":
                messages = body.get("messages")
                if not isinstance(messages, list) or not messages:
                    self._send_json({"error": "messages must be a non-empty list"}, status=400)
                    return
                effort = str(body.get("reasoning_effort") or state.default_effort)
                active_budget = int(body.get("active_budget") or 0)
                query_hint = body.get("query")
                tools = body.get("tools") or None
                prompt_ids, sys_len = state.engine.tokenizer.encode_messages(messages, reasoning_effort=effort, tools=tools)
                q_ids = state.engine.tokenizer.encode_text(str(query_hint)) if query_hint else None
                _, hits, telem = state.engine.plan_virtual_context(
                    prompt_ids, sys_prefix_len=sys_len, query_ids=q_ids, active_budget=active_budget
                )
                self._send_json({
                    "total_tokens": len(prompt_ids),
                    "active_tokens": telem.last_active_prompt_tokens,
                    "virtual_active": telem.last_virtual_active,
                    "compression_ratio": telem.last_ctx_compression,
                    "total_pages": telem.last_total_pages,
                    "selected_pages": [h.to_dict() for h in hits],
                    "index_ms": telem.last_ctx_index_ms,
                    "retrieve_ms": telem.last_ctx_retrieve_ms,
                    "ctx_ram_mb": telem.ctx_ram_mb,
                    "nvme_spilled": telem.ctx_nvme_spilled,
                })
                return

            if path in ("/v1/chat/completions", "/chat/completions"):
                self._handle_chat_completions(body)
                return

            self._send_json({"error": f"Not found: {path}"}, status=404)

        def _handle_chat_completions(self, body: Dict[str, Any]):
            body = _convert_legacy_functions(body)
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json({"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}}, status=400)
                return

            model_name = str(body.get("model") or "neutrino-2")
            model_low = model_name.lower()
            stream = bool(body.get("stream", False))
            stream_opts = body.get("stream_options") if isinstance(body.get("stream_options"), dict) else {}
            include_usage = bool(stream_opts.get("include_usage", False))

            telem_now = state.engine.telemetry_cached()
            def _num_float(key: str, default_val: float) -> float:
                raw_v = body.get(key)
                if raw_v is None:
                    return float(default_val)
                v = float(raw_v)
                if not (v == v):  # NaN check
                    return float(default_val)
                return v

            try:
                raw_max = body.get("max_tokens")
                if raw_max is None:
                    raw_max = body.get("max_completion_tokens")
                req_max = int(raw_max) if raw_max is not None else 4096
                max_tokens = max(1, min(req_max, max(512, telem_now.phys_max_seq - 512)))

                temperature = max(0.0, min(2.0, _num_float("temperature", state.default_temp)))
                top_p = max(0.01, min(1.0, _num_float("top_p", 0.95)))
                rep_penalty = max(0.5, min(2.5, _num_float("repetition_penalty", 1.0)))
                seed = body.get("seed")
                seed_int = int(seed) if seed is not None else None
            except (TypeError, ValueError) as exc:
                self._send_json({"error": {"message": f"Invalid numeric parameter: {exc}", "type": "invalid_request_error"}}, status=400)
                return

            # Effort resolution: request reasoning_effort / reasoningEffort / reasoning.effort > model preset > server default
            req_effort = body.get("reasoning_effort") or body.get("reasoningEffort")
            if req_effort is None and isinstance(body.get("reasoning"), dict):
                req_effort = body["reasoning"].get("effort")
            if req_effort is not None:
                effort = str(req_effort).strip().lower()
            elif model_low.endswith("-fast"):
                effort = "none"
            elif model_low.endswith("-high"):
                effort = "high"
            else:
                effort = state.default_effort

            enable_thinking = body.get("enable_thinking")
            if enable_thinking is None and isinstance(body.get("chat_template_kwargs"), dict):
                enable_thinking = body["chat_template_kwargs"].get("enable_thinking")
            if enable_thinking is False:
                effort = "none"

            # Stop strings
            raw_stop = body.get("stop")
            if isinstance(raw_stop, str):
                stops = [raw_stop] if raw_stop else []
            elif isinstance(raw_stop, list):
                stops = [str(x) for x in raw_stop if isinstance(x, str) and x]
            else:
                stops = []

            # OpenAI Tool Calling & tool_choice handling
            tools = body.get("tools") or None
            if tools is not None and not isinstance(tools, list):
                tools = None
            tool_choice = body.get("tool_choice")
            append_prompt_text: Optional[str] = None
            seed_parser_text: Optional[str] = None

            if tool_choice is not None and tools:
                names = [(t.get("function", t) or {}).get("name") for t in tools if isinstance(t, dict)]
                if tool_choice == "none":
                    tools = None
                elif tool_choice == "required":
                    messages = _append_to_last_user(messages, "(Answer by calling one of the provided tools.)")
                    if len(names) == 1 and names[0]:
                        forced = _forced_tool_call_text(names[0])
                        append_prompt_text = forced
                        seed_parser_text = "<|message_model|>" + forced
                        effort = "none"
                elif isinstance(tool_choice, dict):
                    want = (tool_choice.get("function") or {}).get("name")
                    if want and want in names:
                        tools = [t for t in tools if isinstance(t, dict) and (t.get("function", t) or {}).get("name") == want]
                        messages = _append_to_last_user(messages, f"(Answer by calling the {want} tool.)")
                        forced = _forced_tool_call_text(want)
                        append_prompt_text = forced
                        seed_parser_text = "<|message_model|>" + forced
                        effort = "none"

            # Structured JSON response_format support
            rf = body.get("response_format")
            if isinstance(rf, dict):
                rtype = rf.get("type")
                if rtype == "json_object":
                    messages = _append_to_last_user(messages, "(Reply with one valid JSON object and nothing else.)")
                elif rtype == "json_schema":
                    js = rf.get("json_schema") if isinstance(rf.get("json_schema"), dict) else {}
                    schema = js.get("schema", js)
                    messages = _append_to_last_user(
                        messages,
                        "(Reply with one valid JSON object and nothing else. It must match this JSON Schema: "
                        + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
                        + ")",
                    )

            spec_mode = str(body.get("spec_mode", "auto")).lower()
            allow_eagle3 = spec_mode in ("auto", "eagle3")
            allow_suffix = spec_mode in ("auto", "eagle3", "suffix")
            force_m1_only = (spec_mode == "m1")
            req_speed_mode = body.get("speed_mode")
            req_cog = body.get("enable_cog")
            use_cog = (
                (not tools) and (
                    (req_cog is True)
                    or model_low.endswith("-cog")
                    or (req_cog is None and state.default_cog)
                )
            )
            cog_steps = max(1, min(12, int(body.get("cog_steps") or 8)))

            default_ctx_mode = "deep" if model_low.endswith("-deep") else "paged"
            context_mode = str(body.get("context_mode", default_ctx_mode)).lower()
            if context_mode not in ("paged", "deep"):
                context_mode = "paged"
            active_budget = int(body.get("active_budget") or 0)
            query_hint = body.get("query_hint")

            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            def _make_usage(td: Dict[str, Any]) -> Dict[str, Any]:
                pt = int(td.get("last_prompt_tokens", 0))
                ct = int(td.get("last_gen_tokens", 0))
                cached = int(td.get("last_cached_tokens", 0))
                return {
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": pt + ct,
                    "prompt_tokens_details": {"cached_tokens": cached},
                    "active_prompt_tokens": int(td.get("last_active_prompt_tokens", pt)),
                    "virtual_context_active": bool(td.get("last_virtual_active", False)),
                }

            def _log_turn(td: Dict[str, Any], n_tc: int):
                if os.environ.get("HYPER_NO_LOG") == "1":
                    return
                vtag = (
                    f" HyperCtx={td['last_virtual_input_tokens']:,}->{td['last_active_prompt_tokens']:,}({td['last_ctx_compression']:.1f}x)"
                    if td.get("last_virtual_active")
                    else ""
                )
                sys.stderr.write(
                    f"[HyperNeutrino-M1] model={model_name} prompt={td['last_prompt_tokens']:,} "
                    f"cached={td['last_cached_tokens']:,} prefill={td['last_prefill_tok_s']:.1f}tok/s "
                    f"({td['last_prefill_path']}) decode={td['last_decode_tok_s']:.1f}tok/s "
                    f"({td['last_gen_tokens']}tok, tools={n_tc}){vtag} "
                    f"Phys={td['phys_footprint_gb']:.2f}GB GPU={td['gpu_allocated_gb']:.2f}/{td['gpu_budget_gb']:.2f}GB\n"
                )
                sys.stderr.flush()

            if not stream:
                with state.req_lock:
                    cancel_ev = threading.Event()
                    with state.cancel_lock:
                        state.active_cancel = cancel_ev
                    text_parts: List[str] = []
                    think_parts: List[str] = []
                    tool_calls: List[Dict[str, Any]] = []
                    cog_calls_count = 0
                    cog_total_ms = 0.0
                    cog_total_gen_tokens = 0
                    final_telem = None
                    stopped_by_str = False
                    try:
                        if use_cog:
                            for ev in stream_cognitive_chat(
                                engine=state.engine,
                                messages=messages,
                                kernel=state.cog_kernel,
                                max_tokens=max_tokens,
                                max_steps=cog_steps,
                                temperature=temperature,
                                top_p=top_p,
                                rep_penalty=rep_penalty,
                                reasoning_effort=effort,
                                allow_eagle3=allow_eagle3,
                                allow_suffix=allow_suffix,
                                context_mode=context_mode,
                                active_budget=active_budget,
                                speed_mode=req_speed_mode,
                                cancel_event=cancel_ev,
                            ):
                                if ev.kind == "done":
                                    final_telem = ev.telemetry
                                    cog_calls_count = ev.kernel_calls
                                    cog_total_ms = ev.total_kernel_ms
                                    cog_total_gen_tokens = ev.total_gen_tokens
                                    break
                                if ev.kind == "thinking":
                                    think_parts.append(ev.delta)
                                elif ev.kind == "kernel_call":
                                    think_parts.append(f"\n[HyperCog K#{ev.step}] >>> {ev.code}\n")
                                elif ev.kind == "kernel_result" and ev.result is not None:
                                    think_parts.append(ev.result.to_model_text() + "\n")
                                elif ev.kind == "text":
                                    text_parts.append(ev.delta)
                        else:
                            for ch in state.engine.stream_chat(
                                messages=messages,
                                max_tokens=max_tokens,
                                temperature=temperature,
                                top_p=top_p,
                                rep_penalty=rep_penalty,
                                reasoning_effort=effort,
                                seed=seed_int,
                                allow_eagle3=allow_eagle3,
                                allow_suffix=allow_suffix,
                                force_m1_only=force_m1_only,
                                cancel_event=cancel_ev,
                                context_mode=context_mode,
                                active_budget=active_budget,
                                query_hint=query_hint,
                                tools=tools,
                                stops=stops,
                                append_prompt_text=append_prompt_text,
                                seed_parser_text=seed_parser_text,
                                speed_mode=req_speed_mode,
                            ):
                                if ch.done:
                                    final_telem = ch.telemetry
                                    stopped_by_str = ch.stopped_by_stop_str
                                    break
                                if ch.thinking_delta:
                                    think_parts.append(ch.thinking_delta)
                                if ch.text_delta:
                                    text_parts.append(ch.text_delta)
                                if ch.tool_call:
                                    tc = ch.tool_call
                                    tool_calls.append({
                                        "id": tc["id"],
                                        "type": "function",
                                        "function": dict(tc["function"]),
                                    })
                    except Exception as exc:
                        self._send_json({"error": {"message": str(exc), "type": "server_error"}}, status=500)
                        return
                    finally:
                        with state.cancel_lock:
                            state.active_cancel = None

                content_str = "".join(text_parts)
                msg_obj: Dict[str, Any] = {
                    "role": "assistant",
                    "content": content_str if (content_str or not tool_calls) else None,
                }
                if think_parts:
                    msg_obj["reasoning_content"] = "".join(think_parts)
                if tool_calls:
                    msg_obj["tool_calls"] = tool_calls

                telem_d = final_telem.to_dict() if final_telem else state.engine.telemetry_cached().to_dict()
                if use_cog:
                    telem_d["cog_kernel_calls"] = cog_calls_count
                    telem_d["cog_kernel_ms"] = round(cog_total_ms, 2)
                    if cog_total_gen_tokens > 0:
                        telem_d["last_gen_tokens"] = cog_total_gen_tokens
                if tool_calls:
                    fr = "tool_calls"
                elif stopped_by_str:
                    fr = "stop"
                elif int(telem_d.get("last_gen_tokens", 0)) >= max_tokens:
                    fr = "length"
                else:
                    fr = "stop"
                _log_turn(telem_d, len(tool_calls))

                self._send_json({
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [{
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": fr,
                    }],
                    "usage": _make_usage(telem_d),
                    "hyper_telemetry": telem_d,
                })
                return

            # SSE streaming response (100% compatible with OpenCode / @ai-sdk/openai-compatible / OpenAI SDK)
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def send_sse(payload: Any):
                data = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(data)
                self.wfile.flush()

            with state.req_lock:
                cancel_ev = threading.Event()
                with state.cancel_lock:
                    state.active_cancel = cancel_ev
                try:
                    t_first: Optional[float] = None
                    n_toks = 0
                    n_tool_calls = 0
                    sent_role = False

                    if use_cog:
                        for ev in stream_cognitive_chat(
                            engine=state.engine,
                            messages=messages,
                            kernel=state.cog_kernel,
                            max_tokens=max_tokens,
                            max_steps=cog_steps,
                            temperature=temperature,
                            top_p=top_p,
                            rep_penalty=rep_penalty,
                            reasoning_effort=effort,
                            allow_eagle3=allow_eagle3,
                            allow_suffix=allow_suffix,
                            context_mode=context_mode,
                            active_budget=active_budget,
                            speed_mode=req_speed_mode,
                            cancel_event=cancel_ev,
                        ):
                            if ev.kind == "done":
                                telem_d = ev.telemetry.to_dict() if ev.telemetry else state.engine.telemetry_cached().to_dict()
                                telem_d["cog_kernel_calls"] = ev.kernel_calls
                                telem_d["cog_kernel_ms"] = round(ev.total_kernel_ms, 2)
                                telem_d["last_gen_tokens"] = ev.total_gen_tokens
                                cog_fr = "length" if ev.total_gen_tokens >= max_tokens else "stop"
                                _log_turn(telem_d, ev.kernel_calls)
                                send_sse({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": cog_fr}],
                                    "hyper_telemetry": telem_d,
                                })
                                if include_usage:
                                    send_sse({
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [],
                                        "usage": _make_usage(telem_d),
                                    })
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                                break
                            delta: Dict[str, Any] = {}
                            if not sent_role:
                                delta["role"] = "assistant"
                                sent_role = True
                            if ev.kind == "thinking":
                                n_toks += 1
                                delta["reasoning_content"] = ev.delta
                            elif ev.kind == "kernel_call":
                                delta["reasoning_content"] = f"\n[HyperCog K#{ev.step}] >>> {ev.code}\n"
                            elif ev.kind == "kernel_result" and ev.result is not None:
                                delta["reasoning_content"] = ev.result.to_model_text() + "\n"
                            elif ev.kind == "text":
                                n_toks += 1
                                delta["content"] = ev.delta
                            if len(delta) == 1 and "role" in delta:
                                continue
                            if t_first is None:
                                t_first = time.perf_counter()
                            live_tps = (n_toks - 1) / max(time.perf_counter() - t_first, 1e-4) if n_toks > 1 else 0.0
                            send_sse({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                "hyper_live": {
                                    "source": "cog" if ev.kind.startswith("kernel") else "hyper",
                                    "tokens": n_toks,
                                    "live_tok_s": round(live_tps, 1),
                                },
                            })
                    else:
                        for ch in state.engine.stream_chat(
                            messages=messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            rep_penalty=rep_penalty,
                            reasoning_effort=effort,
                            seed=seed_int,
                            allow_eagle3=allow_eagle3,
                            allow_suffix=allow_suffix,
                            force_m1_only=force_m1_only,
                            cancel_event=cancel_ev,
                            context_mode=context_mode,
                            active_budget=active_budget,
                            query_hint=query_hint,
                            tools=tools,
                            stops=stops,
                            append_prompt_text=append_prompt_text,
                            seed_parser_text=seed_parser_text,
                            speed_mode=req_speed_mode,
                        ):
                            if ch.done:
                                telem_d = ch.telemetry.to_dict() if ch.telemetry else state.engine.telemetry().to_dict()
                                if n_tool_calls > 0:
                                    fr = "tool_calls"
                                elif ch.stopped_by_stop_str:
                                    fr = "stop"
                                elif int(telem_d.get("last_gen_tokens", 0)) >= max_tokens:
                                    fr = "length"
                                else:
                                    fr = "stop"
                                _log_turn(telem_d, n_tool_calls)
                                send_sse({
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_name,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
                                    "hyper_telemetry": telem_d,
                                })
                                if include_usage:
                                    send_sse({
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": model_name,
                                        "choices": [],
                                        "usage": _make_usage(telem_d),
                                    })
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                                break

                            n_toks += 1
                            if t_first is None:
                                t_first = time.perf_counter()
                            live_tps = (n_toks - 1) / max(time.perf_counter() - t_first, 1e-4) if n_toks > 1 else 0.0

                            delta: Dict[str, Any] = {}
                            if not sent_role:
                                delta["role"] = "assistant"
                                sent_role = True
                            if ch.thinking_delta:
                                delta["reasoning_content"] = ch.thinking_delta
                            if ch.text_delta:
                                delta["content"] = ch.text_delta
                            if ch.tool_call:
                                n_tool_calls += 1
                                delta["tool_calls"] = [ch.tool_call]
                            if len(delta) == 1 and "role" in delta:
                                continue
                            send_sse({
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                "hyper_live": {
                                    "source": ch.source,
                                    "tokens": n_toks,
                                    "live_tok_s": round(live_tps, 1),
                                },
                            })
                except (BrokenPipeError, ConnectionResetError):
                    cancel_ev.set()
                finally:
                    with state.cancel_lock:
                        state.active_cancel = None

    return Handler


class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def run_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    max_seq: Union[int, str] = 262144,
    kv_mode: str = "k3v2",
    enable_eagle3: Optional[bool] = None,
    default_effort: str = "low",
    default_temp: float = 0.6,
    open_browser: bool = False,
    phys_max_seq: int = 0,
    active_ctx_budget: int = 0,
    kv_blk_skip: int = -1,
    enable_virtual_ctx: bool = True,
    speed_mode: str = "ultra",
    enable_cog: bool = False,
    warm_psos: bool = True,
) -> None:
    ctx_int = parse_ctx_spec(max_seq, default=262144)
    print(
        f"[HyperNeutrino-M1] Booting Apple M1 Super Engine v2 "
        f"(mode={speed_mode}, virtual_ctx={ctx_int // 1024}K, phys_ctx={'auto' if not phys_max_seq else phys_max_seq}, "
        f"kv={kv_mode}, eagle3={'auto' if enable_eagle3 is None else enable_eagle3})...",
        flush=True,
    )
    hw_probe_dict: Optional[Dict[str, Any]] = None
    try:
        hw_probe_dict = HyperNeutrinoM1.hardware_probe().to_dict()
    except Exception:
        hw_probe_dict = None
    engine = HyperNeutrinoM1(
        max_seq=ctx_int,
        kv_mode=kv_mode,
        prefill_chunk=256,
        enable_eagle3=enable_eagle3,
        warm_psos=warm_psos,
        surgical_madvise=True,
        quiet=False,
        phys_max_seq=phys_max_seq,
        active_ctx_budget=active_ctx_budget,
        kv_blk_skip=kv_blk_skip,
        enable_virtual_ctx=enable_virtual_ctx,
        speed_mode=speed_mode,
    )
    state = HyperServerState(engine, default_effort=default_effort, default_temp=default_temp, hw_probe=hw_probe_dict, default_cog=enable_cog)
    server = _ReuseThreadingHTTPServer((host, port), _make_handler(state))

    pid_file = Path.home() / ".cache" / "hyper_neutrino" / f"server_{port}.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(os.getpid()))

    def _shutdown(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    telem = engine.telemetry()
    url = f"http://{host}:{port}/"
    print(
        f"\n╭─ HyperNeutrino-M1 · Neutrino-2 (26.4B · HyperContext {telem.max_seq // 1024}K on Apple M1) ─╮\n"
        f"  ● READY        PID {os.getpid()}\n"
        f"  Studio UI    : {url}\n"
        f"  OpenAI API   : http://{host}:{port}/v1 (OpenCode ready: ./hyper-neutrino opencode)\n"
        f"  Context      : Virtual {telem.max_seq:,} tok ({telem.max_seq // 1024}K) · Physical GPU {telem.phys_max_seq:,} tok ({telem.phys_max_seq // 1024}K) · Active {telem.active_ctx_budget:,}\n"
        f"  Memory       : Phys {telem.phys_footprint_gb:.2f} GB | GPU {telem.gpu_allocated_gb:.2f}/{telem.gpu_budget_gb:.2f} GB | HyperCtx {telem.ctx_ram_mb:.1f} MB | Pressure: {telem.memory_pressure}\n"
        f"  Engines      : HyperPrefill={'Metal4 Chunked (70-82 tok/s)' if telem.chunked_prefill_ready else 'Tree-16'} | HyperContext-M1={'ON (256D Neural+2-Hop)' if telem.virtual_ctx_enabled else 'OFF'} | EAGLE-3={'M1-Adaptive' if telem.eagle3_loaded else 'Off'}\n"
        f"╰──────────────────────────────────────────────────────────────────────────────╯\n",
        flush=True,
    )

    if open_browser:
        import subprocess
        try:
            subprocess.Popen(["open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    try:
        server.serve_forever()
    finally:
        try:
            pid_file.unlink(missing_ok=True)
        except Exception:
            pass
        state.cog_kernel.close()
        engine.close()
