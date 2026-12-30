"""OpenCode integration & launcher for HyperNeutrino-M1 (256K-1M+ HyperContext on Apple M1)."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .engine import parse_ctx_spec

DEFAULT_OPENCODE_CONFIG = Path.home() / ".config" / "opencode" / "opencode.json"
CACHE_DIR = Path.home() / ".cache" / "hyper_neutrino"


def find_opencode_bin() -> Optional[str]:
    """Locate the installed opencode binary."""
    found = shutil.which("opencode")
    if found:
        return found
    candidates = [
        Path.home() / ".local" / "bin" / "opencode",
        Path.home() / ".local" / "share" / "node-v24" / "bin" / "opencode",
        Path.home() / ".opencode" / "bin" / "opencode",
        Path("/opt/homebrew/bin/opencode"),
        Path("/usr/local/bin/opencode"),
    ]
    for c in candidates:
        if c.exists() and os.access(c, os.X_OK):
            return str(c)
    return None


def build_opencode_provider_config(
    host: str = "127.0.0.1",
    port: int = 8000,
    ctx_tokens: int = 262144,
    output_tokens: int = 8192,
) -> Dict[str, Any]:
    """Build an OpenCode V1/1.19+ compatible provider block for HyperNeutrino-M1."""
    ctx_k = ctx_tokens // 1024
    ctx_label = f"{ctx_tokens // (1024 * 1024)}M" if ctx_tokens >= 1048576 else f"{ctx_k}K"
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": f"HyperNeutrino-M1 (Apple M1 · {ctx_label} HyperContext)",
        "options": {
            "baseURL": f"http://{host}:{port}/v1",
            "apiKey": "hyper-neutrino-local",
            "timeout": False,
            "headerTimeout": False,
            "chunkTimeout": False,
        },
        "models": {
            "neutrino-2": {
                "name": f"Neutrino-2 26.4B · HyperContext {ctx_label} (Balanced)",
                "limit": {"context": int(ctx_tokens), "output": int(output_tokens)},
                "tool_call": True,
                "temperature": True,
                "reasoning": True,
                "interleaved": {"field": "reasoning_content"},
                "cost": {"input": 0, "output": 0},
                "variants": {
                    "none": {"reasoning_effort": "none"},
                    "minimal": {"reasoning_effort": "minimal"},
                    "low": {"reasoning_effort": "low"},
                    "medium": {"reasoning_effort": "medium"},
                    "high": {"reasoning_effort": "high"},
                },
            },
            "neutrino-2-fast": {
                "name": f"Neutrino-2 26.4B · HyperContext {ctx_label} (Instant Zero-Thinking)",
                "limit": {"context": int(ctx_tokens), "output": int(output_tokens)},
                "tool_call": True,
                "temperature": True,
                "reasoning": False,
                "cost": {"input": 0, "output": 0},
            },
            "neutrino-2-high": {
                "name": f"Neutrino-2 26.4B · HyperContext {ctx_label} (Deep Reasoning)",
                "limit": {"context": int(ctx_tokens), "output": int(output_tokens)},
                "tool_call": True,
                "temperature": True,
                "reasoning": True,
                "interleaved": {"field": "reasoning_content"},
                "cost": {"input": 0, "output": 0},
            },
            "neutrino-2-deep": {
                "name": f"Neutrino-2 26.4B · Deep Map-Reduce {ctx_label}",
                "limit": {"context": int(ctx_tokens), "output": int(output_tokens)},
                "tool_call": True,
                "temperature": True,
                "reasoning": True,
                "interleaved": {"field": "reasoning_content"},
                "cost": {"input": 0, "output": 0},
            },
        },
    }


def configure_opencode(
    host: str = "127.0.0.1",
    port: int = 8000,
    ctx_tokens: int = 262144,
    output_tokens: int = 8192,
    set_default_model: bool = True,
    config_path: Optional[Path] = None,
) -> Path:
    """Write/update OpenCode config with HyperNeutrino-M1 provider while preserving existing settings."""
    cfg_path = config_path or DEFAULT_OPENCODE_CONFIG
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    data: Dict[str, Any] = {}
    if cfg_path.exists():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}

    data.setdefault("$schema", "https://opencode.ai/config.json")
    # Clean any stale V2 'providers.hyper-neutrino' key if present
    if isinstance(data.get("providers"), dict):
        data["providers"].pop("hyper-neutrino", None)
        if not data["providers"]:
            data.pop("providers", None)

    provider_map = data.get("provider")
    if not isinstance(provider_map, dict):
        provider_map = {}
    provider_map["hyper-neutrino"] = build_opencode_provider_config(
        host=host, port=port, ctx_tokens=ctx_tokens, output_tokens=output_tokens
    )
    data["provider"] = provider_map

    if set_default_model or not data.get("model"):
        data["model"] = "hyper-neutrino/neutrino-2"
    if set_default_model or not data.get("small_model"):
        # Use zero-thinking preset for OpenCode background session titles & summaries (instant!)
        data["small_model"] = "hyper-neutrino/neutrino-2-fast"

    # Keep OpenCode's compaction aligned with giant 256K+ context (don't prematurely compact!)
    comp = data.get("compaction")
    if not isinstance(comp, dict):
        comp = {}
    comp.setdefault("auto", True)
    data["compaction"] = comp

    tmp = cfg_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(cfg_path)
    return cfg_path


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch_server_health(host: str, port: int, timeout_s: float = 2.0) -> Optional[Dict[str, Any]]:
    url = f"http://{host}:{port}/health"
    try:
        with _LOCAL_OPENER.open(url, timeout=timeout_s) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                if data.get("status") == "ok" and data.get("engine") == "HyperNeutrino-M1":
                    return data
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return None
    return None


def ensure_server_running(
    host: str = "127.0.0.1",
    port: int = 8000,
    ctx_spec: str = "256k",
    phys_ctx: str = "",
    active_ctx: str = "",
    kv_mode: str = "k3v2",
    kv_skip: str = "auto",
    effort: str = "low",
    temperature: float = 0.4,
    enable_eagle3: Optional[bool] = None,
    speed_mode: str = "ultra",
    enable_cog: bool = False,
    boot_timeout_s: float = 45.0,
) -> Tuple[Optional[subprocess.Popen], Dict[str, Any], Path]:
    """Ensure a HyperNeutrino-M1 API server is running on host:port; boot one if not."""
    log_path = CACHE_DIR / f"server_{port}.log"
    existing = fetch_server_health(host, port)
    if existing is not None:
        return None, existing, log_path

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    launcher = Path(__file__).resolve().parent / "hyper-neutrino"
    cmd = [
        str(launcher),
        "serve",
        "--host", host,
        "--port", str(port),
        "--ctx", str(ctx_spec),
        "--kv", kv_mode,
        "--kv-skip", kv_skip,
        "--effort", effort,
        "--temperature", str(temperature),
        "--speed-mode", str(speed_mode),
        "--no-open",
    ]
    if enable_cog:
        cmd.append("--cog")
    if phys_ctx:
        cmd += ["--phys-ctx", str(phys_ctx)]
    if active_ctx:
        cmd += ["--active-ctx", str(active_ctx)]
    if enable_eagle3 is True:
        cmd.append("--eagle3")
    elif enable_eagle3 is False:
        cmd.append("--no-eagle3")

    log_f = open(log_path, "ab")
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log_f.close()

    t0 = time.monotonic()
    while time.monotonic() - t0 < boot_timeout_s:
        if proc.poll() is not None:
            tail = ""
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            except Exception:
                pass
            raise RuntimeError(f"HyperNeutrino-M1 server exited early (rc={proc.returncode}). Log:\n{tail}")
        health = fetch_server_health(host, port, timeout_s=1.5)
        if health is not None:
            return proc, health, log_path
        time.sleep(0.4)

    raise TimeoutError(f"Timed out waiting for HyperNeutrino-M1 server on http://{host}:{port}/health (log: {log_path})")


def launch_opencode(
    host: str = "127.0.0.1",
    port: int = 8000,
    ctx_spec: str = "256k",
    phys_ctx: str = "",
    active_ctx: str = "",
    kv_mode: str = "k3v2",
    kv_skip: str = "auto",
    effort: str = "low",
    temperature: float = 0.4,
    enable_eagle3: Optional[bool] = None,
    speed_mode: str = "ultra",
    enable_cog: bool = False,
    setup_only: bool = False,
    start_server: bool = True,
    stop_on_exit: bool = False,
    workdir: Optional[str] = None,
    extra_args: Optional[List[str]] = None,
) -> int:
    ctx_tokens = parse_ctx_spec(ctx_spec, default=262144)
    opencode_bin = find_opencode_bin()
    if not opencode_bin and not setup_only:
        print(
            "[HyperNeutrino-M1] Erro: binário `opencode` não encontrado no PATH.\n"
            "  Instale via: npm install -g opencode-ai",
            file=sys.stderr,
        )
        return 1

    cfg_path = configure_opencode(
        host=host,
        port=port,
        ctx_tokens=ctx_tokens,
        output_tokens=8192,
        set_default_model=True,
    )

    if setup_only:
        print(f"[HyperNeutrino-M1] OpenCode configurado em: {cfg_path}")
        print(f"  Provider : hyper-neutrino -> http://{host}:{port}/v1")
        print(f"  Modelos  : hyper-neutrino/neutrino-2 ({ctx_tokens // 1024}K), neutrino-2-fast, neutrino-2-high, neutrino-2-deep")
        print(f"  Para rodar: ./hyper-neutrino opencode")
        return 0

    proc: Optional[subprocess.Popen] = None
    health: Optional[Dict[str, Any]] = None
    log_path = CACHE_DIR / f"server_{port}.log"

    if start_server:
        already = fetch_server_health(host, port)
        if already:
            health = already
            print(
                f"[HyperNeutrino-M1] Conectado ao motor ativo em http://{host}:{port}/v1 "
                f"(Virtual {health['max_seq'] // 1024}K · Phys KV {health['phys_max_seq'] // 1024}K · "
                f"RAM {health['phys_footprint_gb']:.2f} GB)",
                flush=True,
            )
        else:
            print(
                f"[HyperNeutrino-M1] Inicializando motor Metal 4 ({ctx_tokens // 1024}K HyperContext) em http://{host}:{port}/v1 ...",
                flush=True,
            )
            proc, health, log_path = ensure_server_running(
                host=host,
                port=port,
                ctx_spec=ctx_spec,
                phys_ctx=phys_ctx,
                active_ctx=active_ctx,
                kv_mode=kv_mode,
                kv_skip=kv_skip,
                effort=effort,
                temperature=temperature,
                enable_eagle3=enable_eagle3,
                speed_mode=speed_mode,
                enable_cog=enable_cog,
            )
            # Re-sync opencode config if server's actual context window differs
            actual_ctx = int(health.get("max_seq", ctx_tokens))
            if actual_ctx != ctx_tokens:
                configure_opencode(host=host, port=port, ctx_tokens=actual_ctx, output_tokens=8192)
            print(
                f"[HyperNeutrino-M1] Motor pronto em {health.get('init_time_s', 0):.1f}s | "
                f"Virtual {actual_ctx // 1024}K · Phys KV {health['phys_max_seq'] // 1024}K · "
                f"Phys RAM {health['phys_footprint_gb']:.2f} GB · GPU {health['gpu_allocated_gb']:.2f}/{health['gpu_budget_gb']:.2f} GB "
                f"(log: {log_path})",
                flush=True,
            )

    env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = f"{local_bin}{os.pathsep}{env.get('PATH', '')}"
    # Ensure loopback connections to local HyperNeutrino-M1 server bypass any HTTP proxy
    for k in ("NO_PROXY", "no_proxy"):
        cur = env.get(k, "")
        parts = [x.strip() for x in cur.split(",") if x.strip()]
        for lp in ("127.0.0.1", "localhost", host):
            if lp not in parts:
                parts.append(lp)
        env[k] = ",".join(parts)

    oc_cmd = [str(opencode_bin)] + list(extra_args or [])
    cwd = str(Path(workdir).expanduser().resolve()) if workdir else os.getcwd()

    try:
        res = subprocess.run(oc_cmd, cwd=cwd, env=env)
        return int(res.returncode)
    finally:
        if stop_on_exit and proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
