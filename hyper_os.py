#!/usr/bin/env python3
"""HyperNeutrino AI-OS: Dedicated Apple Silicon Focus Launcher & Full Engine Console.

Designed for 8 GB Apple Silicon Macs (M1/M2/M3/M4) running HyperNeutrino Super Engine v2:
- Audits live macOS RAM, Metal GPU headroom, compressed memory, and running GUI apps + helpers.
- Safely & gracefully closes heavy user apps/browsers/tabs (with reversible session restore!),
  clears stale engine instances, locks power/clocks with `caffeinate`, and verifies native build.
- Launches the complete engine stack (Super Engine v2 + HyperContext-M1 256K-1M + HyperCog-M1)
  in either a Zero-RAM Terminal AI Console (`tui`, ~15 MB overhead), OpenAI API (`api`),
  Web Studio (`studio`), or OpenCode (`opencode`).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

CACHE_DIR = Path.home() / ".cache" / "hyper_neutrino"
CLOSED_APPS_FILE = CACHE_DIR / "ai_os_closed_apps.json"

# Critical macOS processes & host terminals that MUST NEVER be terminated
PROTECTED_APPS: Set[str] = {
    "Finder",
    "Dock",
    "WindowServer",
    "loginwindow",
    "SystemUIServer",
    "ControlCenter",
    "NotificationCenter",
    "Spotlight",
    "CoreServicesUIAgent",
    "AirPlayUIAgent",
    "TextInputMenuAgent",
    "universalAccessAuthWarn",
    "SecurityAgent",
    "UserNotificationCenter",
    "Terminal",
    "iTerm2",
    "iTerm",
    "Warp",
    "Alacritty",
    "kitty",
    "Ghostty",
    "WezTerm",
    "Activity Monitor",
    "System Settings",
    "System Preferences",
    "HyperNeutrino AI",
}

# Known browsers whose tabs consume massive unified RAM / WebKit GPU memory
BROWSER_APPS: Set[str] = {
    "Google Chrome",
    "Google Chrome Canary",
    "Safari",
    "Safari Technology Preview",
    "Arc",
    "Brave Browser",
    "Firefox",
    "Microsoft Edge",
    "Opera",
    "Opera GX",
    "Vivaldi",
    "Chromium",
    "Zen Browser",
    "Orion",
}

# Apps that hold large RAM/Electron/WebView footprints on 8 GB Macs
HEAVY_USER_APPS: Set[str] = BROWSER_APPS | {
    "Slack",
    "Discord",
    "Spotify",
    "WhatsApp",
    "Telegram",
    "Signal",
    "zoom.us",
    "Microsoft Teams",
    "Microsoft Teams (work or school)",
    "Grok Bot",
    "ChatGPT",
    "Claude",
    "Notion",
    "Obsidian",
    "Figma",
    "Visual Studio Code",
    "Code",
    "Cursor",
    "Windsurf",
    "Xcode",
    "Simulator",
    "Docker Desktop",
    "Docker",
    "Postman",
    "Insomnia",
    "TablePlus",
    "DBeaver",
    "Photos",
    "Mail",
    "Music",
    "TV",
    "Podcasts",
    "News",
    "Books",
    "Notes",
    "Calendar",
    "Reminders",
    "Messages",
    "FaceTime",
    "Preview",
    "Pages",
    "Numbers",
    "Keynote",
    "Microsoft Word",
    "Microsoft Excel",
    "Microsoft PowerPoint",
    "Microsoft Outlook",
    "OneDrive",
    "Dropbox",
    "Google Drive",
    "Steam",
    "Blender",
    "OBS",
    "VLC",
    "IINA",
    "Canva",
    "Adobe Photoshop",
    "Adobe Illustrator",
    "Adobe Premiere Pro",
}

# AI IDE apps: kept open when running from inside Antigravity/Gemini unless --extreme is passed
IDE_AGENT_APPS: Set[str] = {
    "Gemini",
    "Antigravity",
}


# =============================================================================
# 1. ANSI UI HELPERS
# =============================================================================

C_RST = "\033[0m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_RED = "\033[31m"
C_MAGENTA = "\033[35m"


def banner() -> None:
    print(f"""{C_CYAN}{C_BOLD}
╔══════════════════════════════════════════════════════════════════════════════╗
║   ⚡ HYPERNEUTRINO AI-OS · DEDICATED APPLE SILICON SUPER ENGINE v3           ║
║   Metal 4 · Dual-Gear 48L · MoE-Spec · HyperContext-M1 (1M) · HyperCog-M1    ║
╚══════════════════════════════════════════════════════════════════════════════╝{C_RST}""")


# =============================================================================
# 2. MACOS MEMORY, THERMAL & PROCESS INSPECTOR
# =============================================================================

@dataclass
class MacMemInfo:
    total_gb: float = 8.0
    free_pct: int = 0
    free_gb: float = 0.0
    wired_gb: float = 0.0
    active_gb: float = 0.0
    inactive_gb: float = 0.0
    compressed_gb: float = 0.0
    file_cache_gb: float = 0.0
    thermal_ok: bool = True


@dataclass
class GuiAppInfo:
    name: str
    pid: int
    bundle_path: str
    total_rss_mb: float
    process_count: int
    is_browser: bool
    is_protected: bool
    is_ide_agent: bool
    recommended_close: bool


def get_mac_mem_info() -> MacMemInfo:
    info = MacMemInfo()
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=3).strip()
        info.total_gb = int(out) / (1024.0 ** 3)
    except Exception:
        pass

    try:
        out = subprocess.check_output(["memory_pressure", "-Q"], text=True, timeout=3)
        m = re.search(r"free percentage:\s*(\d+)%", out, re.IGNORECASE)
        if m:
            info.free_pct = int(m.group(1))
    except Exception:
        pass

    try:
        out = subprocess.check_output(["vm_stat"], text=True, timeout=3)
        ps = 16384
        pm = re.search(r"page size of (\d+) bytes", out)
        if pm:
            ps = int(pm.group(1))

        def _pages(label: str) -> float:
            m = re.search(rf"{re.escape(label)}:\s*(\d+)\.", out)
            return (int(m.group(1)) * ps) / (1024.0 ** 3) if m else 0.0

        info.free_gb = _pages("Pages free")
        info.wired_gb = _pages("Pages wired down")
        info.active_gb = _pages("Pages active")
        info.inactive_gb = _pages("Pages inactive")
        info.compressed_gb = _pages("Pages occupied by compressor")
        info.file_cache_gb = _pages("File-backed pages")
    except Exception:
        pass

    try:
        out = subprocess.check_output(["pmset", "-g", "therm"], text=True, timeout=3)
        info.thermal_ok = ("No thermal warning" in out) and ("No performance warning" in out)
    except Exception:
        pass

    return info


def _all_ps_rows() -> List[Tuple[int, float, str]]:
    """Return list of (pid, rss_mb, full_command) for all user processes."""
    rows: List[Tuple[int, float, str]] = []
    try:
        out = subprocess.check_output(["ps", "-axo", "pid=,rss=,comm="], text=True, timeout=4)
        for line in out.splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) < 3:
                continue
            try:
                pid = int(parts[0])
                rss_mb = int(parts[1]) / 1024.0
                comm = parts[2].strip()
                rows.append((pid, rss_mb, comm))
            except ValueError:
                continue
    except Exception:
        pass
    return rows


def _ancestor_pids() -> Set[int]:
    """Return current PID and all ancestor PIDs up to PID 1 so we NEVER kill our own host IDE/terminal."""
    anc: Set[int] = {os.getpid(), os.getppid()}
    try:
        out = subprocess.check_output(["ps", "-axo", "pid=,ppid="], text=True, timeout=4)
        pp_map: Dict[int, int] = {}
        for ln in out.splitlines():
            parts = ln.strip().split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                pp_map[int(parts[0])] = int(parts[1])
        cur = os.getpid()
        for _ in range(32):
            p = pp_map.get(cur, 0)
            if p <= 1 or p in anc:
                break
            anc.add(p)
            cur = p
    except Exception:
        pass
    return anc


def detect_host_terminal_app() -> Optional[str]:
    term_prog = os.environ.get("TERM_PROGRAM", "")
    mapping = {
        "Apple_Terminal": "Terminal",
        "iTerm.app": "iTerm2",
        "WarpTerminal": "Warp",
        "WezTerm": "WezTerm",
        "ghostty": "Ghostty",
        "vscode": "Visual Studio Code",
        "Cursor": "Cursor",
        "Windsurf": "Windsurf",
        "Zed": "Zed",
    }
    return mapping.get(term_prog)


def list_gui_apps(keep_apps: Set[str], close_ide: bool = False) -> List[GuiAppInfo]:
    """Enumerate foreground macOS GUI apps via native `lsappinfo list` (zero Automation permissions needed!)
    and aggregate real RSS across all Helper/Renderer child processes inside each `.app` bundle."""
    protected = set(PROTECTED_APPS) | keep_apps
    host_term = detect_host_terminal_app()
    if host_term:
        protected.add(host_term)
    anc_pids = _ancestor_pids()

    raw = ""
    try:
        raw = subprocess.check_output(["lsappinfo", "list"], text=True, stderr=subprocess.DEVNULL, timeout=6)
    except Exception:
        pass

    ps_rows = _all_ps_rows()
    apps: List[GuiAppInfo] = []
    seen_pids: Set[int] = set()

    # Split `lsappinfo list` into numbered app blocks: `12) "App Name" ASN:...`
    blocks = re.split(r"(?m)^\s*\d+\)\s+", raw)
    user_apps_prefix = str(Path.home() / "Applications") + "/"
    for blk in blocks[1:]:
        is_fg = ('type="Foreground"' in blk)
        is_ui = ('type="UIElement"' in blk)
        if not (is_fg or is_ui):
            continue
        m_name = re.match(r'"([^"]+)"', blk.strip())
        m_pid = re.search(r"\bpid\s*=\s*(\d+)", blk)
        m_bp = re.search(r'bundle path="([^"]+)"', blk)
        if not m_name or not m_pid:
            continue
        name = m_name.group(1).strip()
        pid = int(m_pid.group(1))
        bundle_path = m_bp.group(1).strip() if m_bp else ""
        # Skip nested helper bundles inside another app (e.g. Foo.app/Contents/Helpers/Bar.app)
        if ".app/" in bundle_path:
            continue
        # For menu-bar UIElements, ONLY include third-party user apps in /Applications or ~/Applications
        # (never touch macOS /System/Library or /System/Applications UIElements!)
        if not is_fg:
            if not (bundle_path.startswith("/Applications/") or bundle_path.startswith(user_apps_prefix)):
                continue
        if pid in seen_pids or not name:
            continue
        seen_pids.add(pid)

        # Canonical English app name from `.app` bundle basename (immune to macOS localization!)
        bundle_stem = Path(bundle_path).stem if bundle_path.endswith(".app") else name
        bundle_prefix = (bundle_path.rstrip("/") + "/") if bundle_path else f"/{name}.app/"

        tot_mb = 0.0
        cnt = 0
        for p_pid, p_mb, p_comm in ps_rows:
            if p_pid == pid or p_comm.startswith(bundle_prefix) or f"/{bundle_stem}.app/" in p_comm:
                tot_mb += p_mb
                cnt += 1
        # Attribute Safari's WebKit XPC renderers when Safari is open
        if bundle_stem == "Safari":
            for p_pid, p_mb, p_comm in ps_rows:
                if "WebKit.WebContent" in p_comm or "WebKit.GPU" in p_comm or "WebKit.Networking" in p_comm:
                    tot_mb += p_mb
                    cnt += 1

        is_core_sys = bundle_path.startswith("/System/Library/CoreServices/")
        is_host_anc = (pid in anc_pids)
        is_prot = is_core_sys or is_host_anc or (name in protected) or (bundle_stem in protected)
        is_ide = (name in IDE_AGENT_APPS) or (bundle_stem in IDE_AGENT_APPS)
        is_browser = (name in BROWSER_APPS) or (bundle_stem in BROWSER_APPS)
        is_known_heavy = (name in HEAVY_USER_APPS) or (bundle_stem in HEAVY_USER_APPS)
        # Recommend closing active heavy foreground apps (>= 5 MB RSS), foreground apps >= 250 MB,
        # OR known heavy Electron menu-bar UIElements (>= 40 MB RSS, e.g. Grok Bot with 12 helpers); never dormant 0 MB stubs!
        rec_close = (
            (not is_prot)
            and (close_ide or not is_ide)
            and (tot_mb >= 5.0)
            and ((is_fg and (is_known_heavy or is_browser or tot_mb >= 250.0)) or (is_known_heavy and tot_mb >= 40.0))
        )
        apps.append(
            GuiAppInfo(
                name=bundle_stem or name,
                pid=pid,
                bundle_path=bundle_path,
                total_rss_mb=round(tot_mb, 1),
                process_count=max(1, cnt),
                is_browser=is_browser,
                is_protected=is_prot,
                is_ide_agent=is_ide,
                recommended_close=rec_close,
            )
        )

    apps.sort(key=lambda a: a.total_rss_mb, reverse=True)
    return apps


def print_mem_card(title: str, m: MacMemInfo) -> None:
    pct_color = C_GREEN if m.free_pct >= 50 else (C_YELLOW if m.free_pct >= 25 else C_RED)
    therm_txt = f"{C_GREEN}OK (sem throttling){C_RST}" if m.thermal_ok else f"{C_RED}ALERTA TÉRMICO{C_RST}"
    print(
        f"  {C_BOLD}{title}{C_RST}\n"
        f"    RAM Livre OS : {pct_color}{C_BOLD}{m.free_pct}%{C_RST}  "
        f"(Wired: {m.wired_gb:.2f} GB · Compressor: {m.compressed_gb:.2f} GB · "
        f"File Cache: {m.file_cache_gb:.2f} GB · Total: {m.total_gb:.1f} GB)\n"
        f"    Térmica M1   : {therm_txt}"
    )


# =============================================================================
# 3. DEDICATED AI FOCUS OPTIMIZER (GRACEFUL + REVERSIBLE!)
# =============================================================================

def stop_stale_engine_processes(dry_run: bool = False) -> int:
    """Stop any previous HyperNeutrino / Fermion / run_enamed GPU processes to avoid dual 5.5 GB Metal OOM."""
    anc_pids = _ancestor_pids()
    killed = 0
    try:
        out = subprocess.check_output(["ps", "-axo", "pid=,comm=,args="], text=True, timeout=4)
    except Exception:
        return 0

    targets = (
        "hyper_neutrino/server.py",
        "hyper_neutrino/cli.py",
        "hyper_neutrino/scholar.py",
        "hyper_neutrino/goal_agent.py",
        "hyper_neutrino/run_enamed_live.py",
        "hyper_neutrino/verify_and_bench.py",
        "hyper_neutrino/bench_long_context.py",
        "fermion_n2",
    )
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        comm = Path(parts[1]).name.lower()
        cmd = parts[2]
        if pid in anc_pids:
            continue
        if not ("python" in comm or "fermion" in comm):
            continue
        if any(t in cmd for t in targets):
            if dry_run:
                print(f"    [dry-run] encerraria instância antiga da engine (PID {pid})")
                killed += 1
            else:
                try:
                    os.kill(pid, signal.SIGTERM)
                    killed += 1
                except (ProcessLookupError, PermissionError):
                    pass
    if killed and not dry_run:
        time.sleep(0.8)
    return killed


def quit_app_gracefully(app: GuiAppInfo, force: bool = False) -> bool:
    """Quit a macOS GUI app cleanly via AppleScript first, then graceful SIGTERM (works even without Automation perms)."""
    escaped = app.name.replace("\\", "\\\\").replace('"', '\\"')
    try:
        subprocess.run(
            ["osascript", "-e", f'tell application "{escaped}" to quit'],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
        )
    except Exception:
        pass

    def _alive() -> bool:
        try:
            os.kill(app.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    # Wait briefly for AppleEvent graceful quit
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if not _alive():
            return True
        time.sleep(0.2)

    # Graceful SIGTERM (standard clean shutdown on macOS, tears down Chrome/Electron helpers cleanly)
    try:
        os.kill(app.pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except Exception:
        pass

    deadline = time.time() + 2.5
    while time.time() < deadline:
        if not _alive():
            return True
        time.sleep(0.2)

    if force and _alive():
        try:
            os.kill(app.pid, signal.SIGKILL)
            time.sleep(0.3)
        except Exception:
            pass

    return not _alive()


def close_browser_tabs_or_apps(
    apps: List[GuiAppInfo],
    auto: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> List[str]:
    candidates = [a for a in apps if a.recommended_close]
    if not candidates:
        print(f"  {C_GREEN}✓ Nenhum app de usuário pesado aberto competindo com a GPU.{C_RST}")
        return []

    tot_mb = sum(a.total_rss_mb for a in candidates)
    print(f"\n  {C_YELLOW}{C_BOLD}Apps abertos consumindo RAM/GPU ({len(candidates)} apps · ~{tot_mb:.0f} MB RSS + compressor):{C_RST}")
    for a in candidates:
        tag = " [Navegador/Abas]" if a.is_browser else (" [Agente/IDE]" if a.is_ide_agent else "")
        print(f"    • {a.name:<26} {a.total_rss_mb:7.1f} MB  ({a.process_count} proc){C_DIM}{tag}{C_RST}")

    if dry_run:
        print(f"\n  {C_CYAN}[dry-run] Nenhum app foi fechado. No modo real, esses {len(candidates)} apps seriam fechados graciosamente.{C_RST}")
        return []

    if not auto:
        try:
            ans = input(
                f"\n  {C_BOLD}Fechar esses {len(candidates)} apps agora para dedicar RAM e CPU à IA? [S/n]: {C_RST}"
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans not in ("", "s", "sim", "y", "yes"):
            print(f"  {C_DIM}Mantendo apps atuais abertos.{C_RST}")
            return []

    closed: List[str] = []
    for a in candidates:
        sys.stdout.write(f"    Encerrando {a.name}...")
        sys.stdout.flush()
        ok = quit_app_gracefully(a, force=force)
        if ok:
            closed.append(a.name)
            sys.stdout.write(f" {C_GREEN}OK{C_RST}\n")
        else:
            sys.stdout.write(f" {C_YELLOW}ainda encerrando / aguardando confirmação{C_RST}\n")
        sys.stdout.flush()

    # Save list for 1-click restoration later!
    if closed:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "apps": closed,
        }
        CLOSED_APPS_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        # Give macOS VM a moment to reclaim pages & drain compressed swap
        time.sleep(1.5)
    return closed


def restore_closed_apps() -> int:
    if not CLOSED_APPS_FILE.exists():
        print(f"{C_YELLOW}Nenhum registro de apps fechados encontrado em {CLOSED_APPS_FILE}.{C_RST}")
        return 0
    data = json.loads(CLOSED_APPS_FILE.read_text(encoding="utf-8"))
    apps = data.get("apps", [])
    if not apps:
        print("Lista de restauração vazia.")
        return 0
    print(f"{C_CYAN}Restaurando {len(apps)} apps fechados em {data.get('timestamp', '?')}:{C_RST}")
    for name in apps:
        print(f"  • Reabrindo {name}...")
        subprocess.run(["open", "-a", name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def maybe_purge_disk_cache(enable_purge: bool, dry_run: bool = False) -> None:
    if not enable_purge:
        return
    if dry_run:
        print("  [dry-run] Executaria `sudo purge` para limpar buffers inativos de disco.")
        return
    print(f"  {C_CYAN}Limpando cache de disco do macOS (`sudo purge`)...{C_RST}")
    subprocess.run(["sudo", "purge"], check=False)
    time.sleep(0.8)


def ensure_native_dylib_built() -> None:
    dylib = ROOT / "native" / "build" / "libhyper_neutrino_m1.dylib"
    native_dir = ROOT / "native"
    need_build = not dylib.exists()
    if not need_build:
        d_mtime = dylib.stat().st_mtime
        for ext in ("*.h", "*.hpp", "*.cpp", "*.mm"):
            for src in native_dir.glob(ext):
                if src.stat().st_mtime > d_mtime:
                    need_build = True
                    break
            if need_build:
                break
    if need_build:
        print(f"  {C_CYAN}Compilando biblioteca nativa C++17 / Metal 4 (`libhyper_neutrino_m1.dylib`)...{C_RST}")
        subprocess.run(["make", "-C", str(native_dir), "-j4"], check=True)
        print(f"  {C_GREEN}✓ Biblioteca nativa compilada e atualizada.{C_RST}")


def start_caffeinate() -> Optional[subprocess.Popen]:
    """Prevent macOS idle sleep, display sleep, and clock throttling while AI-OS is active."""
    try:
        return subprocess.Popen(
            ["caffeinate", "-dimsu", "-w", str(os.getpid())],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None


def boost_process_priority() -> None:
    """Elevate scheduling priority slightly if permitted (harmless fallback if unprivileged)."""
    try:
        os.nice(-5)
    except PermissionError:
        pass
    except Exception:
        pass


# =============================================================================
# 4. ZERO-RAM DEDICATED AI-OS INTERACTIVE CONSOLE
# =============================================================================

def run_dedicated_tui(args: argparse.Namespace) -> int:
    import shlex
    from hyper_neutrino.engine import HyperNeutrinoM1, parse_ctx_spec
    from hyper_neutrino.cog_kernel import PersistentCogKernel, stream_cognitive_chat
    from hyper_neutrino.knowledge_book import KnowledgeBook, DEFAULT_BOOK_DIR

    ctx_int = parse_ctx_spec(args.ctx, default=262144)
    phys_int = parse_ctx_spec(args.phys_ctx, default=0) if args.phys_ctx else 0
    active_int = parse_ctx_spec(args.active_ctx, default=0) if args.active_ctx else 0

    speed_mode = args.speed_mode
    effort = args.effort
    temperature = args.temperature
    use_cog = args.cog
    show_thinking = args.show_thinking
    context_mode = "paged"
    max_tokens = args.max_tokens

    # Lazy on-demand HyperCog worker (zero boot delay & saves ~280 MB RAM on 8 GB M1 until a tool is actually called!)
    cog_kernel = PersistentCogKernel() if use_cog else None

    print(f"\n{C_CYAN}{C_BOLD}▶ Inicializando HyperNeutrino Super Engine v3 (Modo Dedicado)...{C_RST}")
    eng = HyperNeutrinoM1(
        max_seq=ctx_int,
        kv_mode=args.kv,
        enable_eagle3=not args.no_eagle3,
        warm_psos=True,
        quiet=False,
        phys_max_seq=phys_int,
        active_ctx_budget=active_int,
        kv_blk_skip=-1,
        enable_virtual_ctx=True,
        speed_mode=speed_mode,
    )

    def _print_help() -> None:
        print(f"""
{C_CYAN}{C_BOLD}Comandos do Console HyperNeutrino AI-OS:{C_RST}
  {C_BOLD}/speed ultra|balanced|lossless{C_RST}  Troca o perfil Metal 4 na hora (atual: {speed_mode})
  {C_BOLD}/effort none|minimal|low|medium|high{C_RST}  Ajusta raciocínio <thinking> (atual: {effort})
  {C_BOLD}/fast{C_RST}                           Modo instantâneo (ultra + effort=none + sem tools, resposta direta < 1s)
  {C_BOLD}/temp <valor>{C_RST}                   Ajusta temperatura, ex. /temp 0 (atual: {temperature})
  {C_BOLD}/max <tokens>{C_RST}                   Ajusta limite de saída (atual: {max_tokens})
  {C_BOLD}/cog on|off|reset{C_RST}               Liga/desliga/reseta HyperCog-M1 SymPy/NumPy (atual: {'ON' if use_cog else 'OFF'})
  {C_BOLD}/think on|off{C_RST}                   Exibe/oculta cadeia de pensamentos ao vivo (atual: {'ON' if show_thinking else 'OFF'})
  {C_BOLD}/web <consulta>{C_RST}                 Testa busca multi-fonte na internet direto no kernel
  {C_BOLD}/study <tema> [--cycles N] [--hours H]{C_RST} Inicia Estudo Curioso Autônomo (HyperScholar-M1) usando a GPU ativa!
  {C_BOLD}/goal "<objetivo>" [--dir ./pasta] [--preset fast|balanced|epic] [--turbo] [--keep-open]{C_RST} HyperGoal-M1 v2 Construtor Autônomo + Studio na GPU ativa!
  {C_BOLD}/book [search <termo>|compact|open]{C_RST} Consulta, compacta ou abre o Livro de Fatos Estudados (memória verificada)
  {C_BOLD}/load <arquivo>{C_RST}                 Carrega documento de até 1M tokens no HyperContext-M1
  {C_BOLD}/mode paged|deep{C_RST}                Modo de contexto longo (atual: {context_mode})
  {C_BOLD}/ctx{C_RST}                            Telemetria completa de RAM, GPU, KV e contexto virtual
  {C_BOLD}/clean{C_RST}                          Fecha apps pesados abertos novamente para liberar RAM
  {C_BOLD}/probe{C_RST}                          Micro-benchmark de banda DRAM (GB/s) e FP16 TFLOPS
  {C_BOLD}/reset{C_RST}                          Limpa histórico, cache KV e estado do HyperCog
  {C_BOLD}/restore{C_RST}                        Reabre os apps fechados no início da sessão
  {C_BOLD}/exit{C_RST}                           Desliga a engine liberando 100% da GPU
""")

    history: List[Dict[str, str]] = []
    mem_ready = get_mac_mem_info()
    print(
        f"\n{C_GREEN}{C_BOLD}✓ ENGINE PRONTA EM MODO DEDICADO!{C_RST} "
        f"Mode={C_BOLD}{speed_mode}{C_RST} · Effort={C_BOLD}{effort}{C_RST} · "
        f"Pensamento={C_BOLD}{'ON' if show_thinking else 'OFF'}{C_RST} · "
        f"HyperCog+Web={C_BOLD}{'ON' if use_cog else 'OFF'}{C_RST} · "
        f"VirtualCtx={ctx_int // 1024}K · RAM Livre Mac={mem_ready.free_pct}%\n"
        f"{C_DIM}Digite sua pergunta (pesquisa web, cálculos, ciência, código), /fast (resposta imediata) ou /help.{C_RST}\n"
    )

    try:
        while True:
            try:
                user_in = input(f"{C_CYAN}{C_BOLD}AI-OS > {C_RST}").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_in:
                continue
            if user_in in ("/exit", "/quit", "/q"):
                break
            if user_in in ("/help", "/?"):
                _print_help()
                continue
            if user_in == "/reset":
                history.clear()
                eng.reset_cache(clear_snapshots=True)
                if cog_kernel is not None:
                    cog_kernel.reset()
                print(f"  {C_GREEN}[Sessão, KV Cache e HyperCog limpos]{C_RST}\n")
                continue
            if user_in == "/ctx":
                t = eng.telemetry()
                m = get_mac_mem_info()
                print(
                    f"  {C_BOLD}HyperNeutrino Super Engine v3:{C_RST}\n"
                    f"    Modo / Effort : {speed_mode} / {effort} · Temp={temperature} · MaxTok={max_tokens} · HyperCog={'ON' if use_cog else 'OFF'}\n"
                    f"    Contexto      : Virtual {t.max_seq:,} tok · Phys KV {t.phys_max_seq:,} tok ({t.kv_mode}) · Active {active_int or t.active_ctx_budget:,} tok\n"
                    f"    Engine RAM/GPU: Phys {t.phys_footprint_gb:.2f} GB · GPU {t.gpu_allocated_gb:.2f}/{t.gpu_budget_gb:.2f} GB · HyperCtx {t.ctx_ram_mb:.1f} MB (NVMe={t.ctx_nvme_spilled})"
                )
                print_mem_card("macOS Memória Unificada:", m)
                print()
                continue
            if user_in == "/probe":
                hw = HyperNeutrinoM1.hardware_probe()
                print(
                    f"  Device: {hw.device_name} ({hw.gpu_cores} GPU · {hw.cpu_p_cores}P+{hw.cpu_e_cores}E) | "
                    f"DRAM: {hw.measured_mem_bw_gbps:.1f} GB/s | FP16: {hw.measured_fp16_tflops:.2f} TFLOPS\n"
                )
                continue
            if user_in == "/clean":
                apps_now = list_gui_apps(keep_apps=set(args.keep_set), close_ide=args.extreme)
                close_browser_tabs_or_apps(apps_now, auto=False, force=args.force, dry_run=False)
                print_mem_card("RAM após limpeza:", get_mac_mem_info())
                print()
                continue
            if user_in == "/restore":
                restore_closed_apps()
                print()
                continue
            if user_in.startswith("/speed "):
                v = user_in.split(None, 1)[1].strip().lower()
                if v in ("ultra", "balanced", "lossless"):
                    speed_mode = v
                    print(f"  {C_GREEN}[Modo de velocidade alterado para: {speed_mode}]{C_RST}\n")
                else:
                    print("  Use: /speed ultra | balanced | lossless\n")
                continue
            if user_in == "/fast":
                speed_mode = "ultra"
                effort = "none"
                use_cog = False
                print(f"  {C_GREEN}[Modo instantâneo ativo: speed=ultra · effort=none · HyperCog=OFF (resposta direta imediata! Use /cog on e /effort low para voltar ao modo pesquisa/raciocínio)]{C_RST}\n")
                continue
            if user_in.startswith("/effort "):
                v = user_in.split(None, 1)[1].strip().lower()
                if v in ("none", "minimal", "low", "medium", "high"):
                    effort = v
                    print(f"  {C_GREEN}[Esforço de raciocínio alterado para: {effort}]{C_RST}\n")
                else:
                    print("  Use: /effort none | minimal | low | medium | high\n")
                continue
            if user_in.startswith("/temp "):
                try:
                    temperature = max(0.0, min(2.0, float(user_in.split(None, 1)[1].strip())))
                    print(f"  {C_GREEN}[Temperatura alterada para: {temperature}]{C_RST}\n")
                except ValueError:
                    print("  Use: /temp 0.0\n")
                continue
            if user_in.startswith("/max "):
                try:
                    max_tokens = max(64, min(16384, int(user_in.split(None, 1)[1].strip())))
                    print(f"  {C_GREEN}[Max tokens alterado para: {max_tokens}]{C_RST}\n")
                except ValueError:
                    print("  Use: /max 2048\n")
                continue
            if user_in.startswith("/think "):
                v = user_in.split(None, 1)[1].strip().lower()
                show_thinking = v in ("on", "1", "true", "sim")
                print(f"  {C_GREEN}[Mostrar <thinking>: {'ON' if show_thinking else 'OFF'}]{C_RST}\n")
                continue
            if user_in.startswith("/mode "):
                v = user_in.split(None, 1)[1].strip().lower()
                if v in ("paged", "deep"):
                    context_mode = v
                    print(f"  {C_GREEN}[Context mode: {context_mode}]{C_RST}\n")
                else:
                    print("  Use: /mode paged | deep\n")
                continue
            if user_in.startswith("/cog"):
                parts = user_in.split()
                if len(parts) > 1 and parts[1].lower() in ("on", "1", "true"):
                    use_cog = True
                    if cog_kernel is None:
                        cog_kernel = PersistentCogKernel()
                    print(f"  {C_GREEN}[HyperCog-M1 ATIVADO]{C_RST}\n")
                elif len(parts) > 1 and parts[1].lower() in ("off", "0", "false"):
                    use_cog = False
                    print(f"  {C_YELLOW}[HyperCog-M1 DESATIVADO]{C_RST}\n")
                elif len(parts) > 1 and parts[1].lower() == "reset":
                    if cog_kernel is not None:
                        cog_kernel.reset()
                    print(f"  {C_GREEN}[Variáveis do HyperCog-M1 resetadas]{C_RST}\n")
                else:
                    print(f"  [HyperCog-M1: {'ON' if use_cog else 'OFF'}]\n")
                continue
            if user_in.startswith("/web "):
                q_web = user_in[5:].strip()
                if q_web:
                    if cog_kernel is None:
                        cog_kernel = PersistentCogKernel()
                    print(f"  {C_CYAN}🌐 Pesquisando multi-fonte: {q_web!r}...{C_RST}")
                    res = cog_kernel.execute(f"web_research({q_web!r}, n=3, lang='pt', deep=True)")
                    print(f"{C_DIM}{res.to_model_text()}{C_RST}\n")
                continue
            if user_in == "/book" or user_in.startswith("/book "):
                bk = KnowledgeBook()
                sub_b = user_in[5:].strip()
                if sub_b == "open":
                    if not bk.md_path.exists():
                        bk.save()
                    subprocess.run(["open", str(bk.md_path)], check=False)
                    print(f"  {C_GREEN}[Abrindo {bk.md_path}]{C_RST}\n")
                elif sub_b == "compact":
                    st = bk.compact_book()
                    print(f"  {C_GREEN}[Livro compactado: -{st['removed_meta']} meta-fatos · -{st['merged_dups']} duplicatas · {st['remaining_facts']} fatos]{C_RST}\n")
                elif sub_b.startswith("search "):
                    q_bk = sub_b[7:].strip()
                    hits = bk.search(q_bk, top_k=5, min_score=0.5, require_precision=False)
                    if not hits:
                        print(f"  {C_YELLOW}[Nenhum fato verificado no Livro para {q_bk!r}]{C_RST}\n")
                    else:
                        print(f"  {C_CYAN}{C_BOLD}📚 Livro de Fatos — {len(hits)} resultado(s) para {q_bk!r}:{C_RST}")
                        for sc, f in hits:
                            print(f"    • [{f.id} · {f.topic} · conf={f.confidence:.2f}] {C_BOLD}{f.title}{C_RST}: {f.claim[:200]}")
                        print()
                else:
                    summ = bk.topics_summary()
                    print(
                        f"  {C_CYAN}{C_BOLD}📚 Livro de Fatos Estudados (HyperScholar-M1):{C_RST}\n"
                        f"    Fatos verificados : {len(bk.facts)} · Mitos refutados: {len(bk.refuted)} · "
                        f"Perguntas abertas: {sum(1 for q in bk.open_questions if q.status == 'open')} · "
                        f"Ciclos: {bk.meta.get('total_study_cycles', 0)}\n"
                        f"    Arquivo Markdown  : {bk.md_path}"
                    )
                    for t_name, td in sorted(summ.items()):
                        print(f"      • {t_name}: {td['facts']} fatos · {td['experiments']} exp · {td['open_questions']} perguntas abertas")
                    print()
                continue
            if user_in.startswith("/study "):
                from hyper_neutrino.scholar import run_study_session
                raw_study = user_in[7:].strip()
                try:
                    toks = shlex.split(raw_study)
                except ValueError:
                    toks = raw_study.split()
                s_cycles = 0
                s_hours = 0.0
                topic_parts: List[str] = []
                idx_s = 0
                try:
                    while idx_s < len(toks):
                        tk = toks[idx_s]
                        if tk == "--cycles" and idx_s + 1 < len(toks):
                            s_cycles = int(toks[idx_s + 1])
                            idx_s += 2
                        elif tk == "--hours" and idx_s + 1 < len(toks):
                            s_hours = float(toks[idx_s + 1])
                            idx_s += 2
                        else:
                            topic_parts.append(tk)
                            idx_s += 1
                except ValueError as exc:
                    print(f"  {C_RED}[Argumento inválido em /study: {exc}]{C_RST}\n")
                    continue
                s_topic = " ".join(topic_parts).strip()
                if not s_topic:
                    print("  Uso: /study \"Seu Tema\" [--hours 8] [--cycles 5]\n")
                    continue
                if cog_kernel is None:
                    cog_kernel = PersistentCogKernel()
                run_study_session(
                    topic=s_topic,
                    hours=s_hours,
                    max_cycles=s_cycles,
                    speed_mode=speed_mode,
                    effort=effort,
                    no_eagle3=args.no_eagle3,
                    show_thinking=show_thinking,
                    existing_engine=eng,
                    existing_kernel=cog_kernel,
                )
                eng.reset_cache(clear_snapshots=False)
                print(f"  {C_GREEN}[Estudo concluído — pronto para conversar usando os novos fatos no Livro!]{C_RST}\n")
                continue
            if user_in.startswith("/goal "):
                from hyper_neutrino.goal_agent import PRESETS, run_goal_session
                raw_goal = user_in[6:].strip()
                try:
                    gtoks = shlex.split(raw_goal)
                except ValueError:
                    gtoks = raw_goal.split()
                g_dir = "./goal_project"
                g_dir_explicit = False
                g_preset = "balanced"
                g_iters = 0
                g_polish = -1
                g_port = 8765
                g_turbo = False
                g_keep = False
                g_resume = False
                g_web = False
                g_headless = True
                g_effort = ""
                g_parts: List[str] = []
                gi = 0
                try:
                    while gi < len(gtoks):
                        tk = gtoks[gi]
                        if tk == "--dir" and gi + 1 < len(gtoks):
                            g_dir = gtoks[gi + 1]
                            g_dir_explicit = True
                            gi += 2
                        elif tk == "--preset" and gi + 1 < len(gtoks):
                            if gtoks[gi + 1] not in PRESETS:
                                raise ValueError(f"preset inválido: {gtoks[gi + 1]!r} (use fast|balanced|epic)")
                            g_preset = gtoks[gi + 1]
                            gi += 2
                        elif tk in ("--iters", "--max-iters") and gi + 1 < len(gtoks):
                            g_iters = int(gtoks[gi + 1])
                            gi += 2
                        elif tk == "--polish" and gi + 1 < len(gtoks):
                            g_polish = int(gtoks[gi + 1])
                            gi += 2
                        elif tk == "--port" and gi + 1 < len(gtoks):
                            g_port = int(gtoks[gi + 1])
                            gi += 2
                        elif tk == "--effort" and gi + 1 < len(gtoks):
                            if gtoks[gi + 1] not in ("auto", "none", "minimal", "low", "medium", "high"):
                                raise ValueError(f"effort inválido: {gtoks[gi + 1]!r}")
                            g_effort = gtoks[gi + 1]
                            gi += 2
                        elif tk == "--turbo":
                            g_turbo = True
                            gi += 1
                        elif tk == "--keep-open":
                            g_keep = True
                            gi += 1
                        elif tk == "--resume":
                            g_resume = True
                            gi += 1
                        elif tk == "--allow-web":
                            g_web = True
                            gi += 1
                        elif tk == "--no-headless":
                            g_headless = False
                            gi += 1
                        else:
                            g_parts.append(tk)
                            gi += 1
                except ValueError as exc:
                    print(f"  {C_RED}[Argumento inválido em /goal: {exc}]{C_RST}\n")
                    continue
                g_text = " ".join(g_parts).strip()
                if not g_text:
                    print('  Uso: /goal "Seu objetivo completo" [--dir ./meu_projeto] [--preset fast|balanced|epic] [--iters N] [--polish N] [--turbo] [--keep-open] [--resume]\n')
                    continue
                # Avoid silently hijacking an unrelated existing project in default ./goal_project!
                ws_cand = Path(g_dir)
                if not g_dir_explicit and not g_resume and ws_cand.exists():
                    st_f = ws_cand / ".hypergoal" / "state.json"
                    has_prev_files = any(p.name != ".hypergoal" for p in ws_cand.iterdir())
                    prev_goal = ""
                    if st_f.exists():
                        try:
                            prev_goal = str(json.loads(st_f.read_text(encoding="utf-8")).get("goal") or "")
                        except Exception:
                            prev_goal = ""
                    if has_prev_files and prev_goal != g_text:
                        slug = re.sub(r"[^a-z0-9]+", "_", g_text.lower()).strip("_")[:28] or "novo"
                        g_dir = f"./goal_projects/{slug}_{time.strftime('%H%M%S')}"
                        print(
                            f"  {C_YELLOW}📁 ./goal_project já contém outro projeto — criando pasta limpa: {g_dir} "
                            f"(use --resume para continuar o anterior).{C_RST}"
                        )
                gp = PRESETS[g_preset]
                run_goal_session(
                    goal=g_text,
                    workspace_dir=Path(g_dir),
                    max_iters=g_iters if g_iters > 0 else gp["max_iters"],
                    polish_passes=g_polish if g_polish >= 0 else gp["polish_passes"],
                    max_tokens_iter=gp["max_tokens_iter"],
                    max_steps_iter=gp["max_steps_iter"],
                    port=g_port,
                    open_browser=True,
                    speed_mode=speed_mode,
                    effort=g_effort or gp["effort"],
                    turbo=g_turbo,
                    allow_web=g_web,
                    enable_headless=g_headless,
                    resume=g_resume,
                    no_eagle3=args.no_eagle3,
                    show_thinking=show_thinking,
                    keep_studio_open=g_keep,
                    existing_engine=eng,
                )
                eng.reset_cache(clear_snapshots=False)
                # Flush any buffered terminal bytes (e.g. from Ctrl+C inside /goal) so prompt never duplicates
                try:
                    import termios
                    if sys.stdin.isatty():
                        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
                except Exception:
                    pass
                print(f"  {C_GREEN}[HyperGoal-M1 v2 concluído na pasta {g_dir}!]{C_RST}\n", flush=True)
                continue
            if user_in.startswith("/load "):
                fp = Path(user_in[6:].strip()).expanduser()
                if not fp.exists() or not fp.is_file():
                    print(f"  {C_RED}[Arquivo inválido ou não encontrado: {fp}]{C_RST}\n")
                    continue
                txt = fp.read_text(encoding="utf-8", errors="replace")
                if cog_kernel is not None:
                    cog_kernel.set_document(txt)
                n_toks = len(eng.tokenizer.encode_text(txt))
                history.append({"role": "user", "content": f"=== Documento anexado: {fp.name} ({n_toks:,} tokens) ===\n{txt}"})
                history.append({"role": "assistant", "content": f"Documento '{fp.name}' ({n_toks:,} tokens) indexado no HyperContext-M1."})
                print(f"  {C_GREEN}[Indexado '{fp.name}': {n_toks:,} tokens no HyperContext-M1]{C_RST}\n")
                continue

            # Auto-recall verified facts ephemerally for this turn WITHOUT bloating persistent history!
            turn_content = user_in
            if (DEFAULT_BOOK_DIR / "book.json").exists():
                try:
                    bk_now = KnowledgeBook()
                    n_hits, bk_card = bk_now.format_recall_with_count(user_in)
                    if n_hits > 0 and bk_card:
                        print(f"{C_DIM}  📚 [Livro de Fatos: {n_hits} fato(s) verificado(s) carregado(s) na memória]{C_RST}")
                        turn_content = f"{bk_card}\n\n{user_in}"
                except Exception:
                    pass

            # Regular prompt execution (ephemeral recall injected only in turn_msgs, raw user_in saved in history)
            turn_msgs = list(history) + [{"role": "user", "content": turn_content}]
            reply: List[str] = []
            telem = None
            in_think = False
            turn_interrupted = False
            sys.stdout.write(f"{C_GREEN}{C_BOLD}Neutrino-2 > {C_RST}")
            sys.stdout.flush()

            rep_pen = 1.0 if temperature <= 1e-5 else 1.04
            turn_cancel = threading.Event()
            try:
                if use_cog:
                    if cog_kernel is None:
                        cog_kernel = PersistentCogKernel()
                    for ev in stream_cognitive_chat(
                        engine=eng,
                        messages=turn_msgs,
                        kernel=cog_kernel,
                        max_tokens=max_tokens,
                        max_steps=8,
                        temperature=temperature,
                        top_p=0.95,
                        rep_penalty=rep_pen,
                        reasoning_effort=effort,
                        allow_eagle3=not args.no_eagle3,
                        allow_suffix=True,
                        context_mode=context_mode,
                        active_budget=active_int,
                        speed_mode=speed_mode,
                        cancel_event=turn_cancel,
                    ):
                        if ev.kind == "done":
                            telem = ev.telemetry
                            break
                        if ev.kind == "thinking" and show_thinking:
                            if not in_think:
                                sys.stdout.write(f"\n{C_DIM}── 🧠 Pensamento (Passo {ev.step}) ──\n")
                                in_think = True
                            sys.stdout.write(ev.delta)
                            sys.stdout.flush()
                        elif ev.kind == "kernel_call":
                            if in_think:
                                sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
                                in_think = False
                            icon = "🌐" if any(k in ev.code for k in ("web_", "wiki(", "news_", "arxiv_", "pubmed_", "openalex_", "tech_")) else "⚙️"
                            preview = "\n".join("  | " + ln for ln in ev.code.splitlines()[:12])
                            sys.stdout.write(f"\n{C_CYAN}{icon} [HyperCog K#{ev.step}]{C_RST}\n{preview}\n")
                            sys.stdout.flush()
                        elif ev.kind == "kernel_result" and ev.result is not None:
                            col = C_GREEN if ev.result.ok else C_RED
                            sys.stdout.write(f"{col}{ev.result.to_model_text()}{C_RST}\n")
                            sys.stdout.flush()
                        elif ev.kind == "step_done" and ev.telemetry is not None:
                            if in_think:
                                sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
                                in_think = False
                            t = ev.telemetry
                            hit_pct = 100.0 * t.last_cached_tokens / max(1, t.last_active_prompt_tokens)
                            sys.stdout.write(
                                f"\n{C_DIM}  [Passo {ev.step} · KV {t.last_cached_tokens}/{t.last_active_prompt_tokens} ({hit_pct:.0f}%) · "
                                f"TTFT {t.last_ttft_ms:.0f}ms · dec {t.last_decode_tok_s:.1f} tok/s ({t.last_gen_tokens} tok) · "
                                f"Phys {t.phys_footprint_gb:.2f}GB]{C_RST}\n"
                            )
                            sys.stdout.flush()
                        elif ev.kind == "text":
                            if in_think:
                                sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
                                in_think = False
                            reply.append(ev.delta)
                            sys.stdout.write(ev.delta)
                            sys.stdout.flush()
                else:
                    for ch in eng.stream_chat(
                        messages=turn_msgs,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_p=0.95,
                        rep_penalty=rep_pen,
                        reasoning_effort=effort,
                        allow_eagle3=not args.no_eagle3,
                        allow_suffix=True,
                        context_mode=context_mode,
                        active_budget=active_int,
                        speed_mode=speed_mode,
                        cancel_event=turn_cancel,
                    ):
                        if ch.done:
                            telem = ch.telemetry
                            break
                        if ch.thinking_delta and show_thinking:
                            if not in_think:
                                sys.stdout.write(f"\n{C_DIM}── 🧠 Pensamento ──\n")
                                in_think = True
                            sys.stdout.write(ch.thinking_delta)
                            sys.stdout.flush()
                        if ch.text_delta:
                            if in_think:
                                sys.stdout.write(f"\n── Fim do Pensamento ──{C_RST}\n")
                                in_think = False
                            reply.append(ch.text_delta)
                            sys.stdout.write(ch.text_delta)
                            sys.stdout.flush()
            except KeyboardInterrupt:
                turn_cancel.set()
                turn_interrupted = True
                sys.stdout.write(f"\n{C_YELLOW}[Turno interrompido pelo usuário]{C_RST}\n")
            except Exception as exc:
                turn_interrupted = True
                sys.stdout.write(f"\n{C_RED}[Erro no turno: {exc}]{C_RST}\n")

            if in_think:
                sys.stdout.write(f"{C_RST}\n")
            print()
            final_reply = "".join(reply).strip()
            # Never poison multi-turn history with interrupted/empty/leaked-JSON turns!
            is_leaked_garbage = final_reply.startswith('{"name":"kernel"') or final_reply.startswith('{ "name":"kernel"')
            if not turn_interrupted and final_reply and not is_leaked_garbage:
                history.append({"role": "user", "content": user_in})
                history.append({"role": "assistant", "content": final_reply})
            if telem:
                m_now = get_mac_mem_info()
                hit_pct = 100.0 * telem.last_cached_tokens / max(1, telem.last_active_prompt_tokens)
                print(
                    f"{C_DIM}  [Mode={speed_mode}/{effort} · Prefill {telem.last_prefill_tok_s:.1f} tok/s (KV {hit_pct:.0f}%, TTFT {telem.last_ttft_ms:.0f}ms) · "
                    f"Decode {telem.last_decode_tok_s:.1f} tok/s ({telem.last_gen_tokens} tok) · "
                    f"Phys {telem.phys_footprint_gb:.2f}GB · GPU {telem.gpu_allocated_gb:.2f}/{telem.gpu_budget_gb:.2f}GB · "
                    f"Mac Free {m_now.free_pct}%]{C_RST}\n"
                )
    finally:
        if cog_kernel is not None:
            cog_kernel.close()
        eng.close()
    return 0


# =============================================================================
# 5. MAIN ENTRYPOINT
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser(
        prog="hyper-neutrino-os",
        description="HyperNeutrino AI-OS · Dedicated Apple Silicon Focus Launcher & Full Super Engine v3",
    )
    ap.add_argument(
        "--mode",
        default="tui",
        choices=["tui", "studio", "api", "opencode"],
        help="Interface to boot after dedicating RAM/CPU: tui (Zero-RAM console, default), studio, api, opencode",
    )
    ap.add_argument("--auto", action="store_true", help="Close heavy apps automatically without confirmation prompt")
    ap.add_argument("--no-clean", action="store_true", help="Skip closing user apps (only clear stale engine & lock power)")
    ap.add_argument("--force", action="store_true", help="Force-terminate apps that refuse graceful AppleScript quit")
    ap.add_argument("--extreme", action="store_true", help="Also close AI IDE apps (Gemini/Antigravity) for absolute max RAM")
    ap.add_argument("--purge", action="store_true", help="Also flush macOS inactive disk cache via `sudo purge`")
    ap.add_argument("--keep", default="", help="Comma-separated app names to keep open (e.g. --keep 'Spotify,Notes')")
    ap.add_argument("--restore", action="store_true", help="Reopen apps saved from the last AI-OS session and exit")
    ap.add_argument("--restore-on-exit", action="store_true", help="Automatically reopen closed apps when AI-OS exits")
    ap.add_argument("--status", action="store_true", help="Print RAM/GPU/App diagnostics without closing anything")
    ap.add_argument("--dry-run", action="store_true", help="Simulate Focus Mode without closing apps or starting GPU")

    # Full Engine v2 parameters
    ap.add_argument("--speed-mode", default="ultra", choices=["ultra", "balanced", "lossless"])
    ap.add_argument("--effort", default="low", choices=["none", "minimal", "low", "medium", "high"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--ctx", default="256k")
    ap.add_argument("--phys-ctx", default="")
    ap.add_argument("--active-ctx", default="")
    ap.add_argument("--kv", default="k3v2", choices=["k3v2", "k4v2", "fp16"])
    ap.add_argument("--no-cog", dest="cog", action="store_false", default=True, help="Start with HyperCog-M1+Web OFF (ON by default)")
    ap.add_argument("--no-eagle3", action="store_true", help="Disable EAGLE-3 draft head")
    ap.add_argument("--show-thinking", dest="show_thinking", action="store_true", default=True, help="Show live chain-of-thought <thinking> stream (ON by default)")
    ap.add_argument("--hide-thinking", dest="show_thinking", action="store_false", help="Hide internal <thinking> stream")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dir", default="", help="Project directory when using --mode opencode")
    args = ap.parse_args()

    args.keep_set = {x.strip() for x in args.keep.split(",") if x.strip()}

    banner()

    if args.restore:
        return restore_closed_apps()

    mem_before = get_mac_mem_info()
    print_mem_card("Diagnóstico Inicial do Mac:", mem_before)

    apps = list_gui_apps(keep_apps=args.keep_set, close_ide=args.extreme)
    if args.status:
        print(f"\n  {C_BOLD}Apps GUI ativos ({len(apps)}):{C_RST}")
        for a in apps:
            st = "PROTEGIDO" if a.is_protected else ("IDE" if a.is_ide_agent else ("FECHAR NO MODO IA" if a.recommended_close else "LEVE/INATIVO"))
            print(f"    • {a.name:<26} {a.total_rss_mb:7.1f} MB  ({a.process_count:2d} proc)  [{st}]")
        return 0

    closed_apps: List[str] = []
    caff = None
    try:
        # 1. Stop duplicate/stale engine instances first
        n_stale = stop_stale_engine_processes(dry_run=args.dry_run)
        if n_stale:
            print(f"  {C_YELLOW}✓ {n_stale} instância(s) anterior(es) da engine encerrada(s).{C_RST}")

        # 2. Dedicated AI Focus Mode: close heavy user apps & browser tabs
        if not args.no_clean:
            closed_apps = close_browser_tabs_or_apps(apps, auto=args.auto, force=args.force, dry_run=args.dry_run)

        # 3. Optional macOS disk cache purge
        maybe_purge_disk_cache(args.purge, dry_run=args.dry_run)

        if args.dry_run:
            print(f"\n{C_GREEN}[dry-run concluído] Pronto para rodar o Modo IA Dedicada real!{C_RST}")
            return 0

        # 4. Lock macOS power/clocks & boost priority
        caff = start_caffeinate()
        boost_process_priority()
        if caff is not None:
            print(f"  {C_GREEN}✓ Caffeinate ativo (Mac não dorme nem reduz clock durante inferência).{C_RST}")

        # 5. Show reclaimed RAM before engine boot
        if closed_apps or args.purge:
            mem_after = get_mac_mem_info()
            delta = mem_after.free_pct - mem_before.free_pct
            sign = "+" if delta >= 0 else ""
            print()
            print_mem_card(f"Memória Dedicada Liberada ({sign}{delta}% livre):", mem_after)

        # 6. Auto-verify / compile native C++17 Metal 4 library
        ensure_native_dylib_built()

        # 7. Launch selected full engine mode!
        if args.mode == "tui":
            rc = run_dedicated_tui(args)
        elif args.mode in ("studio", "api"):
            from hyper_neutrino.engine import parse_ctx_spec
            from hyper_neutrino.server import run_server

            ctx_int = parse_ctx_spec(args.ctx, default=262144)
            phys_int = parse_ctx_spec(args.phys_ctx, default=0) if args.phys_ctx else 0
            active_int = parse_ctx_spec(args.active_ctx, default=0) if args.active_ctx else 0
            run_server(
                host="127.0.0.1",
                port=args.port,
                max_seq=ctx_int,
                kv_mode=args.kv,
                enable_eagle3=not args.no_eagle3,
                default_effort=args.effort,
                default_temp=args.temperature,
                open_browser=(args.mode == "studio"),
                phys_max_seq=phys_int,
                active_ctx_budget=active_int,
                kv_blk_skip=-1,
                enable_virtual_ctx=True,
                speed_mode=args.speed_mode,
                enable_cog=args.cog,
            )
            rc = 0
        elif args.mode == "opencode":
            from hyper_neutrino.opencode_bridge import launch_opencode

            rc = launch_opencode(
                host="127.0.0.1",
                port=args.port,
                ctx_spec=args.ctx,
                phys_ctx=args.phys_ctx,
                active_ctx=args.active_ctx,
                kv_mode=args.kv,
                kv_skip="auto",
                effort=args.effort,
                temperature=args.temperature if args.temperature > 0 else 0.4,
                enable_eagle3=not args.no_eagle3,
                speed_mode=args.speed_mode,
                enable_cog=args.cog,
                setup_only=False,
                start_server=True,
                stop_on_exit=True,
                workdir=args.dir or None,
                extra_args=[],
            )
        else:
            rc = 1
        return rc
    finally:
        if caff is not None:
            try:
                caff.terminate()
            except Exception:
                pass
        if closed_apps and not args.dry_run:
            if args.restore_on_exit:
                restore_closed_apps()
            else:
                print(
                    f"\n{C_DIM}Dica: para reabrir os {len(closed_apps)} apps fechados nesta sessão, rode:\n"
                    f"  {ROOT}/hyper-neutrino-os --restore{C_RST}"
                )


if __name__ == "__main__":
    raise SystemExit(main())
