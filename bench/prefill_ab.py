#!/usr/bin/env python3
"""Direct llama.cpp prefill/TTFT A/B suite (no llama-swap endpoints).

Runs a private llama-server on port 18080, prefills to a target depth, then
measures 2048-token appends (cache_prompt=true) and a cold full prompt.

Safety: the fit arm (--fit on, no -ot) can try to pull the 21.7 GB PLE table
into RAM. A watchdog kills the server if MemAvailable drops below a floor or
RSS exceeds a cap.
"""

import argparse
import contextlib
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import benv

STOCK = benv.get_path("BENCH_STOCK_BIN", "/home/linuxbrew/.linuxbrew/bin")
BIN = os.environ.get("LLAMA_SERVER_BIN", str(STOCK.parent / "opt/llama.cpp/bin/llama-server"))
MODEL = str(
    benv.get_path(
        "BENCH_MODEL", "/var/home/fine/gitclones/llama.cpp/models/Qwen4-35B-A3B-IQ4_XS.gguf"
    )
)
PLE = str(benv.get_path("BENCH_PLE", Path(MODEL).with_name("Qwen4-35B-A3B-engram-Q8_0.gguf")))
ROOT = benv.get_path("BENCH_ROOT", "/var/home/fine/llama-swap/bench/direct")
RESULTS = ROOT / "results"
LOGS = RESULTS / "logs"
for d in (RESULTS, LOGS):
    d.mkdir(parents=True, exist_ok=True)

PORT = 18080
BASE = f"http://127.0.0.1:{PORT}"
PARA = "The quick brown fox jumps over the lazy dog. " * 40
CPT = 4.5  # chars per token, calibrated at runtime


def read(path, default=None):
    try:
        return Path(path).read_text().strip()
    except Exception:
        return default


def mem_available_mib():
    for line in read("/proc/meminfo", "").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1024.0
    return None


def gtt_gib():
    v = read("/sys/class/drm/card0/device/mem_info_gtt_used")
    return round(int(v) / 2**30, 2) if v else None


def proc_io(pid):
    out = {}
    for line in read(f"/proc/{pid}/io", "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            with contextlib.suppress(ValueError):
                out[k.strip()] = int(v)
    return out


def disk_read_bytes():
    """Physical NVMe sectors read, summed over nvme devices."""
    total = 0
    for line in read("/proc/diskstats", "").splitlines():
        f = line.split()
        if len(f) >= 6 and f[2].startswith("nvme"):
            total += int(f[5]) * 512
    return total


def vram_gib():
    v = read("/sys/class/drm/card0/device/mem_info_vram_used")
    return round(int(v) / 2**30, 2) if v else None


def dram_gbs():
    """DRAM read/write MB/s from the SMU metrics table (amdgpu_top).

    gpu_busy_percent is time-busy and reads 100% even when the kernel is stalled;
    these are actual bytes/s, and amdgpu_top also reports the peak (128 GB/s on
    this APU), so utilisation can be computed rather than guessed.
    """
    exe = shutil.which("amdgpu_top")
    if not exe:
        return None, None
    # amdgpu_top streams frames forever; take the first line and kill it.
    proc = None
    try:
        proc = subprocess.Popen(
            [exe, "--json", "--single"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        line = proc.stdout.readline()
        d = json.loads(line)["devices"][0]["gpu_metrics"]
        return (
            float(d.get("average_dram_reads") or 0.0),
            float(d.get("average_dram_writes") or 0.0),
        )
    except Exception:
        return None, None
    finally:
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=1)
            except Exception:
                pass


def gpu_engine_ns(pid):
    """Cumulative per-process GPU engine time from /proc/<pid>/fdinfo.

    drm-engine-compute is nanoseconds of compute-queue time for *this* process,
    so a before/after delta is exact GPU time for an arm. Unlike gpu_busy_percent
    it is not a time-busy percentage shared with the compositor, and unlike an
    estimated FLOP count it is measured.
    """
    gfx = comp = 0
    try:
        for fd in os.listdir(f"/proc/{pid}/fdinfo"):
            try:
                with open(f"/proc/{pid}/fdinfo/{fd}") as f:
                    txt = f.read()
            except OSError:
                continue
            if "drm-engine-compute" not in txt and "drm-engine-gfx" not in txt:
                continue
            for line in txt.splitlines():
                if line.startswith("drm-engine-compute:"):
                    comp += int(line.split(":")[1].strip().split()[0])
                elif line.startswith("drm-engine-gfx:"):
                    gfx += int(line.split(":")[1].strip().split()[0])
    except OSError:
        return None
    return gfx, comp


def gpu_power_w():
    for h in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if Path(h, "name").read_text().strip() != "amdgpu":
                continue
            return int(Path(h, "power1_average").read_text()) / 1e6
        except OSError:
            continue
    return None


def temp_c():
    for f in glob.glob("/sys/class/drm/card0/device/hwmon/hwmon*/temp1_input"):
        v = read(f)
        if v:
            return round(int(v) / 1000.0, 1)
    return None


def proc_rss_mib(pid):
    for line in read(f"/proc/{pid}/status", "").splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024.0
    return None


def power_profile():
    tuned = subprocess.run(["tuned-adm", "active"], capture_output=True, text=True).stdout.strip()
    return {
        "platform": read("/sys/firmware/acpi/platform_profile"),
        "tuned": tuned,
    }


def wait_health(proc, timeout=None):
    if timeout is None:
        timeout = float(os.environ.get("LLAMA_HEALTH_TIMEOUT", 900))
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(BASE + "/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def post(path, obj, timeout=7200):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def server_ctx():
    """Best-effort read of the context size the server actually uses."""
    try:
        with urllib.request.urlopen(BASE + "/props", timeout=5) as r:
            j = json.loads(r.read())
    except Exception:
        return None

    def walk(o):
        if isinstance(o, dict):
            if isinstance(o.get("n_ctx"), int):
                return o["n_ctx"]
            for v in o.values():
                x = walk(v)
                if x:
                    return x
        elif isinstance(o, list):
            for v in o:
                x = walk(v)
                if x:
                    return x
        return None

    return walk(j)


def log_ctx(log):
    text = read(log) or ""
    m = re.search(r"n_ctx_slot\s*=\s*(\d+)", text)
    return int(m.group(1)) if m else None


class Watchdog:
    """Samples memory/temp and kills the server on dangerous growth."""

    def __init__(self, proc, mem_floor_mib, rss_cap_mib, temp_cap_c):
        self.proc = proc
        self.mem_floor = mem_floor_mib
        self.rss_cap = rss_cap_mib
        self.temp_cap = temp_cap_c
        self.hot = 0
        self.stop = threading.Event()
        self.peak_rss = 0.0
        self.peak_gtt = 0.0
        self.peak_vram = 0.0
        self.min_mem = 10**9
        self.peak_temp = 0.0
        self.aborted = None
        self.samples = []
        self.dram = []
        self.tick = 0
        self.eng0 = None
        self.eng_last = None
        self.t0 = time.time()
        self.energy_j = 0.0
        self.power_last = None
        self.wall_last = None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            try:
                rss = proc_rss_mib(self.proc.pid) or 0.0
                gtt = gtt_gib() or 0.0
                vram = vram_gib() or 0.0
                avail = mem_available_mib() or 10**9
                temp = temp_c() or 0.0
                self.peak_rss = max(self.peak_rss, rss)
                self.peak_gtt = max(self.peak_gtt, gtt)
                self.peak_vram = max(self.peak_vram, vram)
                self.min_mem = min(self.min_mem, avail)
                self.peak_temp = max(self.peak_temp, temp)
                eng = gpu_engine_ns(self.proc.pid)
                if eng is not None:
                    if self.eng0 is None:
                        self.eng0 = eng
                    self.eng_last = eng
                pw = gpu_power_w()
                now = time.time()
                if pw is not None:
                    if self.power_last is not None and self.wall_last is not None:
                        self.energy_j += self.power_last * (now - self.wall_last)
                    self.power_last = pw
                    self.wall_last = now
                self.tick += 1
                if self.tick % 3 == 0:
                    dr, dw = dram_gbs()
                    if dr is not None:
                        self.dram.append((dr, dw))
                self.samples.append(
                    {
                        "t": round(time.time(), 1),
                        "rss_mib": round(rss, 1),
                        "gtt_gib": gtt,
                        "vram_gib": vram,
                        "mem_avail_mib": round(avail, 1),
                        "temp_c": temp,
                    }
                )
                if avail < self.mem_floor:
                    self.aborted = f"MemAvailable {avail:.0f} MiB < floor {self.mem_floor:.0f}"
                elif rss > self.rss_cap:
                    self.aborted = f"RSS {rss:.0f} MiB > cap {self.rss_cap:.0f}"
                elif temp >= self.temp_cap:
                    self.hot += 1
                    if self.hot >= 5:
                        self.aborted = f"temp {temp:.1f} C >= cap {self.temp_cap:.1f} for 5s"
                else:
                    self.hot = 0
                if self.aborted:
                    with contextlib.suppress(Exception):
                        self.proc.send_signal(signal.SIGKILL)
                    return
            except Exception:
                pass
            time.sleep(1.0)

    def snapshot(self):
        return {
            "peak_rss_mib": round(self.peak_rss, 1),
            "peak_gtt_gib": self.peak_gtt,
            "peak_vram_gib": self.peak_vram,
            "min_mem_avail_mib": (round(self.min_mem, 1) if self.min_mem < 10**9 else None),
            "peak_temp_c": self.peak_temp,
            "dram_read_mbs": round(sum(r for r, _ in self.dram) / len(self.dram), 1)
            if self.dram
            else None,
            "dram_write_mbs": round(sum(w for _, w in self.dram) / len(self.dram), 1)
            if self.dram
            else None,
            "dram_read_peak_mbs": round(max(r for r, _ in self.dram), 1) if self.dram else None,
            "dram_write_peak_mbs": round(max(w for _, w in self.dram), 1) if self.dram else None,
            "bw_peak_gbs": 128.0,
            "gpu_compute_ms": (
                round((self.eng_last[1] - self.eng0[1]) / 1e6, 1)
                if self.eng0 and self.eng_last
                else None
            ),
            "gpu_gfx_ms": (
                round((self.eng_last[0] - self.eng0[0]) / 1e6, 1)
                if self.eng0 and self.eng_last
                else None
            ),
            "gpu_duty_pct": (
                round(
                    100.0
                    * (self.eng_last[1] - self.eng0[1])
                    / 1e9
                    / max(1e-9, time.time() - self.t0),
                    1,
                )
                if self.eng0 and self.eng_last
                else None
            ),
            "energy_j": round(self.energy_j, 1),
            "watchdog_abort": self.aborted,
        }

    def finish(self):
        self.stop.set()
        self.thread.join(timeout=5)
        return self.snapshot()


def build_args(opts, ckpt):
    args = [
        BIN,
        "-m",
        MODEL,
        "--ple",
        PLE,
        "-lzm",
        opts.lazy,
        "-fa",
        "on",
        "-ctk",
        opts.ctk,
        "-ctv",
        opts.ctv,
        "-b",
        str(opts.batch),
        "-ub",
        str(opts.ubatch),
        "-np",
        "1",
        "-t",
        "7",
        "-tb",
        "7",
        "--ctx-checkpoints",
        str(ckpt),
        "--cache-ram",
        str(opts.cache_ram),
        "--jinja",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    if opts.fit_auto:
        # Let fit choose n_ctx, n_gpu_layers and tensor overrides. Any explicit
        # -c/-ngl/-ot makes common_fit_params abort.
        args += [
            "--fit",
            "on",
            "--fit-target",
            str(opts.fit_target),
            "--fit-ctx",
            str(opts.fit_ctx),
        ]
    else:
        args += ["-ngl", "999", "-c", str(opts.ctx)]
        if opts.no_ot:
            pass
        else:
            args += ["-ot", "per_layer_token_embd=CPU"]
        if opts.fit:
            args += [
                "--fit",
                "on",
                "--fit-target",
                str(opts.fit_target),
                "--fit-ctx",
                str(opts.fit_ctx),
            ]
        else:
            args += ["--fit", "off"]
    if opts.no_warmup:
        args += ["--no-warmup"]
    return args


def evict_file(path):
    """Drop clean page-cache pages for a file (cold-I/O experiments)."""
    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        return True
    except Exception as e:
        print(f"evict_file({path}) failed: {e}", flush=True)
        return False


def start_server(opts, ckpt, env_extra):
    if getattr(opts, "evict_ple", False):
        evict_file(PLE)
    env = os.environ.copy()
    env.update(env_extra)
    args = build_args(opts, ckpt)
    log = LOGS / f"server-{opts.label}-{int(time.time())}.log"
    logf = Path(log).open("wb")  # noqa: SIM115 - handed to Popen, closed by the caller
    proc = subprocess.Popen(
        args, env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True
    )
    wd = Watchdog(proc, opts.mem_floor, opts.rss_cap, opts.temp_cap)
    wd.start()
    ok = wait_health(proc)
    if not ok:
        wd.finish()
        tail = read(log) or ""
        with contextlib.suppress(Exception):
            proc.kill()
        logf.close()
        raise SystemExit(
            f"server failed to become healthy; rc={proc.poll()} log={log}\n"
            + "\n".join(tail.splitlines()[-40:])
        )
    return proc, logf, log, wd


def stop_server(proc, logf, wd):
    stats = wd.finish()
    try:
        proc.terminate()
        proc.wait(timeout=120)
    except Exception:
        with contextlib.suppress(Exception):
            proc.kill()
    with contextlib.suppress(Exception):
        logf.close()
    return stats


def text_chars(n):
    return (PARA * (n // len(PARA) + 1))[:n]


def text_tokens(n):
    return text_chars(int(n * CPT))


def complete(prompt, cache, n_predict=1):
    r = post(
        "/completion",
        {
            "prompt": prompt,
            "n_predict": n_predict,
            "cache_prompt": cache,
            "temperature": 0,
            "top_k": 1,
            "seed": 1,
        },
    )
    t = r.get("timings", {})
    return {
        "prompt_n": t.get("prompt_n"),
        "prompt_ms": t.get("prompt_ms"),
        "pp": t.get("prompt_per_second"),
        "cache_n": t.get("cache_n"),
        "pred_n": t.get("predicted_n"),
        "pred_ms": t.get("predicted_ms"),
        "tokens_cached": r.get("tokens_cached"),
    }


def timed_complete(pid, prompt, cache):
    io0 = proc_io(pid)
    d0 = disk_read_bytes()
    t = complete(prompt, cache)
    io1 = proc_io(pid)
    d1 = disk_read_bytes()
    io_stats = {
        "io_read_mib": round((io1.get("read_bytes", 0) - io0.get("read_bytes", 0)) / 2**20, 1),
        "io_rchar_mib": round((io1.get("rchar", 0) - io0.get("rchar", 0)) / 2**20, 1),
        "io_syscr": io1.get("syscr", 0) - io0.get("syscr", 0),
        "disk_read_mib": round((d1 - d0) / 2**20, 1),
    }
    return t, io_stats


def calibrate(max_chars=100_000):
    global CPT
    t = complete(text_chars(max_chars), False)
    n = t.get("prompt_n") or 0
    if n:
        CPT = max_chars / n
    return CPT, t.get("prompt_n")


def record(label, depth, kind, timings, ckpt, opts, wd_stats, io_stats=None):
    row = {
        "ts": time.strftime("%FT%T"),
        "label": label,
        "depth": depth,
        "kind": kind,
        "ckpt": ckpt,
        "ctx": getattr(opts, "ctx_effective", opts.ctx),
        "server_ctx": getattr(opts, "ctx_effective", None),
        "ubatch": opts.ubatch,
        "batch": opts.batch,
        "ctk": opts.ctk,
        "ctv": opts.ctv,
        "fit": opts.fit,
        "fit_auto": opts.fit_auto,
        "no_ot": opts.no_ot,
        "cpt": round(CPT, 4),
        **power_profile(),
        "temp_c": temp_c(),
        "gtt_gib": gtt_gib(),
        "vram_gib": vram_gib(),
        "mem_avail_mib": mem_available_mib(),
        **(io_stats or {}),
        **timings,
        **wd_stats,
    }
    with open(RESULTS / "runs.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(
        f"[{label}] {kind} depth={depth} server_ctx={row['server_ctx']} "
        f"prompt_n={row['prompt_n']} pp={row['pp'] and round(row['pp'], 1)} "
        f"temp={row['temp_c']} gtt={row['gtt_gib']} rss={row.get('peak_rss_mib')} "
        f"disk={row.get('disk_read_mib')}MB",
        flush=True,
    )
    return row


def preflight(opts):
    used = gtt_gib()
    if used is not None and used > 3:
        raise SystemExit(f"GTT already {used} GiB in use; unload llama-swap model first")
    try:
        with urllib.request.urlopen(BASE + "/health", timeout=1) as r:
            if r.status == 200:
                raise SystemExit(f"something is already serving on {BASE}")
    except SystemExit:
        raise
    except Exception:
        pass
    if not Path(BIN).exists():
        raise SystemExit(f"missing {BIN}")
    if not Path(MODEL).exists():
        raise SystemExit(f"missing {MODEL}")
    if not Path(PLE).exists():
        raise SystemExit(f"missing {PLE}")


def run_arm(opts):
    preflight(opts)
    print(f"profile={power_profile()} fit={opts.fit} fit_auto={opts.fit_auto} no_ot={opts.no_ot}")

    if opts.probe_only:
        proc, logf, log, wd = start_server(opts, opts.ckpt, opts.env)
        try:
            chosen = server_ctx() or log_ctx(log)
            row = {
                "ts": time.strftime("%FT%T"),
                "label": opts.label,
                "fit_target": opts.fit_target,
                "fit_ctx": opts.fit_ctx,
                "server_ctx": chosen,
                "temp_c": temp_c(),
                "gtt_gib": gtt_gib(),
                "mem_avail_mib": mem_available_mib(),
                **power_profile(),
                **wd.snapshot(),
            }
            with open(RESULTS / "probes.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        finally:
            stop_server(proc, logf, wd)
        return

    depth = opts.depth
    reps = opts.reps
    cold = opts.cold

    # Depth arm: one server, prefix + appends.
    if opts.depth is not None:
        proc, logf, log, wd = start_server(opts, opts.ckpt, opts.env)
        try:
            complete("hello", False)
            if opts.fit_auto:
                chosen = server_ctx() or log_ctx(log)
                if chosen:
                    opts.ctx_effective = chosen
                    print(f"[{opts.label}] fit chose n_ctx={chosen}")
                    depth = min(depth, max(0, chosen - 2048 * reps - 512))
                    cold = min(cold, max(0, chosen - 512))
                    reps = max(0, min(reps, (chosen - depth - 256) // 2048))
                else:
                    print(f"[{opts.label}] fit n_ctx unknown; using {opts.ctx}")
                    opts.ctx_effective = opts.ctx
            eff_ctx = getattr(opts, "ctx_effective", opts.ctx)
            cal_chars = opts.cal_chars or min(100_000, max(4096, int(eff_ctx * 0.40 * CPT)))
            cpt, n = calibrate(cal_chars)
            print(
                f"calibrated cpt={cpt:.4f} on {n} tokens ({cal_chars} chars); "
                f"depth={depth} reps={reps} cold={cold}"
            )
            if depth > 0:
                complete(text_tokens(depth), True)  # prefix, not measured
            for i in range(reps):
                t, io_stats = timed_complete(proc.pid, text_tokens(depth + 2048 * (i + 1)), True)
                record(
                    opts.label,
                    depth,
                    f"append+{2048 * (i + 1)}",
                    t,
                    opts.ckpt,
                    opts,
                    wd.snapshot(),
                    io_stats,
                )
        finally:
            stats = stop_server(proc, logf, wd)
            print(f"[{opts.label}] depth arm watchdog: {stats}", flush=True)

    # Cold arm.
    if cold:
        eff_ctx = getattr(opts, "ctx_effective", opts.ctx)
        cold = min(cold, max(512, eff_ctx - 512))
        for i in range(opts.cold_reps):
            proc, logf, log, wd = start_server(opts, opts.ckpt, opts.env)
            try:
                complete("hello", False)
                t, io_stats = timed_complete(proc.pid, text_tokens(cold), False)
                record(
                    opts.label,
                    cold,
                    f"cold{i + 1}",
                    t,
                    opts.ckpt,
                    opts,
                    wd.snapshot(),
                    io_stats,
                )
            finally:
                stats = stop_server(proc, logf, wd)
                print(f"[{opts.label}] cold watchdog: {stats}", flush=True)

    # Persist watchdog samples for the last server if useful.
    if opts.save_samples:
        with open(RESULTS / f"samples-{opts.label}.jsonl", "a") as f:
            for s in wd.samples:
                f.write(json.dumps(s) + "\n")


def parse_env(items):
    env = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"bad env item: {item}")
        k, v = item.split("=", 1)
        env[k] = v
    return env


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--depth", type=int, default=65536)
    ap.add_argument("--cold", type=int, default=67000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cold-reps", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ctk", default="q8_0")
    ap.add_argument("--ctv", default="q8_0")
    ap.add_argument("--lazy", default="on")
    ap.add_argument("--ckpt", type=int, default=8)
    ap.add_argument("--cache-ram", type=int, default=1024)
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--fit-auto", action="store_true")
    ap.add_argument("--fit-target", type=int, default=512)
    ap.add_argument("--fit-ctx", type=int, default=4096)
    ap.add_argument("--no-ot", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--mem-floor", type=float, default=900.0)
    ap.add_argument("--rss-cap", type=float, default=26624.0)
    ap.add_argument("--temp-cap", type=float, default=99.0)
    ap.add_argument("--env", action="append")
    ap.add_argument("--save-samples", action="store_true")
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--evict-ple", action="store_true")
    ap.add_argument("--cal-chars", type=int, default=0)
    opts = ap.parse_args()
    opts.env = parse_env(opts.env)

    # Fit-managed arm: no -c, no -ngl, no -ot. Fit picks n_ctx/ngl/overrides.
    if opts.fit_auto:
        opts.fit = True
        opts.no_ot = True
        if opts.cache_ram == 1024:
            opts.cache_ram = 0

    # Fixed-fit arm safety: smaller context, no cache-ram, fewer checkpoints
    # unless the user explicitly overrides them.
    if opts.fit and opts.no_ot and not opts.fit_auto:
        if opts.ctx == 131072:
            opts.ctx = 32768
        if opts.cache_ram == 1024:
            opts.cache_ram = 0
    run_arm(opts)


if __name__ == "__main__":
    main()
