"""Run a fixed-path Vodka build against a private copy of the prologue save."""

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time

ROOT = Path("C:/Volcanic")
CAPTURE = ROOT / "runtime-capture"
LOCK = CAPTURE / ".gpu-capture.lock"
STOP = CAPTURE / "GPU-STOP"
GAME = Path("C:/s/game-mirror/game_scarlett_master.exe")
SAVE = ROOT / "larp-perf-scratch/saves/larp-data-prologue"
INPUT = CAPTURE / "larp-dissect/input.txt"
HITCH = re.compile(r"^(\S+).*hitch: frame interval exceeded threshold dt_ms=([\d.]+).*\bdraws=(\d+)")
INTERVAL = re.compile(r"frame interval: asked by the title interval=(\S+) asked_us=(\d+)")
OUTPUT = None
TITLE_NAMES = r"^(biscuit|larp|vodka|game_scarlett_master)$"


def powershell(command):
    return subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        text=True, timeout=25, creationflags=subprocess.CREATE_NO_WINDOW,
    ).strip()


def title_processes():
    return powershell(f"Get-Process | Where-Object ProcessName -Match '{TITLE_NAMES}' | Select-Object -Expand Id")


def resources():
    commit = float(powershell("(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory"))
    disk = shutil.disk_usage(CAPTURE).free
    if commit < 30 * 2**20 or disk < 12 * 2**30:
        raise RuntimeError(f"free commit {commit / 2**20:.1f} GiB, disk {disk / 2**30:.1f} GiB")


def check_stop():
    if STOP.exists():
        raise RuntimeError(f"{STOP} is present")


def acquire():
    waiting = False
    while True:
        check_stop()
        try:
            LOCK.mkdir()
        except FileExistsError:
            pass
        else:
            try:
                check_stop()
                if not title_processes():
                    resources()
                    return
            except BaseException:
                LOCK.rmdir()
                raise
            LOCK.rmdir()
        if not waiting:
            print("Waiting for the shared GPU slot", flush=True)
            waiting = True
        time.sleep(5)


def frame(line):
    match = HITCH.search(line)
    if match:
        stamp, elapsed, draws = match.groups()
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp(), float(elapsed), int(draws)
    return None


def metrics(log, skip, duration):
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    frames = [sample for line in lines if (sample := frame(line))]
    world = next((stamp for stamp, _, draws in frames if draws >= 500), None)
    end = None if world is None else world + skip + duration
    if end is None or not frames or frames[-1][0] < end:
        raise RuntimeError(f"missing a complete gameplay timing window in {log}")
    sample = [ms for stamp, ms, _ in frames if world + skip <= stamp < end]
    if not sample or abs(sum(sample) / 1000 - duration) > 1:
        raise RuntimeError(f"incomplete frame telemetry in {log}")
    pacing = list(dict.fromkeys(match.groups() for line in lines if (match := INTERVAL.search(line))))
    return {
        "frames": len(sample),
        "median_fps": round(1000 / statistics.median(sample), 2),
        "low1_fps": round(1000 / statistics.mean(sorted(sample, reverse=True)[:math.ceil(len(sample) / 100)]), 2),
        "pacing": pacing,
    }


def close(process):
    if process.poll() is not None:
        return
    deadline = time.monotonic() + 60
    while process.poll() is None and time.monotonic() < deadline:
        try:
            powershell(f"$p = Get-Process -Id {process.pid} -ErrorAction SilentlyContinue; if ($p) {{ $p.CloseMainWindow() }}")
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            continue
    if process.poll() is None:
        process.kill()
        process.wait(timeout=15)
        raise RuntimeError("Vodka needed forced shutdown after 60 seconds")


def driver_faults(started):
    return powershell(
        f"try {{ @(Get-WinEvent -FilterHashtable @{{LogName='System'; ProviderName='nvlddmkm'; "
        f"StartTime=[datetimeoffset]::Parse('{started}').LocalDateTime; ID=13,153}} "
        "-ErrorAction Stop).Count } catch { "
        "if ($_.FullyQualifiedErrorId -like 'NoMatchingEventsFound,*') { 0 } else { throw } }"
    )


def run(exe, cache, output, args, capture=False):
    output.mkdir()
    data = output / "data"
    shutil.copytree(args.save, data)
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        LARP_DATA_DIR=str(data), LARP_CACHE_DIR=str(cache), LARP_INPUT_SCRIPT=str(args.input),
        LARP_RESOLUTION="1920x1080", LARP_UPSCALER="off", LARP_FRAME_GENERATION="off",
        LARP_SKIP_INTRO="1", LARP_FRAME_RATE=str(args.frame_rate), LARP_NO_TEARING="1",
        LARP_VSYNC="0", LARP_HITCH_MS="1", LARP_LAZY_PIPELINES="1", NO_COLOR="1",
    )
    if capture:
        pictures = output / "frames"
        pictures.mkdir()
        env.update(LARP_CAPTURE=str(pictures), LARP_CAPTURE_WORLD="1", LARP_CAPTURE_WORLD_EVERY="1000000")
    command = [str(exe), "run", str(args.game), "--execute", "--console", args.console]
    with exe.open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    meta = {"command": command, "sha256": digest,
            "env": {key: value for key, value in env.items() if key.upper().startswith("LARP_")}}
    (output / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log = output / "stderr.log"
    print(f"Starting {output.name}", flush=True)
    acquire()
    try:
        started = datetime.now().astimezone().isoformat(timespec="seconds")
        with (output / "stdout.log").open("wb") as stdout, log.open("wb") as stderr, log.open(
            encoding="utf-8", errors="replace"
        ) as reader:
            process = subprocess.Popen(command, cwd=exe.parent, env=env, stdout=stdout, stderr=stderr)
            try:
                deadline = time.monotonic() + args.limit
                next_resource_check = time.monotonic() + 10
                end = None
                while process.poll() is None and time.monotonic() < deadline:
                    check_stop()
                    if time.monotonic() >= next_resource_check:
                        resources()
                        next_resource_check = time.monotonic() + 10
                    for line in reader:
                        sample = frame(line)
                        if sample:
                            stamp, _, draws = sample
                            if end is None and draws >= 500:
                                end = stamp + args.skip + args.duration
                            if end is not None and stamp >= end:
                                break
                    else:
                        time.sleep(1)
                        continue
                    break
            finally:
                try:
                    close(process)
                finally:
                    try:
                        faults, survivors = driver_faults(started), title_processes()
                        if faults != "0" or survivors:
                            raise RuntimeError(f"nvlddmkm 13/153 events={faults}, surviving title PIDs={survivors}")
                    except BaseException as error:
                        try:
                            with STOP.open("x") as marker:
                                marker.write(f"{started} {output}: {error}\n")
                        except FileExistsError:
                            pass
                        raise
            if process.returncode:
                raise RuntimeError(f"Vodka exited {process.returncode}; see {log}")
    finally:
        LOCK.rmdir()
    check_stop()
    result = metrics(log, args.skip, args.duration)
    (output / "stats.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{output.name}: {result}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "abba"), help="one build, or warm A/B then time A/B/B/A")
    parser.add_argument("tag", help="new output directory name under runtime-capture/vodka-bench")
    parser.add_argument("build", type=Path, help="fixed path to self-built or candidate vodka.exe")
    parser.add_argument("reference", type=Path, nargs="?", help="fixed path to reference vodka.exe")
    parser.add_argument("--game", type=Path, default=GAME)
    parser.add_argument("--save", type=Path, default=SAVE)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--console", choices=("series-x", "series-s"), default="series-x")
    parser.add_argument("--limit", type=int, default=240, help="seconds before requesting shutdown")
    parser.add_argument("--skip", type=int, default=10)
    parser.add_argument("--duration", type=int, default=45)
    parser.add_argument("--frame-rate", type=int, default=1000, help="requested title setting; verify pacing in stats.json")
    parser.add_argument("--cache-seed", type=Path, help="copy the same existing cache into each arm before warming")
    parser.add_argument("--cache-root", type=Path, help="use cache-a/cache-b already in this folder, in place")
    parser.add_argument("--capture", action="store_true", help="save world screenshots during run or ABBA warm-ups")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.tag):
        parser.error("tag must use letters, digits, underscore or hyphen")
    if not (0 <= args.skip < args.limit <= 600 and 0 < args.duration < args.limit - args.skip):
        parser.error("invalid timing window or limit")
    if args.mode == "abba" and (args.reference is None or args.build.resolve() == args.reference.resolve()):
        parser.error("abba requires two distinct fixed executable paths")
    specifications = {"a": args.build.resolve(strict=True)}
    if args.mode == "abba":
        specifications["b"] = args.reference.resolve(strict=True)
    for exe in specifications.values():
        if exe.name.lower() != "vodka.exe":
            parser.error("both executables must be named vodka.exe for process checks")
    for field in ("game", "save", "input"):
        setattr(args, field, getattr(args, field).resolve(strict=True))
    check_stop()
    output = CAPTURE / "vodka-bench" / args.tag
    output.mkdir(parents=True)
    global OUTPUT
    OUTPUT = output
    if args.cache_seed and not args.cache_root:
        resources()
        seed_size = sum(path.stat().st_size for path in args.cache_seed.rglob("*") if path.is_file())
        if shutil.disk_usage(output).free < 12 * 2**30 + len(specifications) * seed_size:
            raise RuntimeError("copying the cache seed would breach the 12 GiB disk floor")
        for arm in specifications:
            shutil.copytree(args.cache_seed, output / f"cache-{arm}")
    order = ("a", "b", "a", "b", "b", "a") if args.mode == "abba" else ("a",)
    results = []
    for index, arm in enumerate(order, 1):
        label = "warm" if args.mode == "abba" and index <= 2 else "timed"
        name = f"{index:02}-{label}-{arm}"
        capture = args.capture and (args.mode == "run" or label == "warm")
        result = run(specifications[arm], (args.cache_root or output).resolve() / f"cache-{arm}", output / name, args, capture)
        if label == "timed":
            results.append({"arm": arm, "run": name, **result})
    (output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        if OUTPUT:
            (OUTPUT / "error.txt").write_text(f"{error}\n", encoding="utf-8")
        raise SystemExit(f"bench: {error}") from error
