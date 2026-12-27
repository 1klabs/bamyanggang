#!/usr/bin/env python3
"""
Symmetric paired ABBA benchmark runner for Bamyanggang (M1-M5, Python 3.9+ stdlib only).

Runs alternating A1 -> B1 -> B2 -> A2 rounds serially to cancel thermal drift and reports
median, delta %, speedup, drift/noise %, and a strict WIN / NEUTRAL / REGRESSION / INCONCLUSIVE
verdict (with noise > 5% always flagged INCONCLUSIVE).

Examples:
  # Compare baseline vs candidate CLI on `bamyanggang profile`:
  python3 tools/bench_abba.py --preset profile-p50 \
    --base-cmd "./base-bamyanggang profile --model /path/to/model --steps 100" \
    --cand-cmd "./cand-bamyanggang profile --model /path/to/model --steps 100"

  # Compare Simulated M1-M4 (BAMYANGGANG_NO_NAX=1) vs Native M5+ on the same binary:
  python3 tools/bench_abba.py --preset profile-p50 --compare-no-nax \
    --cmd ".build/xcode-pkg/Build/Products/Release/bamyanggang profile --model /path/to/model --steps 100"

  # Run built-in parser & ABBA math self-test:
  python3 tools/bench_abba.py --self-test
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from typing import Any

PRESETS: dict[str, dict[str, str]] = {
    "profile-p50": {
        "regex": r"compiled step ms:.*?\bp50\s+([0-9]+(?:\.[0-9]+)?)",
        "unit": "ms",
        "direction": "lower",
        "label": "compiled step p50",
    },
    "profile-p10": {
        "regex": r"compiled step ms:\s*p10\s+([0-9]+(?:\.[0-9]+)?)",
        "unit": "ms",
        "direction": "lower",
        "label": "compiled step p10",
    },
    "bench-p50": {
        "regex": r"step ms p50=([0-9]+(?:\.[0-9]+)?)",
        "unit": "ms",
        "direction": "lower",
        "label": "synthetic bench p50",
    },
    "neural-p50": {
        "regex": r"yes\s+\|\s+[0-9]+(?:\.[0-9]+)?\s+([0-9]+(?:\.[0-9]+)?)",
        "unit": "ms",
        "direction": "lower",
        "label": "neural-bench companion p50",
    },
}


def probe_host() -> dict[str, Any]:
    info: dict[str, Any] = {
        "os": platform.platform(),
        "chip": "unknown",
        "power": "unknown",
        "load1": None,
        "warnings": [],
    }
    try:
        info["chip"] = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    try:
        os_ver = subprocess.check_output(
            ["sw_vers", "-productVersion"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        info["os"] = f"macOS {os_ver}"
    except Exception:
        pass
    try:
        batt = subprocess.check_output(["pmset", "-g", "batt"], text=True, stderr=subprocess.DEVNULL)
        first = batt.splitlines()[0] if batt.splitlines() else ""
        if "AC Power" in first:
            info["power"] = "AC Power"
        elif "Battery Power" in first:
            info["power"] = "Battery Power"
            info["warnings"].append("Host is on Battery Power; plug into AC for reproducible benchmarks.")
    except Exception:
        pass
    try:
        load1 = os.getloadavg()[0]
        info["load1"] = round(load1, 2)
        cpus = os.cpu_count() or 1
        if load1 > max(4.0, cpus * 0.5):
            info["warnings"].append(f"High 1m load average ({load1:.2f} on {cpus} cores); results may be noisy.")
    except Exception:
        pass
    return info


def parse_metric(output: str, pattern: str) -> float:
    matches = re.findall(pattern, output)
    if not matches:
        tail = "\n".join(output.strip().splitlines()[-10:])
        raise ValueError(f"Metric regex `{pattern}` did not match command output. Tail:\n{tail}")
    # If a command outputs multiple rounds (e.g. neural-bench), take median across matched rounds.
    vals = [float(m) for m in matches]
    return float(statistics.median(vals))


def evaluate_abba(
    a_samples: list[float],
    b_samples: list[float],
    direction: str = "lower",
    max_noise_pct: float = 5.0,
    min_effect_pct: float = 0.5,
) -> dict[str, Any]:
    if len(a_samples) < 2 or len(b_samples) < 2:
        raise ValueError("ABBA requires at least 2 samples each for Base (A) and Candidate (B).")
    base_med = float(statistics.median(a_samples))
    cand_med = float(statistics.median(b_samples))
    base_mean = float(statistics.fmean(a_samples))
    cand_mean = float(statistics.fmean(b_samples))
    if base_med <= 0 or cand_med <= 0 or base_mean <= 0 or cand_mean <= 0:
        raise ValueError("All benchmark samples must be positive.")

    a_noise = (max(a_samples) - min(a_samples)) / base_mean * 100.0
    b_noise = (max(b_samples) - min(b_samples)) / cand_mean * 100.0
    noise_pct = max(a_noise, b_noise)

    if direction == "lower":
        improvement_pct = (base_med - cand_med) / base_med * 100.0
        speedup = base_med / cand_med
    elif direction == "higher":
        improvement_pct = (cand_med - base_med) / base_med * 100.0
        speedup = cand_med / base_med
    else:
        raise ValueError(f"Invalid direction: {direction}")

    threshold = max(min_effect_pct, 2.0 * noise_pct)
    if noise_pct > max_noise_pct:
        verdict = "INCONCLUSIVE"
    elif improvement_pct > threshold:
        verdict = "WIN"
    elif improvement_pct < -threshold:
        verdict = "REGRESSION"
    else:
        verdict = "NEUTRAL"

    return {
        "base_samples": a_samples,
        "cand_samples": b_samples,
        "base_median": base_med,
        "cand_median": cand_med,
        "improvement_pct": improvement_pct,
        "speedup": speedup,
        "noise_pct": noise_pct,
        "threshold_pct": threshold,
        "verdict": verdict,
        "direction": direction,
    }


def run_command(cmd: str, env_overrides: dict[str, str] | None = None) -> str:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    res = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (exit {res.returncode}): {cmd}\n{combined.strip()}")
    return combined


def render_markdown(
    label: str,
    unit: str,
    base_name: str,
    cand_name: str,
    stats: dict[str, Any],
    host: dict[str, Any],
) -> str:
    sign = "+" if stats["improvement_pct"] >= 0 else ""
    lines = [
        f"### ABBA Result: `{label}` — **{stats['verdict']}**",
        f"- Host: `{host['chip']}` ({host['os']}, {host['power']}, load1={host['load1']})",
        "",
        f"| Metric | {base_name} (A) | {cand_name} (B) | Improvement | Speedup | Noise | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: |",
        f"| {label} ({unit}) | {stats['base_median']:.3f} | {stats['cand_median']:.3f} | "
        f"{sign}{stats['improvement_pct']:.2f}% | {stats['speedup']:.3f}x | "
        f"{stats['noise_pct']:.2f}% | **{stats['verdict']}** |",
        "",
        f"- Raw A samples: `{[round(x, 4) for x in stats['base_samples']]}`",
        f"- Raw B samples: `{[round(x, 4) for x in stats['cand_samples']]}`",
    ]
    return "\n".join(lines)


def run_self_test() -> int:
    # 1. Verify all built-in CLI output presets
    assert parse_metric("compiled step ms: p10 6.14  p50 6.20  p90 6.31", PRESETS["profile-p50"]["regex"]) == 6.20
    assert parse_metric("compiled step ms: p10 6.14  p50 6.20  p90 6.31", PRESETS["profile-p10"]["regex"]) == 6.14
    assert parse_metric("step ms p50=7.63 p90=7.71 p99=7.80 max=8.10", PRESETS["bench-p50"]["regex"]) == 7.63
    neural_sample = (
        "core kept awake |  mean   p50   p95   p99   max ms | outputs\n"
        "yes             |  11.3  11.2  11.6  11.8  12.1    | first 60 frames kept to compare\n"
        "no              |  15.1  15.0  15.4  15.7  16.2    | the same bits\n"
        "yes             |  11.5  11.4  11.7  11.9  12.3    | the same bits\n"
    )
    assert abs(parse_metric(neural_sample, PRESETS["neural-p50"]["regex"]) - 11.3) < 1e-9

    # 2. Verify ABBA verdicts
    win = evaluate_abba([10.0, 10.1], [8.5, 8.6], direction="lower")
    assert win["verdict"] == "WIN" and win["speedup"] > 1.15
    reg = evaluate_abba([8.5, 8.6], [10.0, 10.1], direction="lower")
    assert reg["verdict"] == "REGRESSION"
    neu = evaluate_abba([10.0, 10.05], [9.99, 10.03], direction="lower")
    assert neu["verdict"] == "NEUTRAL"
    inc = evaluate_abba([10.0, 11.0], [8.0, 8.1], direction="lower")
    assert inc["verdict"] == "INCONCLUSIVE" and inc["noise_pct"] > 5.0
    hi = evaluate_abba([100.0, 101.0], [120.0, 121.0], direction="higher")
    assert hi["verdict"] == "WIN"
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Symmetric paired ABBA benchmark runner for Bamyanggang")
    parser.add_argument("--self-test", action="store_true", help="Run built-in parser and ABBA math unit tests")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), help="Built-in Bamyanggang CLI metric preset")
    parser.add_argument("--regex", help="Custom regex with 1 float capture group")
    parser.add_argument("--unit", default="ms", help="Metric unit label (default: ms)")
    parser.add_argument("--direction", choices=("lower", "higher"), help="Whether lower or higher is better")
    parser.add_argument("--label", help="Metric display label")
    parser.add_argument("--base-cmd", help="Shell command for Baseline (A)")
    parser.add_argument("--cand-cmd", help="Shell command for Candidate (B)")
    parser.add_argument("--base-name", default="Baseline", help="Display name for A")
    parser.add_argument("--cand-name", default="Candidate", help="Display name for B")
    parser.add_argument("--compare-no-nax", action="store_true",
                        help="Compare Simulated M1-M4 (BAMYANGGANG_NO_NAX=1) as A vs Native host GPU as B")
    parser.add_argument("--cmd", help="Single shell command used with --compare-no-nax")
    parser.add_argument("--cycles", type=int, default=1, help="Number of ABBA quartets (default: 1 => A1,B1,B2,A2)")
    parser.add_argument("--cooldown", type=float, default=1.0, help="Cooldown seconds between runs (default: 1.0)")
    parser.add_argument("--max-noise", type=float, default=5.0, help="Max allowed noise %% before INCONCLUSIVE (default: 5.0)")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.preset:
        p = PRESETS[args.preset]
        regex = args.regex or p["regex"]
        unit = p["unit"] if args.unit == "ms" else args.unit
        direction = args.direction or p["direction"]
        label = args.label or p["label"]
    else:
        if not args.regex:
            parser.error("Specify either --preset or --regex.")
        regex = args.regex
        unit = args.unit
        direction = args.direction or "lower"
        label = args.label or "metric"

    base_env: dict[str, str] = {}
    cand_env: dict[str, str] = {}
    if args.compare_no_nax:
        if not args.cmd:
            parser.error("--compare-no-nax requires --cmd.")
        base_cmd = args.cmd
        cand_cmd = args.cmd
        base_env = {"BAMYANGGANG_NO_NAX": "1"}
        base_name = "Simulated M1-M4 (NO_NAX=1)" if args.base_name == "Baseline" else args.base_name
        cand_name = "Native Host GPU" if args.cand_name == "Candidate" else args.cand_name
    else:
        if not args.base_cmd or not args.cand_cmd:
            parser.error("Specify --base-cmd and --cand-cmd (or --compare-no-nax --cmd).")
        base_cmd, cand_cmd = args.base_cmd, args.cand_cmd
        base_name, cand_name = args.base_name, args.cand_name

    host = probe_host()
    for w in host["warnings"]:
        print(f"[WARN] {w}", file=sys.stderr)

    a_samples: list[float] = []
    b_samples: list[float] = []
    schedule = [("A", base_cmd, base_env), ("B", cand_cmd, cand_env), ("B", cand_cmd, cand_env), ("A", base_cmd, base_env)]
    for cycle in range(args.cycles):
        for step_idx, (side, cmd, env_ov) in enumerate(schedule):
            tag = f"C{cycle + 1}-{side}{1 if step_idx in (0, 1) else 2}"
            print(f"[RUN] {tag} ({base_name if side == 'A' else cand_name})...", file=sys.stderr, flush=True)
            out = run_command(cmd, env_ov)
            val = parse_metric(out, regex)
            print(f"      -> {val:.4f} {unit}", file=sys.stderr, flush=True)
            (a_samples if side == "A" else b_samples).append(val)
            if args.cooldown > 0:
                time.sleep(args.cooldown)

    stats = evaluate_abba(a_samples, b_samples, direction=direction, max_noise_pct=args.max_noise)
    if args.json:
        print(json.dumps({"label": label, "unit": unit, "host": host, "stats": stats}, indent=2))
    else:
        print(render_markdown(label, unit, base_name, cand_name, stats, host))

    return 0 if stats["verdict"] in ("WIN", "NEUTRAL") else 2


if __name__ == "__main__":
    raise SystemExit(main())
