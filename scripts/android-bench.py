"""Compare preinstalled Android ML2 and llama.cpp-backed ml-engine on one device."""
import argparse
import hashlib
import json
import re
import shlex
import statistics
import subprocess
import sys
import time


# Keep the guard on Android even if the ADB link drops. No remote files.
GUARD = r"""
sample() {
    t=$(timeout 3 dumpsys battery | awk '/^[[:space:]]*temperature:/ {print $2}')
    case "$t" in ''|*[!0-9]*) echo "battery temperature unavailable" >&2; return 1;; esac
    echo "battery_deci_c=$t" >&2
    [ "$t" -gt 0 ] && [ "$t" -lt "$limit" ]
}
limit=$1
shift
sample || exit 42
"$@" </dev/null &
pid=$!
trap 'kill -KILL "$pid" 2>/dev/null; exit 42' HUP INT TERM
remaining=480
while kill -0 "$pid" 2>/dev/null; do
    remaining=$((remaining - 1))
    [ "$remaining" -gt 0 ] || { kill -KILL "$pid"; wait "$pid"; exit 124; }
    sleep 1
    sample || { kill -KILL "$pid" 2>/dev/null; wait "$pid"; exit 42; }
done
wait "$pid"
"""


# Every isolated ARM case starts from split decode and multi-token prefill.
# Keeping the old CPU cases in the same rotation controls for warm caches.
ARM_FLAGS = ("decode", "gemm", "cache")
ARM_CASES = {
    "split0-multi0": (0, 0, (0, 0, 0)),
    "split1-multi0": (1, 0, (0, 0, 0)),
    "split0-multi1": (0, 1, (0, 0, 0)),
    "split1-multi1": (1, 1, (0, 0, 0)),
    "arm-decode":    (1, 1, (1, 0, 0)),
    "arm-gemm":      (1, 1, (0, 1, 0)),
    "arm-cache":     (1, 1, (0, 0, 1)),
    "arm-all":       (1, 1, (1, 1, 1)),
}


def arm_config(log, expected):
    lines = re.findall(r"^arm_config decode=([01]) gemm=([01]) cache=([01]) l1_bytes=(\d+)$",
                       log, re.M)
    if len(lines) != 1:
        raise ValueError("expected one arm_config line from a current ML2 ARM build")
    *actual, l1 = map(int, lines[0])
    if tuple(actual) != expected:
        raise ValueError(f"ARM configuration mismatch, expected {expected}, got {tuple(actual)}")
    return dict(zip(ARM_FLAGS, actual), l1_bytes=l1)


def parse(engine, stdout, stderr, args):
    # The Windows adb client can translate both streams to CRLF.
    if stdout.endswith(b"\r\n"):
        stdout = stdout.replace(b"\r\n",b"\n")
    stderr = stderr.replace(b"\r\n",b"\n")
    if not stdout.endswith(b"\n") or not stdout[:-1]:
        raise ValueError("missing generated output")
    digest = hashlib.sha256(stdout[:-1]).hexdigest()
    log = stderr.decode("utf-8", "replace")
    temperatures = [int(t) / 10 for t in re.findall(r"^battery_deci_c=(\d+)$", log, re.M)]
    profile = {}
    if engine == "ml2":
        opened = re.search(r"^load_ms=([0-9.]+) sha256=([a-f0-9]{64})$", log, re.M)
        if not opened:
            raise ValueError("missing model load measurement")
        load = float(opened[1])
        profile["model_sha256"] = opened[2]
        if args.isolate:
            if re.findall(r"^ablation=(\w+)$", log, re.M) != [args.disabled]:
                raise ValueError("expected an ablation build with the requested control")
            if not re.search(r"\bweight_bytes_read: 0,", log):
                raise ValueError("unexpected weight streaming")
            profile["disabled"] = args.disabled
        if args.ablate_arm:
            profile["arm_config"] = arm_config(log, args.arm_settings)
        if args.profile:
            for field in ("pool_threads", "pinned_workers", "jobs", "shared_qkv_calls", "logits_hash"):
                counts = [int(n) for n in re.findall(rf"\b{field}: (\d+)", log)]
                if len(counts) != 2:
                    raise ValueError(f"missing phase counters for {field}")
                profile[field] = dict(zip(("prefill", "decode"), counts))
            if any(n != args.threads for n in profile["pool_threads"].values()):
                raise ValueError("worker pool size changed")
        m = re.search(
            r"^Metrics \{ prompt_tokens: (\d+), generated: (\d+), ended: (true|false), "
            r"first_token: Some\(([\d.]+)(ns|\u00b5s|ms|s)\), elapsed: ([\d.]+)(ns|\u00b5s|ms|s),"
            r".*?final_threads: (\d+)\b", log, re.M)
        if not m or int(m[8]) != args.threads:
            raise ValueError("missing ML2 metrics or changed thread count")
        units = {"s": 1000, "ms": 1, "\u00b5s": .001, "ns": .000001}
        prompt, generated, ended = int(m[1]), int(m[2]), m[3] == "true"
        first, elapsed = float(m[4]) * units[m[5]], float(m[6]) * units[m[7]]
    else:
        records = [json.loads(line) for line in log.splitlines()
                   if line.startswith("{") and '"device"' in line]
        r, = records
        if (r["device"] != "CPU" or (r.get("visible_sha256") != digest and not (getattr(args,"legacy_reference",False) and "visible_sha256" not in r)) or r["adaptive"] or r["thermal_budget_changes"]
                or (r["base_threads"], r["batch"], r["context"])
                != (args.threads, args.batch, args.context)):
            raise ValueError("reference digest or configuration mismatch")
        prompt, generated, ended = r["prompt_tokens"], r["generated"], r["end_of_generation"]
        load = r["load_ms"]
        first, elapsed = r["ttft_ms"], r["elapsed_ms"]
    if not temperatures or min(temperatures) <= 0 or max(temperatures) >= args.cutoff or generated != args.tokens or ended or not 0 < first < elapsed:
        raise ValueError("temperature missing, early EOS or insufficient timing data")
    return dict(engine=engine, profile=profile, prompt_tokens=prompt, generated=generated, sha256=digest,
                load_ms=load, ttft_ms=first, elapsed_ms=elapsed, peak_battery_c=max(temperatures),
                post_first_tokens_s=(generated - 1) * 1000 / (elapsed - first))


def run(engine, args):
    if engine == "ml2":
        arm_env = [f"ML2_ARM_TILES={int(args.arm_tiles)}"]
        if args.isolate:
            arm_env.append(f"ML2_DISABLE={args.disabled}")
        if args.ablate_arm:
            arm_env = ["ML2_ARM_TILES=0"] + [
                f"ML2_ARM_{key.upper()}={value}" for key, value in zip(ARM_FLAGS, args.arm_settings)
            ]
        command = ["env", f"ML2_PROFILE={int(args.profile)}", "ML2_SPIN=0", "ML2_GRAPH_SPIN=0",
                   *arm_env, f"ML2_BATCH={args.batch}",
                   f"ML2_MULTI_TOKEN={int(args.multi_token)}",
                   f"ML2_SPLIT_DECODE={int(args.split_decode)}",
                   f"ML2_ATTN_FP32={int(args.attn_fp32)}", args.ml2, args.model, "complete",
                   args.prompt, args.tokens, args.threads, args.context]
    else:
        command = [args.reference, "run", args.model, args.prompt, "--fixed", "--runs", 1,
                   "--top-k", 1, "--tokens", args.tokens, "--threads", args.threads,
                   "--batch", args.batch, "--context", args.context]
    remote = shlex.join(map(str, ["sh", "-c", GUARD, "guard", args.cutoff * 10, *command]))
    result = subprocess.run([args.adb, "-s", args.serial, "shell", "-T", remote],
                            capture_output=True, timeout=600)
    if result.returncode == 42:
        raise RuntimeError("thermal cutoff or invalid battery telemetry")
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace")[-1000:])
    return parse(engine, result.stdout, result.stderr, args)


# Read-only snapshot. An unreadable file must not fail the probe.
PROBE = r"""
echo "battery=$(timeout 3 dumpsys battery 2>/dev/null | awk '/^[[:space:]]*temperature:/ {print $2}')"
for z in /sys/class/thermal/thermal_zone*; do
    echo "zone=$(cat "$z/type" 2>/dev/null) $(cat "$z/temp" 2>/dev/null)"
done
for p in /sys/devices/system/cpu/cpufreq/policy*; do
    echo "policy=${p##*/} $(cat "$p/scaling_max_freq" 2>/dev/null) $(cat "$p/cpuinfo_max_freq" 2>/dev/null)"
done
timeout 3 dumpsys thermalservice 2>/dev/null | grep '^Thermal Status:'
true
"""


def parse_state(text):
    """Temperatures in C, clock limits in kHz. None means not readable."""
    battery = status = None
    zones, policies = {}, {}
    for line in text.splitlines():
        line = line.strip()
        if m := re.fullmatch(r"battery=(\d+)", line):
            battery = int(m[1]) / 10 or None
        elif m := re.fullmatch(r"zone=(\S*cpu\S*) (\d+)", line, re.I):
            # Usually millidegrees, some kernels report whole degrees.
            value = int(m[2]) / (1000 if int(m[2]) >= 1000 else 1)
            if 0 < value < 150:
                zones[m[1]] = max(value, zones.get(m[1], 0))
        elif m := re.fullmatch(r"policy=(policy\d+) (\d+) (\d+)", line):
            policies[m[1]] = dict(scaling_max_freq=int(m[2]), cpuinfo_max_freq=int(m[3]))
        elif m := re.fullmatch(r"Thermal Status: (\d+)", line):
            status = int(m[1])
    return dict(battery_c=battery, cpu_max_c=max(zones.values(), default=None),
                thermal_status=status, policies=policies)


def probe(args):
    result = subprocess.run([args.adb, "-s", args.serial, "shell", "-T", PROBE],
                            capture_output=True, timeout=30, check=True)
    return parse_state(result.stdout.decode("utf-8", "replace"))


def throttled(state):
    """True if any policy is capped, None if no policy was readable."""
    limits = state["policies"].values()
    if not limits:
        return None
    return any(p["scaling_max_freq"] < p["cpuinfo_max_freq"] for p in limits)


def wait_cool(args, read, clock, sleep):
    """Poll until cool. Returns the last snapshot, seconds waited and success."""
    start = clock()
    while True:
        state = read(args)
        battery, cpu = state["battery_c"], state["cpu_max_c"]
        if battery is None:
            raise RuntimeError("invalid battery telemetry")
        # Without CPU zones only the battery can be checked.
        cool = battery < args.cool_battery and (cpu is None or cpu < args.cool_cpu)
        waited = clock() - start
        if cool or waited >= args.cool_timeout:
            print(f"cooldown: waited {waited:.0f} s, battery {battery} C, CPU {cpu} C"
                  + ("" if cool else ", NOT cool, running anyway"), file=sys.stderr)
            return state, round(waited, 1), cool
        sleep(min(args.cool_poll, args.cool_timeout - waited))


def thermal_summary(rows):
    return {case: dict(runs=len(group),
                       throttled=sum(r["throttled"] is True for r in group),
                       unknown=sum(r["throttled"] is None for r in group),
                       not_cooled=sum(not r["cooled"] for r in group))
            for case in sorted({r["case"] for r in rows})
            for group in [[r for r in rows if r["case"] == case]]}


def schedule(args):
    if args.isolate:
        cases = [(name, "ml2", True, True) for name in ("current", "without-" + args.isolate)]
    elif args.ablate_arm:
        cases = [(name, "ml2", split, multi) for name, (split, multi, _) in ARM_CASES.items()]
    elif args.matrix:
        cases = [(f"split{s}-multi{m}", "ml2", s, m)
                 for s in (0, 1) for m in (0, 1)]
    else:
        cases = [("ml2", "ml2", args.split_decode, args.multi_token)]
    cases.append(("reference", "reference", False, False))
    for i in range(args.runs):
        offset = i % len(cases)
        for name, engine, split, multi in cases[offset:] + cases[:offset]:
            trial = argparse.Namespace(**vars(args))
            trial.split_decode, trial.multi_token = split, multi
            if args.isolate:
                trial.disabled = "none" if name == "current" else args.isolate
            if args.ablate_arm and engine == "ml2":
                trial.arm_settings = ARM_CASES[name][2]
            yield i + 1, name, engine, trial


def arm_summary(rows, medians):
    """Keep raw trials, but suppress cache conclusions if the panel budget was unknown."""
    capacities = {r["profile"]["arm_config"]["l1_bytes"] for r in rows
                  if r["engine"] == "ml2" and r["profile"]["arm_config"]["cache"]}
    if 0 in capacities or not capacities:
        status = "unavailable (missing L1 data)"
    elif len(capacities) != 1:
        status = "unavailable (L1 budget changed)"
    else:
        status = "available"
    if status != "available":
        medians.pop("arm-cache", None)
        medians.pop("arm-all", None)

    # Compare each trial with the control from the same round before summarizing.
    by_round = {(r["pair"], r["case"]): r for r in rows}
    rounds = sorted({r["pair"] for r in rows})
    effects = {}
    for name, (split, multi, flags) in ARM_CASES.items():
        if name not in medians or not (split or multi):
            continue
        control = "split1-multi1" if any(flags) else "split0-multi0"
        samples = [(by_round[i, name], by_round[i, control]) for i in rounds]
        effects[name] = dict(
            control=control,
            ttft_reduction_pct=statistics.median(
                100 * (1 - r["ttft_ms"] / b["ttft_ms"]) for r, b in samples),
            decode_gain_pct=statistics.median(
                100 * (r["post_first_tokens_s"] / b["post_first_tokens_s"] - 1) for r, b in samples))
    return dict(cache_measurement=status, l1_bytes=sorted(capacities),
                balanced_rotation=len(rounds) % (len(ARM_CASES) + 1) == 0, paired_effects=effects)


def hardware(args):
    # Restrict collection to public, non-identifying hardware properties.
    probe = """
    echo soc=$(getprop ro.soc.model)
    echo abi=$(getprop ro.product.cpu.abi)
    echo sdk=$(getprop ro.build.version.sdk)
    grep '^Features' /proc/cpuinfo | head -1
    grep '^Cpus_allowed_list' /proc/self/status
    grep -E '^(MemTotal|MemAvailable):' /proc/meminfo
    for f in /sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq /sys/devices/system/cpu/cpu0/cache/index*/size; do
        if [ -r "$f" ]; then echo "$f=$(cat "$f")"; fi
    done
    """
    result = subprocess.run([args.adb, "-s", args.serial, "shell", "-T", probe],
                            capture_output=True, timeout=20, check=True)
    return result.stdout.decode("utf8","replace").splitlines()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("serial", "ml2", "reference", "model", "prompt"):
        p.add_argument("--" + name, required=True)
    for flag in ("multi-token", "split-decode", "attn-fp32", "arm-tiles"):
        p.add_argument("--" + flag, action="store_true")
    p.add_argument("--profile", action="store_true", help="measure ML2 worker use separately from speed runs")
    sweep = p.add_mutually_exclusive_group()
    sweep.add_argument("--isolate", choices=("resident","tokenizer","memory","scratch","qkv","rope","attention"),
                       help="benchmark one runtime change against the full ablation build and reference")
    sweep.add_argument("--matrix", action="store_true", help="rotate all four ML2 kernel choices and reference")
    sweep.add_argument("--ablate-arm", action="store_true",
                       help="rotate eight ML2 CPU configurations and reference (nine rounds by default)")
    p.add_argument("--legacy-reference", action="store_true", help="accept older reference JSON, still verify output matching")
    p.add_argument("--adb", default="adb")
    for name, default in dict(tokens=16, threads=2, batch=32, context=512, runs=None, cutoff=42).items():
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--cool-battery", type=float,
                   help="wait for battery below this many C before each run (default 35, or the cutoff if lower)")
    p.add_argument("--cool-cpu", type=float, default=45, help="wait for CPU thermal zones below this many C")
    p.add_argument("--cool-timeout", type=float, default=600,
                   help="longest wait in seconds, then run anyway and mark it (0 never waits)")
    p.add_argument("--cool-poll", type=float, default=5, help="seconds between temperature reads")
    a = p.parse_args()
    if a.cool_battery is None:
        a.cool_battery = min(35, a.cutoff)
    if not (a.cool_battery > 0 and a.cool_cpu > 0 and a.cool_timeout >= 0 and a.cool_poll > 0):
        p.error("cooldown limits and poll must be positive, timeout not negative")
    if a.runs is None:
        a.runs = len(ARM_CASES) + 1 if a.ablate_arm else (6 if a.isolate else 4)
    if a.isolate:
        if a.multi_token or a.split_decode:
            p.error("--isolate enables both split and multi-token")
        if a.isolate == "attention" and (a.context <= 2048 or a.threads < 2):
            p.error("attention needs a prompt above 2048 positions and two or more threads")
    if a.ablate_arm and (a.multi_token or a.split_decode or a.arm_tiles):
        p.error("--ablate-arm selects split, multi-token and ARM flags for each trial")
    if not all(path.startswith("/") for path in [a.ml2, a.reference, a.model]):
        p.error("provide absolute Android paths")
    if (not a.serial.strip() or not a.prompt.strip() or not 1 <= a.cutoff <= 42
            or min(a.threads, a.batch) < 1 or a.tokens < 2 or a.runs < 2
            or max(a.tokens + 1, a.batch) > a.context):
        p.error("invalid settings (minimum 2 tokens and runs, maximum cutoff 42 C)")
    if a.matrix and (a.multi_token or a.split_decode or a.runs < 5):
        p.error("--matrix requires at least five runs and no manual kernel switches")
    device = hardware(a)
    baseline = None
    ml2_identity = None
    rows = []
    for pair, name, engine, trial in schedule(a):
        before, waited, cooled = wait_cool(trial, probe, time.monotonic, time.sleep)
        row = run(engine, trial)
        after = probe(trial)
        row.update(cool_wait_s=waited, cooled=cooled, state_before=before, state_after=after,
                   throttled=throttled(after))
        if row["throttled"]:
            print(f"throttled: round {pair} ({name}) ended with capped clocks", file=sys.stderr)
        if a.isolate == "attention" and row["prompt_tokens"] <= 2048:
            raise ValueError("prompt too short for parallel attention comparison")
        if engine == "ml2":
            identity = row["profile"]["model_sha256"], row["profile"].get("logits_hash")
            if ml2_identity is not None and identity != ml2_identity:
                raise ValueError(f"ML2 model or score hash changed in round {pair} ({name})")
            ml2_identity = identity
        signature = row["prompt_tokens"], row["generated"], row["sha256"]
        if baseline is not None and signature != baseline:
            raise ValueError(f"parity failed in round {pair} ({name})")
        baseline = signature
        rows.append(dict(pair=pair, case=name, **row))
    medians = {e: {k: statistics.median(r[k] for r in rows if r["case"] == e)
                   for k in ("load_ms", "ttft_ms", "elapsed_ms", "post_first_tokens_s")}
               for e in sorted({r["case"] for r in rows})}
    config = {k: v for k, v in vars(a).items() if k not in ("prompt", "serial", "adb")}
    report = dict(hardware=device, config=config, trials=rows, medians=medians,
                  thermal=thermal_summary(rows))
    if a.ablate_arm:
        report["arm"] = arm_summary(rows, medians)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError) as e:
        sys.exit(f"Benchmark rejected: {e}")

