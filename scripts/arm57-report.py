"""Summarize arm57-phone.py trials. Pair on group before aggregating."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median

METRICS = ("load", "first", "open_first", "tps", "elapsed")
ENGINES = ("ref", "base", "opt")
COMPARISONS = (("opt", "ref"), ("opt", "base"), ("base", "ref"))
MODELS = ("qwen", "lfm", "smol")
CASES = ("short", "memo", "sequence")


def stats(rows):
    return {k: round(median(row[k] for row in rows), 3) for k in METRICS} if rows else {}


def match(a, b):
    if a["n"] != b["n"]:
        return "different_prompt_length"
    if a["ended"] or b["ended"] or a["generated"] != a["limit"] or b["generated"] != b["limit"]:
        return "early_stop"
    if not (a["full"] and b["full"]):
        return "ineligible"
    if a["sha256"] != b["sha256"]:
        return "different_text"
    if "logits_hash" in a and "logits_hash" in b:
        if len(a["logits_hash"]) != 2 or a["logits_hash"] != b["logits_hash"]:
            return "different_logits"
    return "matched"


def compare(groups, x, y):
    pairs = [(g[x], g[y]) for g in groups if x in g and y in g]
    good = [(a, b) for a, b in pairs if match(a, b) == "matched"]
    out = dict(pairs=len(pairs), status=dict(Counter(match(*p) for p in pairs)),
               matched=len(good), groups=[a["group"] for a, b in good])
    if good:
        out[x] = stats([a for a, b in good])
        out[y] = stats([b for a, b in good])
        for key in ("tps", "open_first", "first"):
            deltas = [100 * (a[key] / b[key] - 1) for a, b in good]
            wins = sum((d > 0 if key == "tps" else d < 0) for d in deltas)
            out[key+"_paired_pct"] = round(median(deltas), 2)
            out[key+"_wins"] = wins
    return out


def summarize(rows):
    groups = defaultdict(dict)
    cases = defaultdict(list)
    for r in rows:
        idx = r["group"]
        if r["engine"] in groups[idx]:
            raise ValueError("duplicate engine per group")
        if r["rc"]:
            continue
        if any(not math.isfinite(r[k]) or r[k] <= 0 for k in ("load", "first", "elapsed")):
            raise ValueError("invalid timings")
        if not r["battery"] or min(r["battery"]) <= 0 or max(r["battery"]) >= 420:
            raise ValueError("invalid thermal data")
        if r["end"] < r["start"]:
            raise ValueError("invalid trial clock")
        if r["full"]:
            assert abs((r["elapsed"]-r["first"])*r["tps"] - 1000*(r["generated"]-1)) < .001
        if r["engine"] != "ref":
            assert r["accelerator_calls"] and all(int(n)==0 for n in r["accelerator_calls"])
        groups[idx][r["engine"]] = r
    for g in groups.values():
        key, = {(r["model"], r["case"]) for r in g.values()}
        cases[key].append(g)
    valid = [r for r in rows if not r["rc"]]
    temps = [t/10 for r in rows for t in r["battery"]]
    report = dict(success=len(valid), failed=len(rows)-len(valid),
                  full=sum(r["full"] for r in valid),
                  complete_triplets=sum(len(g)==3 for g in groups.values()),
                  first_c=temps[0], last_c=temps[-1], max_c=max(temps),
                  thermal_status=sorted(set(r["thermal"] for r in rows if r["thermal"] is not None)),
                  wall_end=rows[-1]["end"], results={})
    for model in MODELS:
        for case in CASES:
            if (model, case) not in cases:
                continue
            gs = cases[model, case]
            result = {}
            for e in ENGINES:
                rr = [g[e] for g in gs if e in g]
                eligible = [r for r in rr if r["full"]]
                result[e] = dict(trials=len(rr), full=len(eligible),
                                 prompt=sorted(set(r["n"] for r in rr)),
                                 variants=len(set(r["sha256"] for r in rr)),
                                 generated=sorted(set(r["generated"] for r in rr)),
                                 median=stats(eligible), samples=[r["group"] for r in eligible],
                                 ttft_range=[round(f(r["first"] for r in eligible)) for f in (min,max)] if eligible else [],
                                 text=list(dict.fromkeys(r["text"] for r in rr)))
            for x, y in COMPARISONS:
                result[f"{x}_{y}"] = compare(gs, x, y)
            report["results"][f"{model}/{case}"] = result
    for x, y in COMPARISONS:
        name = f"{x}_{y}"
        counts = Counter()
        for case in report["results"].values():
            counts.update(case[name]["status"])
        report[name] = dict(counts)
    return report


def tables(report):
    lines = ["# Paired phone results", "",
             "Times are medians in milliseconds. Decode uses tokens per second after the first token. "
             "Each row compares only paired, full-budget runs with the same prompt length and visible output. "
             "ML2 against ML2 additionally requires the same prefill and decode score hashes. "
             "Percent changes are medians of within-pair ratios. Negative latency changes and positive decode changes favor the first column's engine.", ""]
    for x, y in COMPARISONS:
        name = f"{x}_{y}"
        labels = {"opt": "ML2 on", "base": "ML2 off", "ref": "llama.cpp"}
        lines += [f"## {labels[x]} / {labels[y]}", "",
                  "| Model and case | Matched / paired | Load | TTFT | Load + TTFT | Decode | Load + TTFT change | Decode change |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for case, result in report["results"].items():
            p = result[name]
            row = [case, f"{p['matched']} / {p['pairs']}"]
            if p["matched"]:
                for k in ("load", "first", "open_first", "tps"):
                    digits = 2 if k == "tps" else 0
                    row.append(f"{p[x][k]:.{digits}f} / {p[y][k]:.{digits}f}")
                row.extend(f"{p[k+'_paired_pct']:+.1f}%" for k in ("open_first", "tps"))
            else:
                row.extend(["-"]*6)
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    lines.extend(["## All complete outputs by engine", "",
                  "These descriptive rows include different text. Speed ratios require matched pairs. "
                  "The range shows time to first token after loading. The final column counts distinct visible answers, including early stops.", "",
                  "| Case | Engine | Prompt | Full / trials | Load | TTFT | TTFT range | Load + TTFT | Decode | Outputs |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for key, result in report["results"].items():
        for engine in ENGINES:
            e = result[engine]
            if not e["full"]:
                continue
            m = e["median"]
            lines.append(f"| {key} | {labels[engine]} | {','.join(map(str,e['prompt']))} | "
                         f"{e['full']} / {e['trials']} | {m['load']:.0f} | {m['first']:.0f} | "
                         f"{e['ttft_range'][0]} to {e['ttft_range'][1]} | {m['open_first']:.0f} | "
                         f"{m['tps']:.2f} | {e['variants']} |")
    return "\n".join(lines)+"\n"



def chronological(rows):
    lines = ["# Changes over the 20-minute window", "",
             "Each cell uses the start time of an eligible request. Values are medians for minutes 0-10 / 10-20. "
             "Different prompts, scheduling, storage cache and heat share one phone. "
             "These splits expose variation and cannot isolate thermal throttling. "
             "Rows include all full-budget results within each engine, including text that differs between engines.", "",
             "| Workload | Engine | Requests | TTFT, ms | Open + first, ms | Decode, tokens/s |",
             "|---|---|---:|---:|---:|---:|"]
    for model in MODELS:
        for case in CASES:
            for engine in ENGINES:
                rr = [r for r in rows if r.get("full") and
                      (r["model"], r["case"], r["engine"]) == (model, case, engine)]
                if not rr:
                    continue
                cells = [f"{model}/{case}", {"ref":"llama.cpp","base":"ML2 off","opt":"ML2 on"}[engine]]
                halves = [[r for r in rr if lo <= r["start"] < lo+600] for lo in (0,600)]
                cells.append(" / ".join(str(len(h)) for h in halves))
                for k in ("first","open_first","tps"):
                    digits = 2 if k == "tps" else 0
                    cells.append(" / ".join(f"{stats(h)[k]:.{digits}f}" if h else "-" for h in halves))
                lines.append("| " + " | ".join(cells) + " |")
    lines += ["","## Qwen3-1.7B short prompt by repetition","",
              "Time to first token in milliseconds after model opening. Each group uses a new process for each configuration.", "",
              "| Group | First trial, s | Engine order | llama.cpp | ML2 off | ML2 on |",
              "|---:|---:|---|---:|---:|---:|"]
    by_group = defaultdict(dict)
    for row in rows:
        if row["model"]=="qwen" and row["case"]=="short" and row.get("full"):
            by_group[row["group"]][row["engine"]] = row
    for idx, group in by_group.items():
        times = [f"{group[e]['first']:.0f}" if e in group else "-" for e in ENGINES]
        lines.append(f"| {idx} | {min(r['start'] for r in group.values()):.0f} | "
                     + " then ".join(group) + " | " + " | ".join(times) + " |")
    return "\n".join(lines)+"\n"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    raw = (args.run/"trials.jsonl").read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    report = summarize(rows)
    report["trials_sha256"] = hashlib.sha256(raw).hexdigest()
    print({k:v for k,v in report.items() if k != "results"})
    if args.preview:
        print(tables(report).split("## All complete")[0])
    else:
        meta = json.loads((args.run/"meta.json").read_text())
        if meta["status"] != "completed" or meta["seconds"] < 1199:
            raise ValueError("incomplete run")
        (args.run/"summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        (args.run/"TABLES.md").write_text(tables(report), encoding="utf-8")
        (args.run/"WINDOWS.md").write_text(chronological(rows), encoding="utf-8")
