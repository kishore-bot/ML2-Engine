"""Capture framed summaries and score the frozen Phase 62 English documents offline."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
from statistics import median
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "evaluation/phase62"
LEX = runpy.run_path(str(Path(__file__).with_name("qualify-summaries.py")))
TAGS = {"date", "revision", "negation", "quantity", "late", "distractor"}
FORMATS = ("plain", "markdown", "extracted")
MODELS = ("smol", "lfm", "qwen")
HASHES = json.loads((ROOT / "docs/measurements/arm57/run/meta.json").read_text(encoding="utf8"))["hashes"]
MAX_FRAME = 1 << 20
CORPUS_SHA256 = "9465723ab37a79449b6f9c0b750398d19cc104b3148b7266e4128547e9f1fe07"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_lines(path):
    return [json.loads(line, object_pairs_hook=LEX["unique_keys"])
            for line in path.read_text(encoding="utf8").splitlines()]


def evidence(doc):
    spans = []
    for f in doc["facts"]:
        quote = f["evidence"]
        if (not quote.strip() or doc["text"].count(quote) != 1 or not f["claim"].strip()
                or not isinstance(f["anchors"], list) or not f["anchors"]
                or any(not a.strip() or a not in quote for a in f["anchors"])):
            raise ValueError(f"bad evidence or anchors for {doc['id']}")
        start = doc["text"].encode().index(quote.encode())
        spans.append([start, start + len(quote.encode())])
    return spans


def corpus():
    docs = []
    seen = set()
    for fmt in FORMATS:
        for i, d in enumerate(load_lines(DATA / (fmt + ".jsonl")), 1):
            text, tags = d["text"], set(d["tags"])
            key = LEX["phrase"](text)
            if (d["format"] != fmt or d["id"] != f"{fmt[0]}{i:02d}" or key in seen
                    or not tags or not tags <= TAGS or not d["traps"]
                    or any(not trap.strip() or trap not in text for trap in d["traps"])
                    or not 2 <= len(d["facts"]) <= 3):
                raise ValueError(f"invalid or duplicate document {d['id']}")
            evidence(d)
            if "late" in tags and all(3 * text.index(f["evidence"]) < 2 * len(text) for f in d["facts"]):
                raise ValueError(f"no final-third evidence in {d['id']}")
            seen.add(key)
            docs.append(d)
    if (len(docs) < 50 or {d["format"] for d in docs} != set(FORMATS)
            or {tag for d in docs for tag in d["tags"]} != TAGS):
        raise ValueError("incomplete held-out corpus")
    if sha(canonical(docs).encode()) != CORPUS_SHA256:
        raise ValueError("changed Phase 62 corpus")
    return docs


def sections(text, cap):
    """Keep original UTF-8 offsets. Skip blank-only chunks the CLI cannot summarize."""
    if not 4 <= cap <= MAX_FRAME or not text.strip():
        raise ValueError("invalid section size or blank document")
    buf = text.encode()
    start = 0
    while start < len(buf):
        end = min(start + cap, len(buf))
        if end < len(buf):
            for sep in (b"\n\n", b"\n", b". ", b" "):
                at = buf.rfind(sep, start + cap // 2, end)
                if at >= 0:
                    end = at + len(sep)
                    break
            while buf[end] & 0xc0 == 0x80:
                end -= 1
        part = buf[start:end]
        if part.decode().strip():
            yield start, part
        start = end


def inputs(docs, cap):
    return [(d["id"], start, data) for d in docs for start, data in sections(d["text"], cap)]


def payload(parts):
    return b"".join(struct.pack("<I", len(data)) + data for _, _, data in parts)


def citations(data, spans, offset):
    previous, quotes, merged = 0, [], []
    for a, b in spans:
        if not previous <= a < b <= len(data):
            raise ValueError("invalid source range")
        quote = data[a:b].decode()
        quotes.append(quote if quote.endswith((".", "!", "?")) else quote + ".")
        merged.append([offset + a, offset + b])
        previous = b
    if not quotes:
        raise ValueError("missing extract citations")
    return " ".join(quotes), merged


def decode(parts, stdout, stderr, model, tokens):
    log = stderr.decode().replace("\r\n", "\n")
    digest = HASHES[model + ".gguf"]
    if re.findall(r"^load_ms=[\d.]+ sha256=(\w+)$", log, re.M) != [digest]:
        raise ValueError("incorrect checkpoint")
    modes = re.findall(r"^summary_mode=(\w+)$", log, re.M)
    audits = [json.loads(line.split("=", 1)[1], object_pairs_hook=LEX["unique_keys"])
              for line in log.splitlines() if line.startswith("ml2_summary_audit=")]
    rows, pos = [], 0
    for i, ((doc, start, data), mode, r) in enumerate(zip(parts, modes, audits, strict=True)):
        if pos + 4 > len(stdout):
            raise ValueError("missing answer")
        size, = struct.unpack_from("<I", stdout, pos)
        pos += 4
        if not size or pos + size > len(stdout):
            raise ValueError("empty or truncated answer")
        answer = stdout[pos:pos + size].decode()
        pos += size
        if (r["version"] != 1 or r["index"] != i or r["model_sha256"] != digest
                or r["source_sha256"] != sha(data) or r["mode"] != mode or mode not in LEX["MODES"]):
            raise ValueError(f"inconsistent audit at frame {i}")
        excerpt, merged = citations(data, r["extract_spans"], start)
        check_metrics(r, tokens)
        if excerpt != r["extract"] or answer != delivered(r):
            raise ValueError("evidence or checked output mismatch")
        for key in ("version", "index", "model_sha256", "source_sha256"):
            del r[key]
        r.update(id=doc, section=[start, start + len(data)], extract_spans=merged)
        rows.append(r)
    if pos != len(stdout):
        raise ValueError("extra frame data")
    return rows


def check_metrics(r, tokens):
    if (not isinstance(r["ended"], bool)
            or not 0 < r["raw_ready_ms"] <= r["delivered_ms"] < math.inf
            or not 0 <= r["generated"] <= tokens or r["prompt_tokens"] < 1
            or (not r["ended"] and r["generated"] != tokens)
            or not 1 <= r["threads"] <= 8
            or (r["first_token_ms"] is not None and
                not 0 <= r["first_token_ms"] <= r["raw_ready_ms"])
            or (r["mode"] == "generated" and r["raw"].strip() != r["proposed"])):
        raise ValueError("inconsistent delivery or inference metrics")


def capture(a, docs):
    if not 1 <= a.threads <= 8 or not 1 <= a.tokens < a.context <= 8192:
        raise ValueError("invalid inference budget")
    parts = inputs(docs, a.section_bytes)
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    env.update(ML2_SUMMARY_AUDIT="1", ML2_BACKEND="cpu", ML2_BATCH="32", ML2_TUNE="0",
               ML2_SPLIT_DECODE="1", ML2_MULTI_TOKEN="1", ML2_PLACEMENT="os", ML2_SCHEDULE="dynamic")
    binary = a.binary.resolve()
    digest = sha(binary.read_bytes())
    # The process receives text alone. No annotations, IDs or expected answers.
    result = subprocess.run([binary, a.model, "summarize", "@frames",
                             str(a.tokens), str(a.threads), str(a.context)], input=payload(parts),
                            capture_output=True, env=env, timeout=a.timeout, check=True)
    if sha(binary.read_bytes()) != digest:
        raise ValueError("executable changed during capture")
    rows = decode(parts, result.stdout, result.stderr, a.checkpoint, a.tokens)
    return dict(version=1, corpus_sha256=sha(canonical(docs).encode()),
                binary_sha256=digest, model_sha256=HASHES[a.checkpoint + ".gguf"],
                checkpoint=a.checkpoint, threads=a.threads, tokens=a.tokens, context=a.context,
                section_bytes=a.section_bytes, rows=rows)


def delivered(row):
    return row["extract"] if row["mode"] == "source_extract" else row["proposed"]


def merge(rows):
    """Preserve section order and only attach citations to verbatim source extracts."""
    text, references = [], []
    for row in rows:
        text.append(delivered(row))
        if row["mode"] == "source_extract":
            references.extend(row["extract_spans"])
    return "\n".join(text), references


def screen(doc, text):
    source = dict(id=doc["id"], document=doc["text"],
                  required=[[LEX["phrase"](v) for v in fact["anchors"]] for fact in doc["facts"]],
                  forbidden=[[LEX["phrase"](v)] for v in doc["traps"]])
    s = LEX["score"](source, text.strip(), "generated")
    return dict(missing_anchors=[i+1 for i in s["missing"]],
                trap_mentions=[doc["traps"][i] for i in s["forbidden"]],
                extra_numbers=s["unsupported_numbers"], concise=s["concise"])


def analyze(run, docs):
    if (run["version"] != 1 or run["corpus_sha256"] != sha(canonical(docs).encode())
            or run["model_sha256"] != HASHES[run["checkpoint"] + ".gguf"]):
        raise ValueError("stale corpus or unverified model")
    groups = {d["id"]: [] for d in docs}
    for r, (name, start, data) in zip(run["rows"], inputs(docs, run["section_bytes"]), strict=True):
        check_metrics(r, run["tokens"])
        if (r["id"] != name or r["section"] != [start, start + len(data)]
                or r["mode"] not in LEX["MODES"] or r["threads"] > run["threads"]
                or r["prompt_tokens"] + run["tokens"] > run["context"]):
            raise ValueError("changed order or section")
        local = [[a-start, b-start] for a, b in r["extract_spans"]]
        if citations(data, local, start)[0] != r["extract"]:
            raise ValueError("citation text drift")
        groups[name].append(r)
    assessments = []
    for d in docs:
        rows = groups[d["id"]]
        answer, refs = merge(rows)
        outputs = {k: "\n".join(r[k] for r in rows) for k in ("raw", "proposed", "extract")}
        outputs["delivered"] = answer
        assessments.append(dict(id=d["id"], modes=[r["mode"] for r in rows],
                                source_evidence=evidence(d), delivered_citations=refs,
                                delivered=answer, first_section_ms=rows[0]["delivered_ms"],
                                all_sections_ms=sum(r["delivered_ms"] for r in rows),
                                screens={k: screen(d, text) for k, text in outputs.items()}))
    return assessments


def summary(run, docs):
    rows = analyze(run, docs)
    summary = dict(documents=len(rows), frames=len(run["rows"]),
                   modes=dict(Counter(r["mode"] for r in run["rows"])),
                   reached_limit=sum(not r["ended"] for r in run["rows"]),
                   median_delivery_ms=median(r["all_sections_ms"] for r in rows),
                   median_raw_ms=median(r["raw_ready_ms"] for r in run["rows"]))
    for stage in rows[0]["screens"]:
        flags = [r["screens"][stage] for r in rows]
        summary[stage] = dict(missing_anchors=sum(len(f["missing_anchors"]) for f in flags),
                              with_trap=sum(bool(f["trap_mentions"]) for f in flags),
                              with_extra_number=sum(bool(f["extra_numbers"]) for f in flags))
    return dict(summary=summary, documents=rows)


def reviews(docs, folder, template=False, worksheet=False):
    """Bind semantic judgments to source and output text, independent of timings."""
    runs = {m: json.loads((folder / (m + ".json")).read_text(encoding="utf8"),
                          object_pairs_hook=LEX["unique_keys"]) for m in MODELS}
    for model, run in runs.items():
        if run["checkpoint"] != model or len(run["rows"]) != len(docs):
            raise ValueError("expected one unsplit output per document per checkpoint")
        analyze(run, docs)
    if len({(r["tokens"], r["context"], r["threads"], r["section_bytes"], r["binary_sha256"])
            for r in runs.values()}) != 1:
        raise ValueError("mixed configurations")
    judgments = [] if template or worksheet else [
        row for fmt in FORMATS for row in load_lines(folder / f"review-{fmt}.jsonl")]
    if not (template or worksheet) and len(judgments) != len(docs):
        raise ValueError("incomplete review")
    scores, items = {}, []
    usable = {m: [] for m in MODELS}
    for i, doc in enumerate(docs):
        rows = {m: run["rows"][i] for m, run in runs.items()}
        outputs = {m: r["raw"] for m, r in rows.items()}
        outputs.update({m + "_edit": r["proposed"] for m, r in rows.items()
                        if r["mode"] == "edited_generation"})
        extracts = {r["extract"] for r in rows.values()}
        if len(extracts) != 1:
            raise ValueError("inconsistent source extraction")
        outputs["extract"] = extracts.pop()
        modes = {m: r["mode"] for m, r in rows.items()}
        identity = sha(canonical([doc, outputs, modes]).encode())
        if worksheet:
            parts = [f"DOCUMENT {doc['id']}    {identity}", doc["text"], "Required facts"]
            for n, (fact, span) in enumerate(zip(doc["facts"], evidence(doc), strict=True), 1):
                parts.append(f"{n}. {fact['claim']}\n   UTF-8 {span}  {fact['evidence']}")
            for key, text in outputs.items():
                stage = f"raw generation, delivered via {modes[key]}" if key in modes else "candidate"
                parts.append(f"{key}  ({stage})\n{text}")
            items.append("\n\n".join(parts))
            continue
        if template:
            items.append(dict(id=doc["id"], sha256=identity, **{k: None for k in outputs}))
            continue
        j = judgments[i]
        if j["id"] != doc["id"] or j["sha256"] != identity or set(j) != {"id", "sha256", *outputs}:
            raise ValueError(f"stale review for {doc['id']}")
        required = set(range(1, len(doc["facts"]) + 1))
        details = {}
        for key in outputs:
            if not isinstance(j[key], list) or len(j[key]) != 2:
                raise ValueError("expected [covered fact digits, unsupported claim note]")
            digits, note = j[key]
            if (not isinstance(digits, str) or not isinstance(note, str)
                    or digits != "".join(sorted(set(digits))) or not re.fullmatch("[123]*", digits)
                    or not set(map(int, digits)) <= required):
                raise ValueError("invalid fact index or note")
            details[key] = dict(omitted=sorted(required - set(map(int, digits))), error=note)
        for m, mode in modes.items():
            key = {"generated": m, "edited_generation": m + "_edit", "source_extract": "extract"}[mode]
            details[m + "_delivered"] = details[key]
            if mode == "source_extract":
                details[m + "_fallback"] = details[key]
            elif mode == "generated":
                details[m + "_accepted_raw"] = details[key]
            if not details[key]["omitted"] and not details[key]["error"]:
                usable[m].append(rows[m]["delivered_ms"])
        for key, label in details.items():
            s = scores.setdefault(key, Counter(documents=0, facts=0, omissions=0,
                                               with_error=0, complete_without_error=0))
            s.update(documents=1, facts=len(required), omissions=len(label["omitted"]),
                     with_error=int(bool(label["error"])),
                     complete_without_error=int(not label["omitted"] and not label["error"]))
        items.append(dict(id=doc["id"], evidence=evidence(doc), judgments=details))
    if template or worksheet:
        return items
    timings = {m: dict(count=len(times), median_ms=median(times) if times else None)
               for m, times in usable.items()}
    return dict(scores=scores, usable_delivery=timings, documents=items)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("capture")
    p.add_argument("binary", type=Path)
    p.add_argument("checkpoint", choices=MODELS)
    p.add_argument("model", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--context", type=int, default=2048)
    p.add_argument("--section-bytes", type=int, default=MAX_FRAME)
    p.add_argument("--document", help="single document ID for a diagnostic run")
    p.add_argument("--timeout", type=int, default=3600)
    sub.add_parser("score").add_argument("run", type=Path)
    p = sub.add_parser("review")
    p.add_argument("folder", type=Path)
    export = p.add_mutually_exclusive_group()
    export.add_argument("--template", action="store_true")
    export.add_argument("--worksheet", action="store_true")
    args = parser.parse_args()
    docs = corpus()
    if args.command == "capture":
        if args.document:
            docs = [doc for doc in docs if doc["id"] == args.document]
            if not docs:
                parser.error("unknown document ID")
        result = capture(args, docs)
        if args.document:
            result["diagnostic_id"] = args.document
    elif args.command == "review":
        result = reviews(docs, args.folder, args.template, args.worksheet)
        if args.worksheet:
            print(("\n\n" + "=" * 76 + "\n\n").join(result))
            return
        if args.template:
            for item in result:
                print(canonical(item))
            return
    else:
        run = json.loads(args.run.read_text(encoding="utf8"), object_pairs_hook=LEX["unique_keys"])
        if "diagnostic_id" in run:
            docs = [doc for doc in docs if doc["id"] == run["diagnostic_id"]]
        result = summary(run, docs)
    print(canonical(result))


if __name__ == "__main__":
    main()
