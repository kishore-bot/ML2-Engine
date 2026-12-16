#!/usr/bin/env python3
"""Evaluate the ML2 CPU summarize route on held-out English JSONL.

Each line needs id, document, required and forbidden. A required entry can be
a list of equivalent phrases. Use full facts including units or dates.
Example:
{"id":"memo","document":"A storm delayed opening until 9 May.","required":[["9 May","May 9"],"storm"],"forbidden":["8 May"]}

Supply only unseen material. The caller owns train/test separation. Exact
phrase and numeral checks cannot establish entailment. Review summaries before
deployment. --smoke allows small exploratory runs and never qualifies them.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import unicodedata

MODES = ("generated", "edited_generation", "source_extract")
MIN_DOCS = 50
# Match a complete decimal, date, time or range instead of matching fragments.
NUMBER = re.compile(
    r"[+-]?(?:[$\u00a3\u20ac\u20b9][ ]*)?[+-]?(?:\d{1,3}(?:,\d{3})+|\d+|(?=\.\d))"
    r"(?:\.\d+)?(?:[eE][+-]?\d+)?(?:[-/:]\d+)*(?:[ ]*%)?")
ATOM = re.compile(NUMBER.pattern + r"|[^\W\d_]+", re.UNICODE)


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold()
                    .replace("\u2212", "-").replace("\u2013", "-").split())


def numbers(text):
    return {m.group().replace(",", "").replace(" ", "") for m in NUMBER.finditer(normalize(text))}


def phrase(text):
    return " " + " ".join(ATOM.findall(normalize(text))) + " "


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def corpus(data):
    seen_ids, seen_docs, docs = set(), set(), []
    for line, raw in enumerate(data.decode("utf-8").splitlines(), 1):
        d = json.loads(raw, object_pairs_hook=unique_keys)
        if not isinstance(d, dict) or set(d) != {"id", "document", "required", "forbidden"}:
            raise ValueError(f"line {line}: expected id, document, required and forbidden")
        name, text = d["id"], d["document"]
        if (not all(isinstance(x, str) and normalize(x) for x in (name, text))
                or len(text.encode()) > 1048576 or text == "@frames"
                or not isinstance(d["required"], list) or not d["required"]
                or not isinstance(d["forbidden"], list)):
            raise ValueError(f"line {line}: invalid document or fact lists")
        key = " ".join(re.findall(r"[^\W_]+", normalize(text)))
        if not key or key in seen_docs or normalize(name) in seen_ids:
            raise ValueError(f"line {line}: empty or duplicate document or ID")
        seen_docs.add(key)
        seen_ids.add(normalize(name))
        source = phrase(text)
        for field in ("required", "forbidden"):
            groups = []
            for entry in d[field]:
                alts = entry if isinstance(entry, list) else [entry]
                if not alts or any(not isinstance(v, str) or not phrase(v).strip() for v in alts):
                    raise ValueError(f"line {line}: invalid fact")
                group = [phrase(v) for v in alts]
                if field == "required" and not any(v in source for v in group):
                    raise ValueError(f"line {line}: no source form for a required fact")
                groups.append(group)
            d[field] = groups
        docs.append(d)
    if not docs:
        raise ValueError("empty corpus")
    return docs


def score(doc, answer, mode):
    if mode not in MODES:
        raise ValueError("unknown summary mode")
    text = phrase(answer)
    missing = [i for i, group in enumerate(doc["required"]) if not any(v in text for v in group)]
    forbidden = [i for i, group in enumerate(doc["forbidden"]) if any(v in text for v in group)]
    extra = sorted(numbers(answer) - numbers(doc["document"]))
    concise = 0 < len(answer.split()) <= 64 and answer.endswith((".", "!", "?"))
    return dict(id=doc["id"], mode=mode, answer=answer, missing=missing,
                forbidden=forbidden, unsupported_numbers=extra, concise=concise,
                passed=concise and not (missing or forbidden or extra))


def evaluate(docs, stdout, stderr, smoke=False):
    modes = re.findall(r"^summary_mode=(\w+)$", stderr, re.M)
    models = re.findall(r"^load_ms=[\d.]+ sha256=([0-9a-f]{64})$", stderr, re.M)
    if len(modes) != len(docs) or len(models) != 1:
        raise ValueError("missing or ambiguous summary mode or model digest")
    rows, cursor = [], 0
    for doc, mode in zip(docs, modes):
        if cursor + 4 > len(stdout):
            raise ValueError("missing output frame")
        size, = struct.unpack_from("<I", stdout, cursor)
        cursor += 4
        if cursor + size > len(stdout):
            raise ValueError("truncated output")
        rows.append(score(doc, stdout[cursor:cursor+size].decode("utf-8").strip(), mode))
        cursor += size
    if cursor != len(stdout):
        raise ValueError("unexpected extra output")
    counts = Counter(row["mode"] for row in rows)
    passed = Counter(row["mode"] for row in rows if row["passed"])
    product = not smoke and len(rows) >= MIN_DOCS and sum(passed.values()) == len(rows)
    return dict(model_sha256=models[0], documents=len(rows), minimum=MIN_DOCS, smoke=smoke,
                by_mode={k: {"count": counts[k], "passed": passed[k]} for k in MODES},
                product_lexical_pass=product, model_only_lexical_pass=product and
                counts["generated"] == len(rows), rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("binary", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("corpus", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, default=96)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--timeout", type=int, default=3600, help="whole corpus deadline in seconds")
    a = p.parse_args()
    data = a.corpus.read_bytes()
    docs = corpus(data)
    if not a.smoke and len(docs) < MIN_DOCS:
        p.error("provide at least 50 distinct documents or use --smoke")
    if not (1 <= a.threads <= 8 and 1 <= a.tokens < a.context <= 8192 and a.timeout > 0):
        p.error("invalid thread count, token limit, context or timeout")
    command = [a.binary.resolve(), a.model, "summarize", "@frames",
               str(a.tokens), str(a.threads), str(a.context)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ML2_")}
    frames = bytearray()
    for doc in docs:
        raw = doc["document"].encode()
        frames.extend(struct.pack("<I", len(raw)))
        frames.extend(raw)
    result = subprocess.run(command, input=frames, capture_output=True, timeout=a.timeout,
                            env=env, check=True)
    report = evaluate(docs, result.stdout, result.stderr.decode().replace("\r\n", "\n"), a.smoke)
    report.update(corpus_sha256=hashlib.sha256(data).hexdigest(),
                  binary_sha256=hashlib.sha256(a.binary.read_bytes()).hexdigest(),
                  threads=a.threads, tokens=a.tokens, context=a.context)
    print(json.dumps(report, indent=2))
    if not a.smoke and not report["model_only_lexical_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
