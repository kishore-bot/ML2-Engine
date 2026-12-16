# Phase 62 — Document quality

**Status** — All three checkpoints ran on the same 51 English documents at 96 and 48 output tokens. The reviews are model-assisted and provisional. Independent human review, physical Android timings and the [numerical investigation](PHASE_60.md) remain open. No checkpoint or output budget has been promoted.

## Findings

**Qwen at 96 tokens delivered 19 complete answers without a flagged error out of 51.** The checker reduced answers with unsupported claims from 24 to 15, while omissions rose from 19 to 34 facts. For [e07](../evaluation/phase62/extracted.jsonl#L7) Qwen correctly stated the revised deadline and the ban on email copies. The checker replaced it with an excerpt that dropped the ban. Six complete Qwen answers lost required information this way. Three other answers became complete and free of flagged errors.

Each row covers 51 documents. Omissions count missing required facts out of 116. Errors count answers containing at least one unsupported claim or contradiction. Complete answers convey every required fact without a flagged error. Each pair reads **raw → delivered**. The token limit column counts generations without an end marker at the cap.

| Output cap | Checkpoint | Omissions | Errors | Complete | Hit token limit |
|---|---|---:|---:|---:|---:|
| [96](../evaluation/phase62/budget-96) | SmolLM2 135M | 54 → 60 | 30 → 5 | 17 → 8 | 26 |
| 96 | LFM2.5 1.2B | 30 → 47 | 38 → 18 | 9 → 8 | 0 |
| 96 | Qwen3 1.7B | 19 → 34 | 24 → 15 | 22 → 19 | 0 |
| [48](../evaluation/phase62/budget-48) | SmolLM2 135M | 93 → 58 | 22 → 3 | 1 → 9 | 49 |
| 48 | LFM2.5 1.2B | 30 → 48 | 38 → 15 | 9 → 9 | 5 |
| 48 | Qwen3 1.7B | 31 → 47 | 22 → 10 | 19 → 15 | 18 |

### Which answers reached the caller?

Each cell shows **complete answers / answers delivered through that route**. The denominator changes with the checker. Scoring the shared extractor alone on all 51 documents gave 60 omissions, one answer with a factual error and nine complete answers. The review JSON reports omissions and errors separately for each route.

| Cap | Checkpoint | Unedited generation | Accepted edit | Fallback excerpt | Median delivery, all (ms) | Median delivery, complete (ms) |
|---|---|---:|---:|---:|---:|---:|
| 96 | Smol | 0 / 1 | 0 / 3 | 8 / 47 | 2,080 | 1,846 |
| 96 | LFM | 2 / 20 | 1 / 1 | 5 / 30 | 3,563 | 3,195 |
| 96 | Qwen | 12 / 29 | 2 / 3 | 5 / 19 | 4,529 | 4,538 |
| 48 | Smol | — | 0 / 2 | 9 / 49 | 1,337 | 1,311 |
| 48 | LFM | 2 / 17 | 1 / 1 | 6 / 33 | 3,365 | 3,347 |
| 48 | Qwen | 9 / 19 | — | 6 / 32 | 4,936 | 4,653 |

Timing starts after the frame is read and ends when the checked answer is flushed. It includes prompt formatting, inference and checking. Model loading, input transfer and UI rendering are outside that interval. The complete-only median uses the delivered complete counts above as a provisional measure of time to usable text. Failed answers contribute no usable time. The archives also record first-token and raw-ready times.

These are single observations on an Intel i7-11800H under WSL. Some runs overlapped. The first 96-token Qwen run failed the executable consistency check after a concurrent build. The isolated repeat matched all 51 outputs and supplied the archived timings. Do not use these numbers to rank speed or predict phone latency.

### Source evidence failures

* **Expired instructions.** In [e13](../evaluation/phase62/extracted.jsonl#L13) the extractor drops the expired alert heading. It then presents both 18:40 and 19:10 as the last departure. The current service leaves at 19:10 on weekdays from the west entrance.
* **Late restrictions.** In [e17](../evaluation/phase62/extracted.jsonl#L17) the whole-document extract keeps the draft count of 42 cartons and misses all three final instructions. A [separate Smol run](../evaluation/phase62/split-e17.json) with a 512-token context and 720-byte sections returns four extracts. The merged output recovers 26 cartons and collection on 14 October at the rear gate. It still includes the draft and omits the instruction to leave unlabelled bundles behind. All 12 quoted ranges map back to the source. The merge preserves order and does no cross-section reconciliation.

Keep these examples for evaluation. Develop changes to revision handling and retention of restrictions on separate inputs. Use fresh holdouts for decisions after tuning.

## Corpus and measurements

The [plain text](../evaluation/phase62/plain.jsonl), [Markdown](../evaluation/phase62/markdown.jsonl) and [simulated app exports](../evaluation/phase62/extracted.jsonl) contain 17 synthetic documents each. The 116 required facts have unique supporting quotes within their document. Tags overlap across dates (22 documents), revisions (24), negation (25), quantities (29), distractors (33) and facts supported in the final third (36). These inputs were reserved for evaluation. They do not measure real file parsing or OCR.

The [harness](../scripts/document_quality.py) checks the canonical corpus digest and [checkpoint hashes](measurements/arm57/run/meta.json). Only source text enters the framed CPU session. Each checkpoint uses its existing summary prompt, four threads, batch 32, dynamic scheduling, OS placement, tuning off and 2,048 context tokens. Each run reuses one loaded session across the 51 documents in file order. The 306 whole-document answers exclude the separate split diagnostic.

The [framed CLI](../apps/cli/src/frames.rs) keeps checked answers on stdout. Setting `ML2_SUMMARY_AUDIT=1` for `summarize @frames` also writes raw text, proposed edits, extracts, source ranges and timing to stderr. Keep audit logs private. They include rejected output and source content. The [checker](../apps/cli/src/summary.rs) now ranks sentences on the original lines when filtering retired dates. Previously the filter could flatten lines together. Duplicate sentences retain their distinct positions.

Ranges are half-open UTF-8 byte offsets in the original text. The harness reconstructs every excerpt from these ranges, allowing inserted spaces and terminal punctuation. Only delivered excerpts contribute citations. Required-fact evidence is recorded separately. The section splitter prefers paragraphs, lines, sentence breaks and spaces before splitting at a UTF-8 boundary. It skips blank sections. The byte cap cannot guarantee that a section fits a model's token context. Reduce it if needed. The offline tests also cover a multibyte input exceeding the 1 MiB frame limit.

## Reproduce the review

Run from the repository root with Python 3.11 or later. The archived runs need no models. Substitute `budget-48` for the shorter comparison.

~~~sh
mkdir -p target/quality
data=evaluation/phase62/budget-96
python3 -B scripts/document_quality.py review "$data" > target/quality/results.json
python3 -B scripts/document_quality.py score "$data/qwen.json" > target/quality/screen.json
python3 -B scripts/document_quality.py score evaluation/phase62/split-e17.json > target/quality/split.json
python3 -B scripts/document_quality.py review "$data" --worksheet > target/quality/worksheet.txt
python3 -B scripts/document_quality.py review "$data" --template > target/quality/template.jsonl
python3 -B -m unittest discover -s scripts -p test_document_quality.py
~~~

Use the worksheet to compare each candidate with the entire document. Credit a required fact only when its meaning, scope and qualifiers survive. Accept faithful paraphrases. Record the digits of the covered facts in order, starting at 1. Mark unsupported or contradictory assertions in the note, including those outside the required facts. A missing fact alone counts as an omission. For example, `["13",""]` covers facts 1 and 3, omits fact 2 and flags no error. The lexical screen flags missing phrases, distractors and extra numbers for inspection. It cannot resolve negation or establish factuality.

For a separate review, copy the three model JSON files into a new folder. Fill in the template for raw answers, accepted edits and the shared excerpt. Preserve IDs and hashes. Split completed rows in order into `review-plain.jsonl`, `review-markdown.jsonl` and `review-extracted.jsonl` by the p, m and e ID prefixes. Run `review` on that folder. It checks the configuration and binds judgments to the source, candidate texts and delivery modes. The archived review reused identical answers across budgets and reassessed changed ones.

## Capture fresh outputs

Set the three model paths to the matching GGUF files. The following Bash commands keep new runs separate from the archive. Repeat in a new directory with `--tokens 48` for the second budget.

~~~sh
cargo build --release --locked -p ml2
out=target/quality/new-96
mkdir -p "$out"
cp "${CARGO_TARGET_DIR:-target}/release/ml2" "$out/ml2"
python3 -B scripts/document_quality.py capture "$out/ml2" smol "$ML2_SMOL" > "$out/smol.json"
python3 -B scripts/document_quality.py capture "$out/ml2" lfm "$ML2_LFM" > "$out/lfm.json"
python3 -B scripts/document_quality.py capture "$out/ml2" qwen "$ML2_QWEN" > "$out/qwen.json"
python3 -B scripts/document_quality.py review "$out" --worksheet > "$out/worksheet.txt"
python3 -B scripts/document_quality.py review "$out" --template > "$out/template.jsonl"
python3 -B scripts/document_quality.py capture "$out/ml2" smol "$ML2_SMOL" \
  --document e17 --section-bytes 720 --context 512 > "$out/split-e17.json"
~~~
