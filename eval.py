"""Summarize PELM session logs and evaluate downstream task outputs.

Usage:
    python3 eval.py data/smoke/<session>
    python3 eval.py data/                  # recursively evaluates all sessions
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean


NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def cut_before(text: str, stop_words: list[str]) -> str:
    end = len(text)
    for word in stop_words:
        position = text.find(word)
        if 0 <= position < end:
            end = position
    return text[:end]


def normalize_text(text: str) -> str:
    text = re.sub(r"[^\w\s]", "", text.lower())
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def extract_number(text: str) -> float | None:
    marked = re.findall(r"####\s*(%s)" % NUMBER_RE.pattern, text)
    candidates = marked or NUMBER_RE.findall(text)
    if not candidates:
        return None
    return float(candidates[-1].replace(",", ""))


def score_gsm8k(sample: dict) -> float:
    prediction = extract_number(cut_before(str(sample.get("response", "")), ["Question"]))
    reference = extract_number(str(sample.get("reference", "")))
    return 100.0 if prediction is not None and prediction == reference else 0.0


def score_nq(sample: dict) -> tuple[float, float]:
    prediction = normalize_text(cut_before(str(sample.get("response", "")), ["\n", "Answer"]))
    references = sample.get("reference", [])
    if not isinstance(references, list):
        references = [references]
    exact = 0.0
    substring = 0.0
    for reference in references:
        answer = normalize_text(str(reference))
        if prediction == answer:
            return 100.0, 100.0
        if answer and answer in prediction:
            substring = 100.0
    return exact, substring


def ngrams(tokens: list[str], size: int) -> Counter:
    return Counter(tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1))


def fallback_sentence_bleu(prediction: str, reference: str) -> float:
    predicted = WORD_RE.findall(prediction)
    expected = WORD_RE.findall(reference)
    if not predicted:
        return 0.0
    precisions = []
    smooth = 1.0
    for size in range(1, 5):
        predicted_ngrams = ngrams(predicted, size)
        expected_ngrams = ngrams(expected, size)
        total = sum(predicted_ngrams.values())
        matches = sum(min(count, expected_ngrams[item]) for item, count in predicted_ngrams.items())
        if total == 0:
            precisions.append(1.0)
        elif matches == 0:
            smooth *= 2.0
            precisions.append(1.0 / (smooth * total))
        else:
            precisions.append(matches / total)
    brevity_penalty = 1.0 if len(predicted) >= len(expected) else math.exp(1 - len(expected) / len(predicted))
    return 100.0 * brevity_penalty * math.exp(sum(math.log(value) for value in precisions) / 4)


def score_wmt(samples: list[dict]) -> tuple[float | None, str]:
    scores = []
    try:
        from sacrebleu import corpus_bleu

        backend = "sacrebleu"
        for sample in samples:
            prediction = cut_before(str(sample.get("response", "")), ["\n", "English"])
            score = corpus_bleu([prediction], [[str(sample.get("reference", ""))]]).score
            scores.append(float(score))
    except ImportError:
        backend = "builtin_fallback"
        for sample in samples:
            prediction = cut_before(str(sample.get("response", "")), ["\n", "English"])
            scores.append(fallback_sentence_bleu(prediction, str(sample.get("reference", ""))))
    return mean(scores), backend


def f1_overlap(predicted: list[str], expected: list[str], size: int) -> float:
    predicted_ngrams = ngrams(predicted, size)
    expected_ngrams = ngrams(expected, size)
    overlap = sum(min(count, expected_ngrams[item]) for item, count in predicted_ngrams.items())
    predicted_total = sum(predicted_ngrams.values())
    expected_total = sum(expected_ngrams.values())
    if not predicted_total or not expected_total or not overlap:
        return 0.0
    precision = overlap / predicted_total
    recall = overlap / expected_total
    return 2 * precision * recall / (precision + recall)


def lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, 1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(current[-1], previous[index]))
        previous = current
    return previous[-1]


def fallback_rouge(prediction: str, reference: str) -> dict[str, float]:
    predicted = WORD_RE.findall(prediction.lower())
    expected = WORD_RE.findall(reference.lower())
    overlap = lcs_length(predicted, expected)
    if predicted and expected and overlap:
        precision = overlap / len(predicted)
        recall = overlap / len(expected)
        rouge_l = 2 * precision * recall / (precision + recall)
    else:
        rouge_l = 0.0
    return {
        "rouge1": 100.0 * f1_overlap(predicted, expected, 1),
        "rouge2": 100.0 * f1_overlap(predicted, expected, 2),
        "rougeL": 100.0 * rouge_l,
        "rougeLsum": 100.0 * rouge_l,
    }


def score_cnn(samples: list[dict]) -> tuple[dict[str, float | None], str]:
    per_metric: dict[str, list[float]] = defaultdict(list)
    try:
        from rouge_score import rouge_scorer

        backend = "rouge_score"
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"], use_stemmer=True)
        for sample in samples:
            prediction = cut_before(str(sample.get("response", "")), ["\n", "Summary"])
            scores = scorer.score(str(sample.get("reference", "")), prediction)
            for name, score in scores.items():
                per_metric[name].append(100.0 * score.fmeasure)
    except ImportError:
        backend = "builtin_fallback"
        for sample in samples:
            prediction = cut_before(str(sample.get("response", "")), ["\n", "Summary"])
            for name, value in fallback_rouge(prediction, str(sample.get("reference", ""))).items():
                per_metric[name].append(value)
    return {name: mean(values) for name, values in per_metric.items()}, backend


def score_human_eval(sample: dict, timeout: float = 2.0) -> tuple[float, str]:
    response = cut_before(str(sample.get("response", "")), ["\nclass", "\ndef", "\n#", "\nprint"])
    program = str(sample.get("prompt", "")) + response
    try:
        compile(program, "<human_eval_prediction>", "exec")
    except SyntaxError:
        return 0.0, "compile_error"
    entry_point = sample.get("entry_point")
    tests = sample.get("test")
    if not entry_point or not tests:
        return 0.0, "missing_test"
    script = f"{program}\n\n{tests}\n\ncheck({entry_point})\n"
    try:
        with tempfile.TemporaryDirectory(prefix="pelm-human-eval-") as temp_dir:
            completed = subprocess.run(
                [sys.executable, "-I", "-"],
                input=script,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=temp_dir,
                timeout=timeout,
                check=False,
            )
        return (100.0, "passed") if completed.returncode == 0 else (0.0, "failed")
    except subprocess.TimeoutExpired:
        return 0.0, "timeout"


def read_jsonl(session: Path) -> dict[str, list[dict]]:
    datasets: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(session.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {error}") from error
                dataset = sample.get("dataset")
                if dataset:
                    datasets[str(dataset)].append(sample)
    return datasets


def downstream_summary(session: Path) -> dict[str, float | int | str | None]:
    datasets = read_jsonl(session)
    result: dict[str, float | int | str | None] = {}
    all_samples = [sample for samples in datasets.values() for sample in samples]
    total_tokens = sum(float(sample.get("len_resp", 0) or 0) for sample in all_samples)
    result["num_token"] = int(total_tokens)

    gsm = datasets.get("gsm8k", [])
    nq = datasets.get("nq_open", [])
    human = datasets.get("human_eval", [])
    wmt = datasets.get("wmt14_en_de", [])
    cnn = datasets.get("cnn_dm_summarization", [])

    if gsm:
        result["gsm8k_EM"] = mean([score_gsm8k(sample) for sample in gsm])
    if nq:
        nq_scores = [score_nq(sample) for sample in nq]
        result["nq_open_EM"] = mean([score[0] for score in nq_scores])
        result["nq_open_SM"] = mean([score[1] for score in nq_scores])
    if human:
        scores = [score_human_eval(sample) for sample in human]
        result["human_eval_pass_1"] = mean([score[0] for score in scores])
    if wmt:
        result["wmt14_en_de_bleu"], _ = score_wmt(wmt)
    if cnn:
        rouge, _ = score_cnn(cnn)
        for name, value in rouge.items():
            result[f"cnn_dm_summarization_{name}"] = value
    return result


def numeric_rows(csv_path: Path) -> list[dict[str, float]]:
    rows = []
    with csv_path.open(newline="", encoding="utf-8") as handle:
        for raw_row in csv.DictReader(handle):
            row = {}
            for name, value in raw_row.items():
                try:
                    row[name] = float(value)
                except (TypeError, ValueError):
                    continue
            rows.append(row)
    return rows


def monitor_summary(session: Path) -> dict[str, float | int | str | None]:
    csv_files = sorted(session.glob("*.csv"))
    if not csv_files:
        return {}
    csv_path = next((path for path in csv_files if path.name.startswith("monitor_log")), csv_files[0])
    rows = numeric_rows(csv_path)
    if not rows:
        return {}

    result: dict[str, float | int | str | None] = {}
    result["Time"] = rows[-1].get("time_elapsed")
    result["Samples Run"] = int(rows[-1].get("sample_id", 0))
    active_rows = [row for row in rows if row.get("speed", 0) != 0]
    result["Speed"] = mean([row["speed"] for row in active_rows if "speed" in row])

    if active_rows and all("lpat" in row and "verify_depth" in row for row in active_rows):
        lpat = mean([row["lpat"] for row in active_rows])
        verify_depth = mean([row["verify_depth"] for row in active_rows])
        result["LPAT_mean"] = lpat
        result["VD_mean"] = verify_depth
        result["Spec_ratio"] = lpat / verify_depth if verify_depth else "N/A"
    else:
        result["Spec_ratio"] = "N/A"
        result["LPAT_mean"] = "N/A"
        result["VD_mean"] = "N/A"

    energy = 0.0
    previous_time = rows[0].get("time_elapsed", 0.0)
    for row in rows[1:]:
        current_time = row.get("time_elapsed", previous_time)
        delta = max(0.0, current_time - previous_time)
        energy += (row.get("cpu_power", 0.0) + row.get("gpu_power", 0.0)) * delta
        previous_time = current_time
    result["Energy"] = energy
    for output_name, column in (
        ("GPU Power", "gpu_power"),
        ("CPU Power", "cpu_power"),
        ("GPU Freq", "gpu_cur_freq"),
        ("CPU Freq 0", "cpu_cur_freq_0"),
        ("CPU Freq 1", "cpu_cur_freq_1"),
        ("CPU Freq 2", "cpu_cur_freq_2"),
        ("Mean Temp", "tj_temp"),
    ):
        result[output_name] = mean([row[column] for row in rows if column in row])
    return result


def discover_sessions(data_path: Path) -> list[Path]:
    if data_path.is_file():
        data_path = data_path.parent
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    if list(data_path.glob("*.jsonl")) or list(data_path.glob("*.csv")):
        return [data_path]
    sessions = {
        artifact.parent
        for pattern in ("*.jsonl", "*.csv")
        for artifact in data_path.rglob(pattern)
    }
    return sorted(sessions)


def rounded(summary: dict) -> dict:
    return {
        name: round(value, 6) if isinstance(value, float) and math.isfinite(value) else value
        for name, value in summary.items()
    }


def evaluate_session(session: Path) -> dict:
    summary = {"session": session.name, "session_path": str(session.resolve())}
    summary.update(monitor_summary(session))
    summary.update(downstream_summary(session))
    return rounded(summary)


def write_results(summaries: list[dict], output_dir: Path, input_path: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "eval_summary.csv"
    json_path = output_dir / "eval_summary.json"
    fieldnames = ["session", "session_path"] + sorted(
        {name for summary in summaries for name in summary if name not in {"session", "session_path"}}
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)
    payload = {
        "input_path": str(input_path.resolve()),
        "session_count": len(summaries),
        "sessions": summaries,
    }
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return csv_path, json_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_path", type=Path, help="A PELM session directory or a parent containing sessions")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="Output directory (default: ./results next to eval.py)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sessions = discover_sessions(args.data_path)
    if not sessions:
        print(f"No JSONL or CSV artifacts found under {args.data_path}", file=sys.stderr)
        return 1
    summaries = [evaluate_session(session) for session in sessions]
    csv_path, json_path = write_results(summaries, args.output_dir, args.data_path)
    print(f"Evaluated {len(summaries)} session(s)")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
