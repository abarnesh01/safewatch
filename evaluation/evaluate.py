"""Compute transparent evaluation metrics from JSONL clip annotations.

Input: one JSON object per evaluated clip with camera_id, camera_hours,
truth_labels, predicted_labels, and optional latency_ms, fps,
privacy_eligible_regions, privacy_redacted_regions, cpu_percent,
gpu_percent, and memory_mb. Predictions must be produced without tuning on
this evaluation split. This tool does not run models or invent measurements.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def evaluate(records: list[dict[str, Any]]) -> dict[str, Any]:
    labels = sorted({str(label) for row in records for field in ("truth_labels", "predicted_labels") for label in row.get(field, [])})
    confusion = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    tp = Counter()
    fp = Counter()
    fn = Counter()
    camera_hours = 0.0
    false_alarm_events = 0
    latencies: list[float] = []
    fps_values: list[float] = []
    cpu_values: list[float] = []
    gpu_values: list[float] = []
    memory_values: list[float] = []
    privacy_eligible = 0
    privacy_redacted = 0

    for row in records:
        truths = [str(v) for v in row.get("truth_labels", [])]
        predictions = [str(v) for v in row.get("predicted_labels", [])]
        if len(truths) != len(predictions):
            raise ValueError("truth_labels and predicted_labels must be aligned and equal length per clip")
        for actual, predicted in zip(truths, predictions):
            confusion[actual][predicted] += 1
            if actual == predicted:
                tp[actual] += 1
            else:
                fn[actual] += 1
                fp[predicted] += 1
                if predicted.lower() not in {"normal", "none", "background"}:
                    false_alarm_events += 1
        camera_hours += float(row.get("camera_hours", 0.0))
        if row.get("latency_ms") is not None:
            latencies.append(float(row["latency_ms"]))
        if row.get("fps") is not None:
            fps_values.append(float(row["fps"]))
        if row.get("cpu_percent") is not None:
            cpu_values.append(float(row["cpu_percent"]))
        if row.get("gpu_percent") is not None:
            gpu_values.append(float(row["gpu_percent"]))
        if row.get("memory_mb") is not None:
            memory_values.append(float(row["memory_mb"]))
        privacy_eligible += int(row.get("privacy_eligible_regions", 0))
        privacy_redacted += int(row.get("privacy_redacted_regions", 0))

    per_class = {}
    for label in labels:
        precision = _ratio(tp[label], tp[label] + fp[label])
        recall = _ratio(tp[label], tp[label] + fn[label])
        f1 = _ratio(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": tp[label] + fn[label]}

    return {
        "clips": len(records),
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "false_alarms_per_camera_hour": _ratio(false_alarm_events, camera_hours),
        "measurements": {
            "mean_latency_ms": _ratio(sum(latencies), len(latencies)),
            "mean_fps": _ratio(sum(fps_values), len(fps_values)),
            "mean_cpu_percent": _ratio(sum(cpu_values), len(cpu_values)),
            "mean_gpu_percent": _ratio(sum(gpu_values), len(gpu_values)),
            "mean_memory_mb": _ratio(sum(memory_values), len(memory_values)),
            "privacy_redaction_coverage": _ratio(privacy_redacted, privacy_eligible),
        },
        "measurement_counts": {
            "latency": len(latencies), "fps": len(fps_values), "cpu": len(cpu_values),
            "gpu": len(gpu_values), "memory": len(memory_values),
            "privacy_regions": privacy_eligible,
        },
        "protocol_note": "Metrics reflect only supplied records; absent measurements are null, never inferred.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSONL annotations from one frozen split")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    report = evaluate(rows)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
