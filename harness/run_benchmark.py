"""Run the simulator over an image folder and write benchmark results."""

import argparse
import base64
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "metrics"))

from metrics import compute_all_metrics  # noqa: E402
from excel_report import create_excel_report  # noqa: E402


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
SCORECARD_FIELDS = [
    "file",
    "status",
    "stage",
    "error",
    "simulator",
    "elapsed_ms",
    "identity_score",
    "ssim",
    "rms",
    "mae",
    "mask_area_percent",
    "rms_inside_mask",
    "rms_outside_mask",
    "mae_inside_mask",
    "mae_outside_mask",
    "changed_pixel_percent_outside_mask",
    "llm_quality_score",
    "llm_photorealism",
    "llm_artifact_control",
    "llm_identity_preservation",
    "llm_rubric_notes",
    "metric_errors",
]
NUMERIC_METRIC_FIELDS = [
    "identity_score",
    "ssim",
    "rms",
    "mae",
    "mask_area_percent",
    "rms_inside_mask",
    "rms_outside_mask",
    "mae_inside_mask",
    "mae_outside_mask",
    "changed_pixel_percent_outside_mask",
    "elapsed_ms",
    "llm_quality_score",
    "llm_photorealism",
    "llm_artifact_control",
    "llm_identity_preservation",
]
METRIC_DIRECTIONS = {
    "identity_score": "Higher is better",
    "ssim": "Higher is better",
    "rms": "Lower is better",
    "mae": "Lower is better",
    "mask_area_percent": "Interpret with the intended edit region",
    "rms_inside_mask": "Interpret with the intended nose change",
    "rms_outside_mask": "Lower is better",
    "mae_inside_mask": "Interpret with the intended nose change",
    "mae_outside_mask": "Lower is better",
    "changed_pixel_percent_outside_mask": "Lower is better",
    "elapsed_ms": "Lower is faster",
    "llm_quality_score": "Higher is better",
    "llm_photorealism": "Higher is better",
    "llm_artifact_control": "Higher is better",
    "llm_identity_preservation": "Higher is better",
}


def _decode_response_image(encoded: str, label: str) -> np.ndarray:
    try:
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"API returned invalid {label} image data.") from exc
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"API returned an undecodable {label} image.")
    return image


def _flatten_result(filename: str, simulator: str, meta: dict, scores: dict) -> dict:
    quality = scores.get("llm_quality") or {}
    return {
        "file": filename,
        "status": "PASS",
        "stage": "",
        "error": "",
        "simulator": simulator,
        "elapsed_ms": meta.get("elapsed_ms"),
        "identity_score": scores.get("identity_score"),
        "ssim": scores.get("ssim"),
        "rms": scores.get("rms"),
        "mae": scores.get("mae"),
        "mask_area_percent": scores.get("mask_area_percent"),
        "rms_inside_mask": scores.get("rms_inside_mask"),
        "rms_outside_mask": scores.get("rms_outside_mask"),
        "mae_inside_mask": scores.get("mae_inside_mask"),
        "mae_outside_mask": scores.get("mae_outside_mask"),
        "changed_pixel_percent_outside_mask": scores.get(
            "changed_pixel_percent_outside_mask"
        ),
        "llm_quality_score": quality.get("score"),
        "llm_photorealism": quality.get("photorealism"),
        "llm_artifact_control": quality.get("artifact_control"),
        "llm_identity_preservation": quality.get("identity_preservation"),
        "llm_rubric_notes": quality.get("rubric_notes"),
        "metric_errors": json.dumps(scores.get("metric_errors", {})),
    }


def _write_summary(
    path: Path,
    simulator: str,
    attempted: int,
    rows: list[dict],
    failures: list[dict],
):
    metrics = {}
    for field in NUMERIC_METRIC_FIELDS:
        values = np.asarray(
            [row[field] for row in rows if row.get(field) is not None],
            dtype=np.float64,
        )
        values = values[np.isfinite(values)]
        stats = {
            "n_scored": int(values.size),
            "n_missing": len(rows) - int(values.size),
            "mean": None,
            "median": None,
            "std_dev": None,
            "min": None,
            "max": None,
            "p5": None,
            "p95": None,
        }
        if values.size:
            stats.update({
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "std_dev": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "p5": float(np.percentile(values, 5)),
                "p95": float(np.percentile(values, 95)),
            })
        metrics[field] = stats

    summary = {
        "simulator": simulator,
        "n_attempted": attempted,
        "n_succeeded": len(rows),
        "n_failed": len(failures),
        "completion_rate_percent": (
            float(100 * len(rows) / attempted) if attempted else 0.0
        ),
        "metrics": metrics,
    }
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _write_summary_csv(path: Path, summary_path: Path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fields = [
        "images_attempted",
        "simulations_passed",
        "simulations_failed",
        "completion_rate_percent",
        "metric",
        "direction",
        "valid_scores",
        "missing_scores",
        "average",
        "median",
        "std_dev",
        "min",
        "max",
        "p5",
        "p95",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for metric, stats in summary["metrics"].items():
            writer.writerow({
                "images_attempted": summary["n_attempted"],
                "simulations_passed": summary["n_succeeded"],
                "simulations_failed": summary["n_failed"],
                "completion_rate_percent": summary["completion_rate_percent"],
                "metric": metric,
                "direction": METRIC_DIRECTIONS[metric],
                "valid_scores": stats["n_scored"],
                "missing_scores": stats["n_missing"],
                "average": stats["mean"],
                "median": stats["median"],
                "std_dev": stats["std_dev"],
                "min": stats["min"],
                "max": stats["max"],
                "p5": stats["p5"],
                "p95": stats["p95"],
            })


def _print_summary_table(summary_path: Path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    print("\nBenchmark summary")
    print(
        f"Attempted: {summary['n_attempted']} | "
        f"Passed: {summary['n_succeeded']} | "
        f"Failed: {summary['n_failed']} | "
        f"Completion: {summary['completion_rate_percent']:.1f}%"
    )
    headers = ("Metric", "Valid", "Missing", "Average", "Minimum", "Maximum")
    data = [
        (
            metric,
            str(stats["n_scored"]),
            str(stats["n_missing"]),
            _format_metric_value(stats["mean"]),
            _format_metric_value(stats["min"]),
            _format_metric_value(stats["max"]),
        )
        for metric, stats in summary["metrics"].items()
    ]
    widths = [
        max([len(headers[index])] + [len(row[index]) for row in data])
        for index in range(len(headers))
    ]
    print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(headers)))
    print("-+-".join("-" * width for width in widths))
    for row in data:
        print(" | ".join(value.ljust(widths[index]) for index, value in enumerate(row)))


def _format_metric_value(value) -> str:
    return f"{value:.6f}" if value is not None else "N/A"


def run_benchmark(
    images_dir: Path,
    out_dir: Path,
    api_url: str,
    simulator: str,
    timeout: float,
) -> int:
    image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise RuntimeError(f"No supported images found in {images_dir}.")

    health = requests.get(f"{api_url.rstrip('/')}/health", timeout=10)
    health.raise_for_status()
    if health.json().get("status") != "ok":
        raise RuntimeError(f"Simulator API is not healthy at {api_url}.")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    scorecard_rows = []

    for image_path in image_paths:
        print(f"[{len(rows) + len(failures) + 1}/{len(image_paths)}] {image_path.name}")
        stage = "input"
        try:
            before = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if before is None:
                raise ValueError("Could not read input image.")

            ok, encoded = cv2.imencode(".png", before)
            if not ok:
                raise ValueError("Could not encode input image for simulator API.")

            stage = "simulation"
            response = requests.post(
                f"{api_url.rstrip('/')}/api/simulate/run",
                json={
                    "image_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
                    "simulator": simulator,
                },
                timeout=timeout,
            )
            try:
                payload = response.json()
            except ValueError:
                response.raise_for_status()
                raise ValueError("Simulator API returned invalid JSON.")
            if response.status_code >= 400:
                reason = (
                    payload.get("reason", response.text)
                    if isinstance(payload, dict)
                    else response.text
                )
                raise RuntimeError(f"Simulator API returned HTTP {response.status_code}: {reason}")
            response.raise_for_status()
            if payload.get("status") != "ok":
                raise RuntimeError(payload.get("reason", "Simulator request failed."))

            after = _decode_response_image(payload.get("image_base64"), "output")
            mask = None
            if payload.get("mask_base64"):
                mask_bgr = _decode_response_image(payload["mask_base64"], "mask")
                mask = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2GRAY)

            stage = "metrics"
            scores = compute_all_metrics(before, after, mask)
            result = _flatten_result(
                image_path.name,
                payload.get("simulator", simulator),
                payload.get("meta", {}),
                scores,
            )
            rows.append(result)
            scorecard_rows.append(result)
            print(
                "  PASS: simulation completed; "
                f"FaceNet={result['identity_score']}; "
                f"SSIM={result['ssim']}; RMS={result['rms']}"
            )
            if result["metric_errors"]:
                print(f"  Metric errors: {result['metric_errors']}")
        except (
            requests.RequestException,
            cv2.error,
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            AttributeError,
        ) as exc:
            error = f"{type(exc).__name__}: {exc}"
            failure = {"file": image_path.name, "stage": stage, "error": error}
            failures.append(failure)
            scorecard_rows.append({
                "file": image_path.name,
                "status": "FAIL",
                "stage": stage,
                "error": error,
                "simulator": simulator,
                "elapsed_ms": None,
                **{field: None for field in NUMERIC_METRIC_FIELDS},
                "llm_rubric_notes": "",
                "metric_errors": "",
            })
            print(f"  FAILED: {type(exc).__name__}: {exc}")

    with (out_dir / "scorecard.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=SCORECARD_FIELDS)
        writer.writeheader()
        writer.writerows(scorecard_rows)
    (out_dir / "failures.json").write_text(
        json.dumps(failures, indent=2), encoding="utf-8"
    )
    summary_path = out_dir / "summary.json"
    _write_summary(summary_path, simulator, len(image_paths), rows, failures)
    _write_summary_csv(out_dir / "summary.csv", summary_path)
    excel_path = out_dir / "metric_averages.xlsx"
    create_excel_report(summary_path, out_dir / "scorecard.csv", excel_path)

    _print_summary_table(summary_path)
    print(f"\nBenchmark complete: {len(rows)} succeeded, {len(failures)} failed.")
    print(f"Results: {out_dir.resolve()}")
    print(f"Excel report: {excel_path.resolve()}")
    return 0 if not failures else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images_dir", type=Path, default=PROJECT_ROOT / "sample_images")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--api_url", default="http://127.0.0.1:5000")
    parser.add_argument("--simulator", default="tier_a_rhino_v0")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()

    try:
        return run_benchmark(
            args.images_dir.resolve(),
            args.out.resolve(),
            args.api_url,
            args.simulator,
            args.timeout,
        )
    except (OSError, requests.RequestException, RuntimeError, ValueError) as exc:
        print(f"Benchmark could not start: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
