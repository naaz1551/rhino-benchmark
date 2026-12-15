"""Create a formatted Excel workbook from benchmark summary and scorecard files."""

import csv
import json
import math
from pathlib import Path

import xlsxwriter


METRIC_GUIDE = [
    (
        "identity_score",
        "FaceNet cosine similarity for original vs simulated face; -1 to 1, higher is more similar.",
        "Higher is better",
    ),
    ("ssim", "Structural similarity; typically -1 to 1.", "Higher is better"),
    ("rms", "Whole-image pixel difference on a 0-255 scale.", "Lower is less pixel change"),
    ("mae", "Mean absolute whole-image pixel difference on a 0-255 scale.", "Lower is less pixel change"),
    (
        "mask_area_percent",
        "Percentage of image pixels in the hard edit mask.",
        "Interpret with the intended edit region",
    ),
    (
        "rms_inside_mask",
        "Pixel difference inside the intended nose-edit region.",
        "Interpret alongside the requested change",
    ),
    (
        "rms_outside_mask",
        "Pixel difference outside the edit region; 0 means no change outside the mask.",
        "Lower is better",
    ),
    (
        "mae_inside_mask",
        "Mean absolute pixel difference inside the intended nose-edit region.",
        "Interpret alongside the requested change",
    ),
    (
        "mae_outside_mask",
        "Mean absolute pixel difference outside the edit region.",
        "Lower is better",
    ),
    (
        "changed_pixel_percent_outside_mask",
        "Percentage of unmasked pixels changed in any color channel.",
        "Lower is better",
    ),
    ("elapsed_ms", "Simulator processing time in milliseconds.", "Lower is faster"),
    ("llm_quality_score", "Optional vision-model quality rating, 1 to 10.", "Higher is better"),
    ("llm_photorealism", "Optional vision-model photorealism rating, 1 to 10.", "Higher is better"),
    ("llm_artifact_control", "Optional vision-model artifact-control rating, 1 to 10.", "Higher is better"),
    (
        "llm_identity_preservation",
        "Optional vision-model identity-preservation rating, 1 to 10.",
        "Higher is better",
    ),
]


def create_excel_report(summary_path: Path, scorecard_path: Path, output_path: Path) -> None:
    """Write summary, individual image scores, failures, and metric definitions."""
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with scorecard_path.open(encoding="utf-8-sig", newline="") as file:
        scorecard = list(csv.DictReader(file))

    workbook = xlsxwriter.Workbook(str(output_path))
    workbook.set_properties({
        "title": "Simulator benchmark results",
        "subject": "Aggregate metrics and per-image benchmark results",
        "author": "Rhinoplasty benchmark",
    })
    title = workbook.add_format({
        "bold": True, "font_size": 16, "font_color": "#FFFFFF",
        "bg_color": "#1F4E78", "valign": "vcenter",
    })
    header = workbook.add_format({
        "bold": True, "font_color": "#FFFFFF", "bg_color": "#4472C4",
        "text_wrap": True, "valign": "vcenter", "border": 1,
    })
    label = workbook.add_format({"bold": True, "bg_color": "#D9EAF7"})
    percent = workbook.add_format({"num_format": "0.00"})
    number = workbook.add_format({"num_format": "0.0000"})
    passed = workbook.add_format({"font_color": "#006100", "bg_color": "#C6EFCE"})
    failed = workbook.add_format({"font_color": "#9C0006", "bg_color": "#FFC7CE"})
    wrap = workbook.add_format({"text_wrap": True, "valign": "top"})

    sheet = workbook.add_worksheet("Summary")
    sheet.set_column("A:A", 31)
    sheet.set_column("B:B", 55)
    sheet.set_column("C:C", 32)
    sheet.set_column("D:L", 15)
    sheet.merge_range("A1:L1", "Simulator Benchmark Summary", title)
    sheet.set_row(0, 27)
    overview = [
        ("Simulator", summary["simulator"]),
        ("Images attempted", summary["n_attempted"]),
        ("Simulations passed", summary["n_succeeded"]),
        ("Simulations failed", summary["n_failed"]),
        ("Completion rate (%)", summary["completion_rate_percent"]),
    ]
    for row_index, (name, value) in enumerate(overview, start=2):
        sheet.write(row_index, 0, name, label)
        sheet.write(row_index, 1, value, percent if name.endswith("(%)") else None)

    individual_fields = [
        ("file", "Image"),
        ("status", "Simulation status"),
        ("identity_score", "FaceNet identity"),
        ("ssim", "SSIM"),
        ("rms", "RMS"),
        ("mae", "MAE"),
        ("mask_area_percent", "Mask area (%)"),
        ("rms_inside_mask", "RMS inside mask"),
        ("rms_outside_mask", "RMS outside mask"),
        ("mae_inside_mask", "MAE inside mask"),
        ("mae_outside_mask", "MAE outside mask"),
        ("changed_pixel_percent_outside_mask", "Changed pixels outside mask (%)"),
        ("elapsed_ms", "Simulator time (ms)"),
        ("llm_quality_score", "AI quality"),
        ("llm_photorealism", "AI photorealism"),
        ("llm_artifact_control", "AI artifact control"),
        ("llm_identity_preservation", "AI identity preservation"),
    ]
    individual_header_row = 8
    sheet.merge_range(
        individual_header_row, 0, individual_header_row, len(individual_fields) - 1,
        "Table 1 — Individual image metric results",
        title,
    )
    individual_rows = [
        [result.get(field, "") for field, _ in individual_fields]
        for result in scorecard
    ]
    if individual_rows:
        sheet.add_table(
            individual_header_row + 1,
            0,
            individual_header_row + len(individual_rows) + 1,
            len(individual_fields) - 1,
            {
                "name": "IndividualImageMetrics",
                "style": "Table Style Medium 2",
                "columns": [
                    {"header": display_name}
                    for _, display_name in individual_fields
                ],
                "data": individual_rows,
            },
        )
    else:
        sheet.write(individual_header_row + 1, 0, "No individual image results.")

    averages_title_row = individual_header_row + len(individual_rows) + 4
    sheet.merge_range(
        averages_title_row, 0, averages_title_row, 11,
        "Table 2 — Average and distribution by metric",
        title,
    )
    metric_header_row = averages_title_row + 1
    columns = [
        "Metric", "What it measures", "Direction", "Valid scores", "Missing scores",
        "Average", "Median", "Std. dev.", "Minimum", "Maximum", "P5", "P95",
    ]
    average_rows = []
    guide = {name: (description, direction) for name, description, direction in METRIC_GUIDE}
    for metric, stats in summary["metrics"].items():
        description, direction = guide.get(metric, ("", ""))
        average_rows.append([
            metric, description, direction, stats["n_scored"], stats["n_missing"],
            stats["mean"], stats["median"], stats["std_dev"], stats["min"],
            stats["max"], stats["p5"], stats["p95"],
        ])
    if average_rows:
        sheet.add_table(
            metric_header_row,
            0,
            metric_header_row + len(average_rows),
            len(columns) - 1,
            {
                "name": "MetricAverages",
                "style": "Table Style Medium 4",
                "columns": [{"header": column} for column in columns],
                "data": average_rows,
            },
        )
    sheet.freeze_panes(individual_header_row + 2, 0)
    sheet.set_landscape()
    sheet.fit_to_pages(1, 0)
    sheet.repeat_rows(individual_header_row, individual_header_row + 1)

    detail = workbook.add_worksheet("Per-Image Results")
    fields = list(scorecard[0]) if scorecard else []
    if fields:
        detail.write_row(0, 0, fields, header)
        for row_index, result in enumerate(scorecard, start=1):
            for col_index, field in enumerate(fields):
                value = result.get(field, "")
                if field in {
                    "elapsed_ms", "identity_score", "ssim", "rms",
                    "mae", "mask_area_percent",
                    "rms_inside_mask", "rms_outside_mask", "llm_quality_score",
                    "mae_inside_mask", "mae_outside_mask",
                    "changed_pixel_percent_outside_mask",
                    "llm_photorealism", "llm_artifact_control",
                    "llm_identity_preservation",
                }:
                    try:
                        numeric = float(value)
                    except (TypeError, ValueError):
                        detail.write_blank(row_index, col_index, None)
                    else:
                        if math.isfinite(numeric):
                            detail.write_number(row_index, col_index, numeric, number)
                        else:
                            detail.write_blank(row_index, col_index, None)
                elif field == "status":
                    detail.write(row_index, col_index, value, passed if value == "PASS" else failed)
                else:
                    detail.write(row_index, col_index, value)
        detail.autofilter(0, 0, len(scorecard), len(fields) - 1)
        detail.freeze_panes(1, 1)
        detail.set_column(0, 0, 24)
        detail.set_column(1, 4, 20)
        detail.set_column(5, len(fields) - 1, 23)
        if "error" in fields:
            error_index = fields.index("error")
            detail.set_column(error_index, error_index, 65, wrap)
        if "metric_errors" in fields:
            error_index = fields.index("metric_errors")
            detail.set_column(error_index, error_index, 65, wrap)
    else:
        detail.write("A1", "No per-image results were generated.")

    guide_sheet = workbook.add_worksheet("Metric Guide")
    guide_sheet.write_row(0, 0, ["Metric", "Description", "Interpretation"], header)
    for row_index, entry in enumerate(METRIC_GUIDE, start=1):
        guide_sheet.write_row(row_index, 0, entry, wrap)
    guide_sheet.write_row(
        len(METRIC_GUIDE) + 2,
        0,
        ["PASS / FAIL", "PASS means a valid simulator output was returned. It is not a quality threshold.", ""],
        wrap,
    )
    guide_sheet.write_row(
        len(METRIC_GUIDE) + 3,
        0,
        ["Missing score", "The metric could not be calculated; it is excluded from that metric's average, not treated as zero.", ""],
        wrap,
    )
    guide_sheet.set_column("A:A", 31)
    guide_sheet.set_column("B:B", 90)
    guide_sheet.set_column("C:C", 38)
    guide_sheet.freeze_panes(1, 0)
    workbook.close()
