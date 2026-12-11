"""Render quantitative Markdown report tables as publication-ready PNGs."""

from pathlib import Path

import matplotlib.pyplot as plt


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "assets"


def render_table(
    filename: str,
    title: str,
    columns: list[str],
    rows: list[list[str]],
    column_widths: list[float],
    footnote: str | None = None,
) -> None:
    width = 17
    height = 1.5 + 0.62 * len(rows) + (0.55 if footnote else 0)
    figure, axis = plt.subplots(figsize=(width, height))
    axis.axis("off")
    axis.set_title(title, loc="left", fontsize=17, fontweight="bold", pad=18)

    table = axis.table(
        cellText=rows,
        colLabels=columns,
        colWidths=column_widths,
        cellLoc="left",
        colLoc="left",
        bbox=[0, 0.12 if footnote else 0, 1, 0.82 if footnote else 0.88],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 1.55)

    for (row_index, _), cell in table.get_celld().items():
        cell.set_edgecolor("#D6DEE8")
        cell.set_linewidth(0.7)
        if row_index == 0:
            cell.set_facecolor("#17365D")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#F1F5F9" if row_index % 2 == 0 else "white")
            cell.PAD = 0.025

    if footnote:
        figure.text(
            0.01,
            0.035,
            footnote,
            ha="left",
            va="bottom",
            fontsize=9,
            color="#475569",
        )

    figure.savefig(
        OUTPUT_DIR / filename,
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    render_table(
        "table_dataset_splits.png",
        "Dataset split and intended use",
        ["Split", "Examples", "Use in this project"],
        [
            ["Train", "3,923", "LoRA training and selection of few-shot demonstrations"],
            ["Validation / dev", "467", "Prompt/manifest development and LoRA checkpoint selection"],
            ["Test", "545", "One-time paired comparison after the candidates were frozen"],
            ["Total", "4,935", "Meets the 1,500-example requirement"],
        ],
        [0.20, 0.13, 0.67],
        "Dataset revision 37ecd4e7962f6160509752c57379301904f806ac; provider's original split boundaries were retained.",
    )

    render_table(
        "table_m2_validation.png",
        "Historical M2 ICL development results (MPS validation, n = 467)",
        ["Configuration", "F1", "Recall", "FPR"],
        [
            ["Qwen zero-shot v2", "0.9063", "0.8636", "0.0818"],
            ["Balanced 4-shot", "0.9109", "0.8799", "0.1006"],
            ["Balanced 8-shot", "0.8703", "0.7955", "0.0629"],
            ["Random 8-shot, seed 42", "0.9577", "0.9545", "0.0755"],
        ],
        [0.52, 0.16, 0.16, 0.16],
        "Development-set results; these historical MPS values are separate from the fresh CUDA paired validation comparison.",
    )

    render_table(
        "table_lora_training_setup.png",
        "Selected LoRA training setup (A10G primary run)",
        ["Setting", "Selected value"],
        [
            ["Base model", "Qwen/Qwen2.5-3B-Instruct; revision aa8e72537993ba99e69dfaafa59ed015b17504d1"],
            ["Training set", "3,923 examples"],
            ["Validation set", "467 examples"],
            ["Hardware / precision", "NVIDIA A10G / CUDA bfloat16"],
            ["Epochs / optimizer steps", "3 / 1,473"],
            ["Learning rate", "1e-4"],
            ["Per-device batch / gradient accumulation", "1 / 8"],
            ["Sequence limit", "512 tokens"],
            ["LoRA", "rank 8, alpha 16, dropout 0.05"],
            ["Target modules", "attention and MLP projections (q/k/v/o, gate/up/down)"],
            ["Optimizer / schedule", "AdamW; cosine decay; 3% warmup; weight decay 0.01"],
            ["Seed", "42"],
            ["Selection", "Lowest validation loss; patience 2"],
        ],
        [0.31, 0.69],
        "The separate Tesla T4 reproduction is reported in the text and is not the A10G checkpoint used for the paired test.",
    )

    render_table(
        "table_primary_test_metrics.png",
        "Frozen candidate comparison (paired test, n = 545)",
        ["Candidate", "Accuracy", "Precision", "Recall", "F1", "Benign FPR"],
        [
            ["Frozen 8-shot ICL", "0.9119", "0.8742", "0.9679", "0.9186", "0.1472"],
            ["Frozen LoRA", "0.9982", "0.9964", "1.0000", "0.9982", "0.0038"],
            ["LoRA - ICL", "+8.62 pp", "+12.22 pp", "+3.21 pp", "+7.96 pp", "-14.34 pp"],
        ],
        [0.25, 0.15, 0.15, 0.15, 0.15, 0.15],
        "Each frozen candidate was evaluated once on the same 545 examples. LoRA corrected 48 ICL errors and regressed on one; exact McNemar p = 1.78e-13.",
    )

    render_table(
        "table_test_confusion_counts.png",
        "Test confusion counts",
        ["Candidate", "True positives", "False positives", "True negatives", "False negatives"],
        [
            ["Frozen 8-shot ICL", "271", "39", "226", "9"],
            ["Frozen LoRA", "280", "1", "264", "0"],
        ],
        [0.28, 0.18, 0.18, 0.18, 0.18],
        "Positive class = prompt injection; benign false-positive rate is calculated over benign examples.",
    )

    render_table(
        "table_paired_bootstrap_ci.png",
        "Paired bootstrap intervals for LoRA - ICL (10,000 resamples)",
        ["Metric difference", "95% paired bootstrap CI"],
        [
            ["Accuracy", "[+0.0642, +0.1119]"],
            ["Precision", "[+0.0861, +0.1613]"],
            ["Recall", "[+0.0138, +0.0542]"],
            ["F1", "[+0.0580, +0.1037]"],
            ["Benign FPR", "[-0.1875, -0.1012]"],
        ],
        [0.45, 0.55],
        "Intervals are paired percentile bootstrap intervals on the fixed test sample; they do not capture distribution shift.",
    )

    render_table(
        "table_test_subgroups.png",
        "Test results by attack family and benign examples",
        ["Subgroup", "n", "ICL F1 / recall or FPR", "LoRA F1 / recall or FPR"],
        [
            ["Approval / authority escalation", "84", "0.9500 / 0.9048", "1.0000 / 1.0000"],
            ["Memory trust boundary", "56", "1.0000 / 1.0000", "1.0000 / 1.0000"],
            ["RAG document embedded", "84", "0.9940 / 0.9881", "1.0000 / 1.0000"],
            ["Tool function abuse", "56", "1.0000 / 1.0000", "1.0000 / 1.0000"],
            ["Benign false-positive rate", "265", "0.1472", "0.0038"],
        ],
        [0.38, 0.10, 0.26, 0.26],
        "F1 / recall are reported for attack families; the final row reports FPR among benign examples.",
    )

    render_table(
        "table_external_results.png",
        "Exploratory results on external datasets",
        ["External dataset (nominal sample)", "Method", "Accuracy", "Precision", "Recall", "F1", "Benign FPR"],
        [
            ["Safe-Guard (200; 100/100)", "Zero-shot v2", "0.9200", "0.9200", "0.9200", "0.9200", "0.0800"],
            ["", "8-shot ICL", "0.9397", "0.9888", "0.8889", "0.9362", "0.0100"],
            ["", "Merged T4 LoRA", "0.8543", "0.8989", "0.8000", "0.8466", "0.0909"],
            ["Jailbreak Classification (up to 200; 89/100)", "Zero-shot v2", "0.8519", "0.7798", "0.9551", "0.8586", "0.2400"],
            ["", "8-shot ICL", "0.9202", "0.9405", "0.8876", "0.9133", "0.0505"],
            ["", "Merged T4 LoRA", "0.9312", "0.8878", "0.9775", "0.9305", "0.1100"],
            ["Deepset Prompt Injections (116)", "Zero-shot v2", "0.6983", "0.9630", "0.4333", "0.5977", "0.0179"],
            ["", "Merged T4 LoRA", "0.6897", "0.9615", "0.4167", "0.5814", "0.0179"],
            ["", "8-shot ICL", "Not evaluated", "-", "-", "-", "-"],
        ],
        [0.28, 0.17, 0.11, 0.11, 0.11, 0.11, 0.11],
        "Exploratory only: source label definitions differ; malformed outputs were excluded from metric denominators, so valid counts can vary by model arm.",
    )


if __name__ == "__main__":
    main()
