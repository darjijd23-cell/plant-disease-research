import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "presentation_assets"
OUT_DIR.mkdir(exist_ok=True)
PPTX_PATH = ROOT / "plant_village_experiment_presentation_complete_openai_resnet_grape_updated.pptx"

TITLE = RGBColor(31, 51, 43)
ACCENT = RGBColor(40, 118, 96)
DARK = RGBColor(36, 42, 48)
MUTED = RGBColor(102, 112, 122)
BG = RGBColor(247, 249, 246)
WHITE = RGBColor(255, 255, 255)


def read_csv(path):
    path = ROOT / path
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def pct(value):
    try:
        return f"{float(value) * 100:.1f}%"
    except Exception:
        return str(value)


def pretty_class(name):
    return (
        str(name)
        .replace("Grape___", "")
        .replace("_", " ")
        .replace("Leaf blight", "Leaf blight")
    )


def pretty_subset_class(name):
    """Convert a PlantVillage folder name into a compact slide label."""
    return str(name).split("___", maxsplit=1)[-1].replace("_", " ")


def set_bg(slide, color=BG):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_title(slide, text, subtitle=None):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(0.28), Inches(12.2), Inches(0.55))
    p = box.text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = TITLE
    if subtitle:
        sub = slide.shapes.add_textbox(Inches(0.58), Inches(0.88), Inches(12.0), Inches(0.35))
        sp = sub.text_frame.paragraphs[0]
        sp.text = subtitle
        sp.font.size = Pt(11)
        sp.font.color.rgb = MUTED


def add_footer(slide):
    box = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(12.25), Inches(0.22))
    p = box.text_frame.paragraphs[0]
    p.text = "PlantVillage leaf disease experiments | Metrics from saved CSV outputs"
    p.font.size = Pt(8)
    p.font.color.rgb = MUTED


def add_bullets(slide, items, x, y, w, h, font_size=16):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK
        p.space_after = Pt(8)
    return box


def add_metric_cards(slide, cards, x, y, w, h):
    card_w = w / len(cards)
    for i, (label, value, note) in enumerate(cards):
        left = Inches(x + i * card_w)
        shape = slide.shapes.add_shape(1, left, Inches(y), Inches(card_w - 0.12), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = WHITE
        shape.line.color.rgb = RGBColor(224, 229, 222)
        tf = shape.text_frame
        tf.margin_left = Inches(0.12)
        tf.margin_right = Inches(0.08)
        tf.margin_top = Inches(0.08)
        tf.clear()
        p = tf.paragraphs[0]
        p.text = label
        p.font.size = Pt(9)
        p.font.color.rgb = MUTED
        v = tf.add_paragraph()
        v.text = value
        v.font.size = Pt(22)
        v.font.bold = True
        v.font.color.rgb = ACCENT
        n = tf.add_paragraph()
        n.text = note
        n.font.size = Pt(8)
        n.font.color.rgb = MUTED


def add_table(slide, df, x, y, w, h, headers=None, max_rows=8):
    if df.empty:
        return
    if headers:
        df = df.rename(columns=headers)
    df = df.head(max_rows)
    rows, cols = len(df) + 1, len(df.columns)
    table = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
    for c, col in enumerate(df.columns):
        cell = table.cell(0, c)
        cell.text = str(col)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT
        for p in cell.text_frame.paragraphs:
            p.font.color.rgb = WHITE
            p.font.bold = True
            p.font.size = Pt(8)
    for r, (_, row) in enumerate(df.iterrows(), start=1):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(8)
                p.font.color.rgb = DARK
    return table


def add_picture_if_exists(slide, path, x, y, w, h=None):
    """Add a result graphic without failing when an optional artifact is absent."""
    path = Path(path)
    if path.exists():
        kwargs = {"width": Inches(w)}
        if h is not None:
            kwargs["height"] = Inches(h)
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), **kwargs)


def pilot_metric_table(path):
    metrics = read_csv(path)
    if metrics.empty:
        return metrics
    table = metrics[["target_disease", "TP", "TN", "FP", "FN", "precision", "recall", "f1"]].copy()
    for column in ["precision", "recall", "f1"]:
        table[column] = table[column].map(pct)
    return table


def save_bar_chart(df, x_col, y_cols, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=180)
    colors = ["#287660", "#d88c3a", "#4b83c0", "#8a6fbc"]
    df.plot(kind="bar", x=x_col, y=y_cols, ax=ax, color=colors[: len(y_cols)], width=0.72)
    ax.set_title(title, fontsize=13, weight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    path = OUT_DIR / filename
    fig.savefig(path, transparent=False, bbox_inches="tight")
    plt.close(fig)
    return path


def save_threshold_focus(threshold_df):
    focused = threshold_df[threshold_df["threshold"].between(0, 0.25)].copy()
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=180)
    ax.plot(focused["threshold"], focused["precision"], marker="o", label="Precision", color="#287660")
    ax.plot(focused["threshold"], focused["recall"], marker="o", label="Recall", color="#d88c3a")
    ax.plot(focused["threshold"], focused["f1"], marker="o", label="F1", color="#4b83c0")
    ax.set_title("Binary Esca Threshold Sweep: Useful Range", fontsize=13, weight="bold")
    ax.set_xlabel("Esca confidence threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    path = OUT_DIR / "binary_esca_threshold_focus.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_multi_threshold_summary(threshold_df, filename):
    """Create a slide-sized grid for threshold curves from many disease targets."""
    diseases = threshold_df["target_disease"].drop_duplicates().tolist()
    columns = 3
    rows = (len(diseases) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(10.5, 6.3), dpi=180, sharex=True, sharey=True)
    for axis, disease in zip(axes.flat, diseases):
        frame = threshold_df[threshold_df["target_disease"] == disease]
        axis.plot(frame["threshold"], frame["precision"], color="#287660", linewidth=1.2, label="P")
        axis.plot(frame["threshold"], frame["recall"], color="#d88c3a", linewidth=1.2, label="R")
        axis.plot(frame["threshold"], frame["f1"], color="#4b83c0", linewidth=1.2, label="F1")
        axis.set_title(str(disease).replace("Tomato ", ""), fontsize=8)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.05)
        axis.grid(alpha=0.2)
        axis.tick_params(labelsize=7)
    for axis in axes.flat[len(diseases):]:
        axis.set_visible(False)
    axes.flat[0].legend(loc="lower left", fontsize=7, ncol=3)
    fig.suptitle("Tomato Pilot: Precision, Recall, and F1 by Confidence Threshold", fontsize=12, weight="bold")
    fig.tight_layout()
    path = OUT_DIR / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_grape_black_rot_comparison_chart(openai_metrics, resnet_metrics):
    """Plot saved OpenAI and ResNet Black rot one-vs-rest test metrics."""
    metric_names = ["accuracy", "precision", "recall", "f1", "specificity"]
    frame = pd.DataFrame({
        "Metric": [name.replace("_", " ").title() for name in metric_names],
        "OpenAI vision (100 images)": [float(openai_metrics.iloc[0][name]) for name in metric_names],
        "ResNet-18 (610 images)": [float(resnet_metrics.iloc[0][name]) for name in metric_names],
    })
    fig, axis = plt.subplots(figsize=(9, 4.5), dpi=180)
    frame.plot(kind="bar", x="Metric", ax=axis, color=["#ca8a04", "#2563eb"], width=0.72)
    axis.set_title("Grape Black Rot: OpenAI Vision vs ResNet-18", fontsize=13, weight="bold")
    axis.set_ylabel("Score")
    axis.set_xlabel("")
    axis.set_ylim(0, 1.12)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8, loc="lower right")
    axis.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    path = OUT_DIR / "grape_black_rot_openai_resnet_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_grape_black_rot_confusion_comparison(openai_metrics, resnet_cm):
    """Render the two confusion matrices with each test-set size in its title."""
    openai_row = openai_metrics.iloc[0]
    openai_cm = [[int(openai_row["TN"]), int(openai_row["FP"])],
                 [int(openai_row["FN"]), int(openai_row["TP"])]]
    resnet_cm = resnet_cm.to_numpy(dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), dpi=180)
    matrices = [openai_cm, resnet_cm]
    titles = ["OpenAI vision | n=100", "ResNet-18 | n=610"]
    for axis, matrix, title in zip(axes, matrices, titles):
        axis.imshow(matrix, cmap="Blues", vmin=0)
        for row in range(2):
            for col in range(2):
                axis.text(col, row, str(matrix[row][col]), ha="center", va="center",
                          fontsize=15, color="#242a30")
        axis.set_xticks([0, 1], ["Other", "Black rot"])
        axis.set_yticks([0, 1], ["Other", "Black rot"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(title, fontsize=11, weight="bold")
    fig.suptitle("Grape Black Rot One-vs-Rest Confusion Matrices", fontsize=13, weight="bold")
    fig.tight_layout()
    path = OUT_DIR / "grape_black_rot_openai_resnet_confusion.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_huggingface_resnet_comparison_chart():
    """Compare full-subset zero-shot accuracy with saved ResNet held-out accuracy."""
    rows = []
    for plant in ("Apple", "Strawberry", "Tomato"):
        hf_config = json.loads((ROOT / f"experiment_results_huggingface_{plant.lower()}" / "evaluation_config.json").read_text(encoding="utf-8"))
        resnet_config = json.loads((ROOT / f"experiment_results_resnet_{plant.lower()}" / "training_config.json").read_text(encoding="utf-8"))
        rows.append({
            "plant": plant,
            "SigLIP2 zero-shot\n(full subset)": hf_config["test_accuracy"],
            "ResNet-18 supervised\n(held-out test)": resnet_config["test_accuracy"],
        })
    frame = pd.DataFrame(rows)
    fig, axis = plt.subplots(figsize=(9, 4.6), dpi=180)
    frame.plot(
        kind="bar", x="plant", y=["SigLIP2 zero-shot\n(full subset)", "ResNet-18 supervised\n(held-out test)"],
        color=["#ca8a04", "#2563eb"], width=0.68, ax=axis,
    )
    axis.set_title("Full-Subset SigLIP2 vs Supervised ResNet-18", fontsize=13, weight="bold")
    axis.set_ylabel("Multiclass accuracy")
    axis.set_xlabel("")
    axis.set_ylim(0, 1.05)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    path = OUT_DIR / "huggingface_resnet_accuracy_comparison.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def build_charts():
    binary_rows = []
    for label, folder in [
        ("Esca vs Healthy small", "experiment_results_5test"),
        ("Esca vs Healthy pilot", "experiment_results_20test"),
        ("Esca vs Healthy larger", "experiment_results_100test"),
    ]:
        m = read_csv(f"{folder}/metrics_closed.csv")
        if not m.empty:
            row = m.iloc[0]
            binary_rows.append(
                {
                    "case": label,
                    "accuracy": row["accuracy"],
                    "macro_f1": row["macro_f1"],
                    "macro_recall": row["macro_recall"],
                }
            )
    binary_chart = save_bar_chart(
        pd.DataFrame(binary_rows),
        "case",
        ["accuracy", "macro_f1", "macro_recall"],
        "Binary Esca vs Healthy: Closed-Set Results",
        "Score",
        "binary_esca_healthy_comparison.png",
    )

    multi_rows = []
    for label, folder in [
        ("OpenAI 4-class", "experiment_results_openai_test"),
        ("Gemini 4-class", "experiment_results_multiclass"),
    ]:
        m = read_csv(f"{folder}/metrics_closed.csv")
        if not m.empty:
            row = m.iloc[0]
            multi_rows.append(
                {
                    "case": label,
                    "accuracy": row["accuracy"],
                    "macro_f1": row["macro_f1"],
                    "valid_rate": row["valid_predictions"] / row["total_images"],
                }
            )
    multi_chart = save_bar_chart(
        pd.DataFrame(multi_rows),
        "case",
        ["accuracy", "macro_f1", "valid_rate"],
        "Multiclass Closed-World Comparison",
        "Score / rate",
        "multiclass_comparison.png",
    )

    ovr = read_csv("experiment_results_large_one_vs_rest/one_vs_rest_metrics.csv")
    ovr_plot = ovr[["disease", "precision", "recall", "f1"]].copy()
    one_vs_rest_chart = save_bar_chart(
        ovr_plot,
        "disease",
        ["precision", "recall", "f1"],
        "Independent Disease-vs-Rest Checks",
        "Score",
        "one_vs_rest_comparison.png",
    )

    threshold = read_csv("experiment_results_binary_esca/esca_threshold_metrics.csv")
    threshold_chart = save_threshold_focus(threshold)
    return binary_chart, multi_chart, one_vs_rest_chart, threshold_chart


def main():
    binary_chart, multi_chart, one_vs_rest_chart, threshold_chart = build_charts()
    tomato_threshold_summary = save_multi_threshold_summary(
        read_csv("experiment_results_openai_tomato_pilot/one_vs_rest_threshold_metrics.csv"),
        "tomato_pilot_threshold_summary.png",
    )
    huggingface_resnet_chart = save_huggingface_resnet_comparison_chart()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    title_box = slide.shapes.add_textbox(Inches(0.75), Inches(0.8), Inches(11.7), Inches(1.2))
    p = title_box.text_frame.paragraphs[0]
    p.text = "PlantVillage Multi-Crop Disease Experiments"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = TITLE
    sub = slide.shapes.add_textbox(Inches(0.78), Inches(2.0), Inches(9.8), Inches(0.6))
    sp = sub.text_frame.paragraphs[0]
    sp.text = "OpenAI few-shot evaluation, ResNet training, and cross-crop disease classification"
    sp.font.size = Pt(17)
    sp.font.color.rgb = DARK
    cards = [
        ("Dataset", "PlantVillage", "Six crop species evaluated"),
        ("Methods", "OpenAI + ResNet", "Few-shot, supervised, zero-shot"),
        ("Artifacts", "CSV + PNG", "Metrics and confusion matrices"),
    ]
    add_metric_cards(slide, cards, 0.78, 3.05, 11.8, 1.15)
    add_bullets(
        slide,
        [
            "Goal: compare vision-language and supervised image-classification approaches across PlantVillage crops.",
            "The newest few-shot runs use labeled reference images for Potato, Peach, and Apple before test predictions.",
            "All reported values come from saved result files in this workspace.",
        ],
        0.9,
        4.55,
        11.2,
        1.25,
        15,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Experiment Cases Considered", "How the saved result folders map to evaluation questions")
    cases = pd.DataFrame(
        [
            ["Binary", "Esca vs healthy", "Esca and healthy only", "Accuracy, macro F1, confusion matrix"],
            ["Binary", "Esca vs mixed negatives", "Esca vs healthy + black rot + leaf blight", "Threshold precision/recall/F1"],
            ["Multiclass", "4-class closed world", "Black rot, Esca, leaf blight, healthy", "Accuracy, macro metrics, per-class metrics"],
            ["One-vs-rest", "Esca / leaf blight / black rot checks", "Each disease independently vs all others", "Precision, recall, F1, uncertain count"],
        ],
        columns=["Case", "Question", "Classes", "Main outputs"],
    )
    add_table(slide, cases, 0.65, 1.35, 12.0, 2.2, max_rows=4)
    add_bullets(
        slide,
        [
            "Closed-world multiclass forces one canonical label or Unknown.",
            "Binary Esca mode uses a confidence threshold, so performance changes as the threshold moves.",
            "One-vs-rest keeps independent disease detections instead of forcing one winning disease.",
        ],
        0.85,
        4.15,
        11.4,
        1.4,
        16,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Binary: Esca vs Healthy", "Closed-set experiments from the saved 5, 20, and 100 test result folders")
    slide.shapes.add_picture(str(binary_chart), Inches(0.65), Inches(1.25), width=Inches(7.1))
    rows = []
    for label, folder in [
        ("5-test", "experiment_results_5test"),
        ("20-test", "experiment_results_20test"),
        ("100-test", "experiment_results_100test"),
    ]:
        m = read_csv(f"{folder}/metrics_closed.csv").iloc[0]
        rows.append([label, int(m["total_images"]), pct(m["accuracy"]), pct(m["macro_f1"]), pct(m["macro_recall"])])
    add_table(
        slide,
        pd.DataFrame(rows, columns=["Run", "Images", "Accuracy", "Macro F1", "Macro Recall"]),
        8.05,
        1.35,
        4.55,
        1.55,
    )
    add_bullets(
        slide,
        [
            "The larger Esca-vs-healthy saved run reached 90.5% accuracy and 95.5% macro F1.",
            "Errors in that run came from missed Esca cases rather than false healthy precision problems.",
        ],
        8.15,
        3.35,
        4.2,
        1.1,
        14,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Binary Esca vs Mixed Negatives", "Esca tested against healthy, black rot, and leaf blight")
    threshold = read_csv("experiment_results_binary_esca/esca_threshold_metrics.csv")
    best_f1 = threshold.sort_values("f1", ascending=False).iloc[0]
    best_recall = threshold.sort_values(["recall", "precision"], ascending=False).iloc[0]
    cards = [
        ("Best F1 threshold", f"{best_f1['threshold']:.2f}", f"F1 {pct(best_f1['f1'])}, precision {pct(best_f1['precision'])}"),
        ("Highest recall point", f"{best_recall['threshold']:.2f}", f"Recall {pct(best_recall['recall'])}, precision {pct(best_recall['precision'])}"),
        ("Manifest", "40 images", "10 per class"),
    ]
    add_metric_cards(slide, cards, 0.65, 1.1, 12.0, 1.0)
    slide.shapes.add_picture(str(threshold_chart), Inches(0.65), Inches(2.35), width=Inches(7.05))
    matrix = ROOT / "experiment_results_binary_esca" / "esca_confusion_matrix.png"
    if matrix.exists():
        slide.shapes.add_picture(str(matrix), Inches(8.15), Inches(2.25), width=Inches(4.25))
    add_bullets(
        slide,
        [
            "At the default high threshold the model rejected all images as non-Esca in this saved run.",
            "Lowering the threshold recovered Esca recall, but precision dropped because some other diseases received nonzero Esca scores.",
        ],
        0.85,
        6.1,
        11.6,
        0.65,
        12,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Multiclass Closed-World Results", "Four-way classification: black rot, Esca, leaf blight, healthy")
    slide.shapes.add_picture(str(multi_chart), Inches(0.65), Inches(1.25), width=Inches(6.7))
    openai_metrics = read_csv("experiment_results_openai_test/metrics_closed.csv").iloc[0]
    gemini_metrics = read_csv("experiment_results_multiclass/metrics_closed.csv").iloc[0]
    summary = pd.DataFrame(
        [
            ["OpenAI 4-class", int(openai_metrics["total_images"]), pct(openai_metrics["accuracy"]), pct(openai_metrics["macro_f1"]), int(openai_metrics["rejected_or_error_predictions"])],
            ["Gemini 4-class", int(gemini_metrics["total_images"]), pct(gemini_metrics["accuracy"]), pct(gemini_metrics["macro_f1"]), int(gemini_metrics["rejected_or_error_predictions"])],
        ],
        columns=["Run", "Images", "Accuracy", "Macro F1", "Rejected/Error"],
    )
    add_table(slide, summary, 7.65, 1.38, 4.9, 1.1)
    add_bullets(
        slide,
        [
            "OpenAI closed-world run performed well on healthy and leaf blight, but missed Esca in the saved 20-image sample.",
            "Gemini multiclass saved run had many rejected/error predictions, which strongly reduced accuracy.",
        ],
        7.85,
        3.05,
        4.5,
        1.2,
        14,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "OpenAI Multiclass Confusion Matrix", "Where the 4-class closed-world model confused Esca, black rot, leaf blight, and healthy")
    cm = ROOT / "experiment_results_openai_test" / "confusion_matrix_closed.png"
    if cm.exists():
        slide.shapes.add_picture(str(cm), Inches(0.75), Inches(1.1), width=Inches(7.0))
    per_class = read_csv("experiment_results_openai_test/per_class_metrics_closed.csv")
    per_class["class"] = per_class["class"].map(pretty_class)
    for col in ["precision", "recall", "f1"]:
        per_class[col] = per_class[col].map(pct)
    add_table(slide, per_class, 8.0, 1.25, 4.6, 2.4, max_rows=4)
    add_bullets(
        slide,
        [
            "Healthy class: perfect precision and recall in this sample.",
            "Esca class: 0% recall; most Esca cases were predicted as black rot, leaf blight, or Unknown.",
        ],
        8.15,
        4.25,
        4.25,
        1.0,
        14,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Binary Esca-vs-Healthy Matrix", "Larger saved binary run")
    cm = ROOT / "experiment_results_100test" / "confusion_matrix_closed.png"
    if cm.exists():
        slide.shapes.add_picture(str(cm), Inches(0.75), Inches(1.0), width=Inches(7.0))
    per_class = read_csv("experiment_results_100test/per_class_metrics_closed.csv")
    per_class["class"] = per_class["class"].map(pretty_class)
    for col in ["precision", "recall", "f1"]:
        per_class[col] = per_class[col].map(pct)
    add_table(slide, per_class, 8.0, 1.25, 4.45, 1.45, max_rows=2)
    add_bullets(
        slide,
        [
            "Esca precision was 100.0%, while Esca recall was 83.3%.",
            "Healthy precision and recall were both 100.0%, showing the binary healthy separation was much easier than mixed-disease separation.",
        ],
        8.15,
        3.35,
        4.15,
        1.25,
        14,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "One-vs-Rest Disease Checks", "Independent checks for Esca, leaf blight, and black rot on a 200-image manifest")
    slide.shapes.add_picture(str(one_vs_rest_chart), Inches(0.65), Inches(1.15), width=Inches(6.85))
    ovr = read_csv("experiment_results_large_one_vs_rest/one_vs_rest_metrics.csv")
    table_df = ovr[["disease", "positive_support", "true_positives", "false_positives", "uncertain", "precision", "recall", "f1"]].copy()
    for col in ["precision", "recall", "f1"]:
        table_df[col] = table_df[col].map(pct)
    add_table(slide, table_df, 7.6, 1.25, 5.05, 1.75, max_rows=3)
    add_bullets(
        slide,
        [
            "Black rot had high recall but many false positives.",
            "Esca had high precision among positives but very low recall, so many true Esca leaves were missed or marked uncertain/absent.",
            "Leaf blight was the most balanced of the three disease-vs-rest checks.",
        ],
        7.8,
        3.55,
        4.55,
        1.45,
        14,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Additional Saved Confusion Matrices", "Pilot and Gemini multiclass matrices preserved from the result folders")
    matrix_items = [
        ("5-test binary", ROOT / "experiment_results_5test" / "confusion_matrix_closed.png"),
        ("20-test binary", ROOT / "experiment_results_20test" / "confusion_matrix_closed.png"),
        ("Gemini multiclass", ROOT / "experiment_results_multiclass" / "confusion_matrix_closed.png"),
    ]
    positions = [(0.7, 1.25), (4.75, 1.25), (8.8, 1.25)]
    for (label, path), (x, y) in zip(matrix_items, positions):
        cap = slide.shapes.add_textbox(Inches(x), Inches(0.95), Inches(3.55), Inches(0.25))
        cp = cap.text_frame.paragraphs[0]
        cp.text = label
        cp.alignment = PP_ALIGN.CENTER
        cp.font.size = Pt(12)
        cp.font.bold = True
        cp.font.color.rgb = TITLE
        if path.exists():
            slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(3.65))
    add_bullets(
        slide,
        [
            "These matrices document the smaller pilot runs and the separate Gemini multiclass run.",
            "They are useful for experiment traceability, while the main slides emphasize the larger and more interpretable result sets.",
        ],
        0.9,
        6.18,
        11.4,
        0.7,
        12,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Main Findings", "What the result matrices and graphs suggest")
    add_bullets(
        slide,
        [
            "Esca vs healthy is comparatively strong: the larger binary saved run achieved 90.5% accuracy and 95.5% macro F1.",
            "Esca vs other diseases is the hard case: in the mixed-negative binary run, Esca scores were low and threshold choice dominated results.",
            "Multiclass OpenAI classification was reliable for healthy and leaf blight in the small sample, but Esca was confused with other disease labels.",
            "Disease-vs-rest checks show different operating behavior: Esca precision can be good, but recall needs improvement.",
        ],
        0.9,
        1.35,
        11.7,
        2.5,
        19,
    )
    add_bullets(
        slide,
        [
            "Recommended next step: rerun with a larger balanced test set and tune the Esca threshold using a validation split before final reporting.",
            "Prompt improvement target: make visual separation between Esca tiger-striping, black rot spots, and leaf blight lesions more explicit.",
        ],
        0.9,
        4.7,
        11.5,
        1.0,
        15,
    )
    add_footer(slide)

    # Cross-plant extension using the balanced 200-image-per-class subset.
    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Cross-Plant Extension: Balanced Subset", "New OpenAI vision evaluation on Apple, Strawberry, and Tomato")
    add_metric_cards(
        slide,
        [
            ("Subset size", "3,400", "Images after adding Strawberry healthy"),
            ("Class folders", "17", "16 disease folders + Strawberry healthy"),
            ("Per folder", "200", "Fixed, reproducible sample"),
            ("Threshold", "0.70", "Positive decision confidence"),
        ],
        0.65, 1.25, 12.0, 1.05,
    )
    subset_rows = pd.DataFrame(
        [
            ["Apple", "Apple scab, Black rot, Cedar apple rust", "3", "600"],
            ["Grape", "Black rot, Esca, Leaf blight", "3", "600"],
            ["Strawberry", "Leaf scorch + healthy control", "2", "400"],
            ["Tomato", "9 disease categories", "9", "1,800"],
        ],
        columns=["Plant", "Included classes", "Folders", "Images"],
    )
    add_table(slide, subset_rows, 0.7, 2.7, 12.0, 1.8, max_rows=4)
    add_bullets(
        slide,
        [
            "Every included class folder contains exactly 200 sampled PlantVillage images.",
            "Strawberry healthy leaves were added so leaf scorch has genuine healthy negatives for TP, TN, FP, and FN calculation.",
            "Apple, Strawberry, and Tomato results in this section are OpenAI vision pilots, not full 200-image-per-class API runs.",
        ],
        0.85, 5.05, 11.5, 1.25, 15,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "OpenAI Vision Evaluation Method", "One-vs-rest disease checks with an explicit clinical-style visual prompt")
    add_bullets(
        slide,
        [
            "For each target disease, the model receives its name and defining visible signs, then answers: Is this disease present? Describe the visual evidence.",
            "The response must be JSON: is_target_disease, confidence from 0.0 to 1.0, and a short evidence description.",
            "A positive prediction requires both a true disease decision and confidence at least 0.70. Ground truth is the PlantVillage folder label.",
            "Per disease: TP = detected true target, TN = rejected non-target, FP = false alarm, FN = missed target.",
        ],
        0.8, 1.3, 11.8, 2.2, 17,
    )
    pilot_design = pd.DataFrame(
        [
            ["Apple", "3 targets", "5 images per disease", "15 images x 3 checks", "45"],
            ["Strawberry", "Leaf scorch", "10 positive + 10 healthy", "20 images x 1 check", "20"],
            ["Tomato", "9 targets", "10 images per disease", "90 images x 9 checks", "810"],
        ],
        columns=["Plant", "Targets", "Pilot sample", "Evaluation workload", "API calls"],
    )
    add_table(slide, pilot_design, 0.75, 4.2, 11.9, 1.6, max_rows=3)
    add_bullets(slide, ["All pilot figures report the saved evaluation outputs at threshold 0.70."], 0.85, 6.15, 11.2, 0.35, 12)
    add_footer(slide)

    apple_dir = ROOT / "experiment_results_openai_apple_pilot"
    apple_table = pilot_metric_table("experiment_results_openai_apple_pilot/one_vs_rest_confusion_metrics.csv")
    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Apple Pilot: Disease-vs-Rest Matrices", "45 OpenAI vision calls: 5 images for each of 3 Apple disease categories")
    add_picture_if_exists(slide, apple_dir / "one_vs_rest_confusion_matrices.png", 0.55, 1.15, 7.2)
    add_table(slide, apple_table, 7.9, 1.3, 4.75, 2.0, max_rows=3)
    add_bullets(
        slide,
        [
            "Cedar apple rust was the strongest Apple target in this pilot: 3 TP, 9 TN, 1 FP, 2 FN, with F1 66.7%.",
            "Apple scab reached full recall but generated six false positives; Black rot had the lowest F1 in this small sample.",
            "These matrices combine all Apple target-vs-rest evaluations in one view.",
        ],
        7.95, 3.85, 4.45, 1.8, 13,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Apple Pilot: Metrics and Threshold Behavior", "Precision, recall, F1, and confidence sensitivity at the target disease level")
    add_picture_if_exists(slide, apple_dir / "one_vs_rest_metric_comparison.png", 0.6, 1.35, 6.25)
    add_picture_if_exists(slide, apple_dir / "one_vs_rest_threshold_graph.png", 7.15, 1.35, 4.5)
    add_bullets(
        slide,
        [
            "Threshold graphs show how requiring greater confidence changes the trade-off between false alarms and missed disease cases.",
            "Pilot results are directional only: each Apple class contributes five images, so one prediction changes a metric substantially.",
        ],
        0.9, 6.05, 11.5, 0.55, 12,
    )
    add_footer(slide)

    strawberry_dir = ROOT / "experiment_results_openai_strawberry_pilot"
    strawberry_table = pilot_metric_table("experiment_results_openai_strawberry_pilot/one_vs_rest_confusion_metrics.csv")
    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Strawberry Pilot: Leaf Scorch vs Healthy", "20 OpenAI vision calls: 10 leaf-scorch and 10 healthy Strawberry leaves")
    add_picture_if_exists(slide, strawberry_dir / "one_vs_rest_confusion_matrices.png", 0.7, 1.3, 4.5)
    add_picture_if_exists(slide, strawberry_dir / "one_vs_rest_threshold_graph.png", 5.6, 1.35, 6.4)
    add_table(slide, strawberry_table, 5.6, 4.7, 6.4, 0.62, max_rows=1)
    add_bullets(
        slide,
        [
            "At threshold 0.70, the pilot produced 10 TP, 10 TN, 0 FP, and 0 FN: 100% precision, recall, F1, and accuracy.",
            "This is promising but preliminary: the sample contains only 20 images and needs the planned 400-image run for a stable estimate.",
        ],
        5.65, 5.55, 6.35, 0.8, 11,
    )
    add_footer(slide)

    tomato_dir = ROOT / "experiment_results_openai_tomato_pilot"
    tomato_table = pilot_metric_table("experiment_results_openai_tomato_pilot/one_vs_rest_confusion_metrics.csv")
    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Tomato Pilot: Nine Disease-vs-Rest Checks", "810 OpenAI vision calls: 10 images per Tomato disease category")
    add_picture_if_exists(slide, tomato_dir / "one_vs_rest_metric_comparison.png", 0.6, 1.1, 6.2)
    add_picture_if_exists(slide, tomato_dir / "one_vs_rest_confusion_counts.png", 6.9, 1.1, 5.85)
    compact_tomato = tomato_table[["target_disease", "TP", "FP", "FN", "f1"]].copy()
    add_table(slide, compact_tomato, 0.85, 5.1, 11.7, 1.25, max_rows=9)
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Tomato Pilot: Confusion Matrices and Threshold Curves", "All nine Tomato target-vs-rest matrices in the saved evaluation output")
    add_picture_if_exists(slide, tomato_dir / "one_vs_rest_confusion_matrices.png", 0.55, 1.35, 5.7)
    add_picture_if_exists(slide, tomato_threshold_summary, 6.55, 1.45, 5.9)
    add_bullets(
        slide,
        [
            "Best pilot F1: Septoria leaf spot (54.5%); Early blight (43.5%) and Late blight (42.1%) followed.",
            "Spider mites and Tomato mosaic virus had many false positives, while Target Spot had a high false-negative count.",
            "The nine matrices preserve TP, TN, FP, and FN for every Tomato category at the selected 0.70 threshold.",
        ],
        6.65, 5.65, 5.65, 0.75, 10,
    )
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Cross-Plant Findings and Next Steps", "What the new subset pilots add to the original grape experiments")
    add_bullets(
        slide,
        [
            "A disease-specific prompt plus one-vs-rest scoring produces interpretable TP, TN, FP, and FN evidence for every target category.",
            "Strawberry leaf scorch separated cleanly from healthy leaves in its 20-image pilot; Apple and Tomato show that visually related diseases create more false positives and missed cases.",
            "Tomato is the most challenging pilot because nine target categories create many competing lesion patterns and a large negative set per disease.",
            "Do not compare pilot percentages as final model accuracy: Apple uses 5 images per category, while Strawberry and Tomato use 10.",
            "Recommended next step: complete the planned 200-images-per-class evaluations, keep a held-out validation split for threshold tuning, and compare the OpenAI baseline with the trained ResNet model on the identical test images.",
        ],
        0.85, 1.25, 11.8, 3.9, 17,
    )
    add_footer(slide)

    # Full-dataset local Hugging Face zero-shot baseline.
    hf_apple = ROOT / "experiment_results_huggingface_apple"
    hf_strawberry = ROOT / "experiment_results_huggingface_strawberry"
    hf_tomato = ROOT / "experiment_results_huggingface_tomato"

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Full-Subset Hugging Face Zero-Shot Evaluation", "Free local SigLIP2 baseline: no OpenAI API calls or paid credits")
    add_metric_cards(
        slide,
        [
            ("Apple", "600", "All images: 3 disease classes"),
            ("Strawberry", "400", "All images: leaf scorch + healthy"),
            ("Tomato", "1,800", "All images: 9 disease classes"),
            ("Total", "2,800", "Full 200-image-per-class subset"),
        ],
        0.65, 1.2, 12.0, 1.05,
    )
    add_bullets(
        slide,
        [
            "Model: google/siglip2-base-patch16-224, evaluated locally with disease-specific text candidates.",
            "Protocol: one multiclass prediction per image. The predicted-label confusion matrix and per-class probabilities produce TP, TN, FP, FN, precision, recall, F1, and threshold curves.",
            "This is a true full-subset zero-shot baseline: it was not trained on PlantVillage labels.",
        ],
        0.85, 2.9, 11.6, 1.55, 16,
    )
    full_summary = pd.DataFrame(
        [
            ["Apple", "600", "26.7%", "General zero-shot model struggled with three Apple disease labels"],
            ["Strawberry", "400", "96.8%", "Leaf scorch separated strongly from healthy leaves"],
            ["Tomato", "1,800", "22.1%", "Nine specialist disease labels were difficult zero-shot"],
        ],
        columns=["Plant", "Images", "SigLIP2 accuracy", "Main observation"],
    )
    add_table(slide, full_summary, 0.75, 4.95, 11.9, 1.35, max_rows=3)
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Hugging Face Full Dataset: Apple", "600 Apple images, 200 per disease category")
    add_picture_if_exists(slide, hf_apple / "confusion_matrix.png", 0.65, 1.2, 4.5)
    add_picture_if_exists(slide, hf_apple / "one_vs_rest_metric_comparison.png", 6.75, 1.25, 5.75)
    apple_hf_metrics = read_csv("experiment_results_huggingface_apple/one_vs_rest_confusion_metrics.csv")
    apple_hf_table = apple_hf_metrics[["class", "TP", "TN", "FP", "FN", "precision", "recall", "f1"]].copy()
    apple_hf_table["class"] = apple_hf_table["class"].map(pretty_subset_class)
    for column in ("precision", "recall", "f1"):
        apple_hf_table[column] = apple_hf_table[column].map(pct)
    add_table(slide, apple_hf_table, 0.95, 5.55, 11.3, 0.8, max_rows=3)
    add_bullets(slide, ["Result: zero-shot SigLIP2 favored Apple scab and rarely identified Cedar apple rust; full-set accuracy was 26.7%."], 0.9, 6.48, 11.4, 0.28, 11)
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Hugging Face Full Dataset: Strawberry", "400 Strawberry images: 200 leaf scorch and 200 healthy")
    add_picture_if_exists(slide, hf_strawberry / "confusion_matrix.png", 0.7, 1.25, 4.2)
    add_picture_if_exists(slide, hf_strawberry / "one_vs_rest_metric_comparison.png", 6.3, 1.3, 5.9)
    strawberry_hf_metrics = read_csv("experiment_results_huggingface_strawberry/one_vs_rest_confusion_metrics.csv")
    strawberry_hf_table = strawberry_hf_metrics[["class", "TP", "TN", "FP", "FN", "precision", "recall", "f1"]].copy()
    strawberry_hf_table["class"] = strawberry_hf_table["class"].map(pretty_subset_class)
    for column in ("precision", "recall", "f1"):
        strawberry_hf_table[column] = strawberry_hf_table[column].map(pct)
    add_table(slide, strawberry_hf_table, 1.4, 5.5, 10.6, 0.62, max_rows=2)
    add_bullets(slide, ["Leaf scorch: 187 TP, 200 TN, 0 FP, 13 FN. Full-set multiclass accuracy was 96.8%."], 1.05, 6.3, 11.2, 0.28, 12)
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Hugging Face Full Dataset: Tomato", "1,800 Tomato images, 200 per disease category")
    add_picture_if_exists(slide, hf_tomato / "confusion_matrix.png", 0.55, 1.18, 4.7)
    add_picture_if_exists(slide, hf_tomato / "one_vs_rest_metric_comparison.png", 6.95, 1.25, 5.6)
    tomato_hf_metrics = read_csv("experiment_results_huggingface_tomato/one_vs_rest_confusion_metrics.csv")
    tomato_hf_table = tomato_hf_metrics[["class", "TP", "FP", "FN", "f1"]].copy()
    tomato_hf_table["class"] = tomato_hf_table["class"].map(pretty_subset_class)
    tomato_hf_table["f1"] = tomato_hf_table["f1"].map(pct)
    add_table(slide, tomato_hf_table, 0.85, 5.62, 11.55, 0.78, max_rows=9)
    add_footer(slide)

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "What the Full Zero-Shot Baseline Shows", "SigLIP2 zero-shot versus the supervised ResNet-18 experiment")
    add_picture_if_exists(slide, huggingface_resnet_chart, 0.65, 1.2, 7.0)
    add_bullets(
        slide,
        [
            "SigLIP2 was strong for Strawberry leaf scorch versus healthy, but weak for Apple and Tomato specialist disease categories.",
            "ResNet-18 was trained using PlantVillage labels and evaluated on a separate 15% held-out test split; it is not a direct like-for-like comparison with the zero-shot full-subset scores.",
            "Research conclusion: domain-specific supervised training is substantially more reliable than this general zero-shot baseline for complex PlantVillage disease classification.",
        ],
        8.05, 1.45, 4.25, 2.8, 14,
    )
    add_bullets(slide, ["The full Hugging Face matrices, probability files, and threshold curves are saved in the experiment_results_huggingface_* folders."], 0.85, 6.15, 11.5, 0.4, 11)
    add_footer(slide)

    # Supervised ResNet-18 results for the same balanced subset.
    resnet_apple = ROOT / "experiment_results_resnet_apple"
    resnet_strawberry = ROOT / "experiment_results_resnet_strawberry"
    resnet_tomato = ROOT / "experiment_results_resnet_tomato"

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "Supervised ResNet-18: Full Subset Training", "Separate models trained for Apple, Strawberry, and Tomato")
    add_metric_cards(
        slide,
        [
            ("Training split", "70%", "Stratified per class"),
            ("Validation split", "15%", "Best checkpoint selected by loss"),
            ("Test split", "15%", "Held out during training"),
            ("Model", "ResNet-18", "Pretrained ImageNet weights, 5 epochs"),
        ],
        0.65, 1.2, 12.0, 1.05,
    )
    resnet_summary = pd.DataFrame(
        [
            ["Apple", "600", "90", "98.9%", "3 disease classes"],
            ["Strawberry", "400", "60", "100.0%", "Leaf scorch + healthy"],
            ["Tomato", "1,800", "270", "93.7%", "9 disease classes"],
        ],
        columns=["Plant", "Subset images", "Held-out test", "Test accuracy", "Classes"],
    )
    add_table(slide, resnet_summary, 0.75, 2.8, 11.9, 1.45, max_rows=3)
    add_bullets(
        slide,
        [
            "ResNet sees labels during training, unlike the zero-shot OpenAI and SigLIP2 baselines.",
            "All reported ResNet matrices, TP/TN/FP/FN values, and threshold metrics are calculated only on the held-out test split.",
            "This protocol measures supervised PlantVillage classification performance rather than generalization to field photographs.",
        ],
        0.85, 4.95, 11.6, 1.3, 15,
    )
    add_footer(slide)

    def add_resnet_result_slide(title, subtitle, result_dir, table_path, notes, rows):
        slide = prs.slides.add_slide(blank)
        set_bg(slide)
        add_title(slide, title, subtitle)
        add_picture_if_exists(slide, result_dir / "confusion_matrix.png", 0.55, 1.18, 4.2)
        add_picture_if_exists(slide, result_dir / "one_vs_rest_metric_comparison.png", 5.15, 1.25, 6.7)
        metrics = read_csv(table_path)
        table = metrics[["class", "TP", "TN", "FP", "FN", "precision", "recall", "f1"]].copy()
        table["class"] = table["class"].map(pretty_subset_class)
        for column in ("precision", "recall", "f1"):
            table[column] = table[column].map(pct)
        add_table(slide, table, 0.95, 5.45, 11.45, 0.82 if rows <= 3 else 1.15, max_rows=rows)
        add_bullets(slide, notes, 0.9, 6.45 if rows <= 3 else 6.68, 11.45, 0.28, 11)
        add_footer(slide)

    add_resnet_result_slide(
        "ResNet-18 Held-Out Test: Apple",
        "90-image test split: 30 images per Apple disease category",
        resnet_apple,
        "experiment_results_resnet_apple/one_vs_rest_confusion_metrics.csv",
        ["Test accuracy: 98.9%. One Black rot leaf was predicted as Cedar apple rust; all Apple scab leaves were correct."],
        3,
    )
    add_resnet_result_slide(
        "ResNet-18 Held-Out Test: Strawberry",
        "60-image test split: 30 leaf-scorch and 30 healthy Strawberry leaves",
        resnet_strawberry,
        "experiment_results_resnet_strawberry/one_vs_rest_confusion_metrics.csv",
        ["Test accuracy: 100.0%. Both classes had 30 TP, 30 TN, 0 FP, and 0 FN on the held-out split."],
        2,
    )
    add_resnet_result_slide(
        "ResNet-18 Held-Out Test: Tomato",
        "270-image test split: 30 images per Tomato disease category",
        resnet_tomato,
        "experiment_results_resnet_tomato/one_vs_rest_confusion_metrics.csv",
        ["Test accuracy: 93.7%. The main remaining ambiguity was between visually similar Tomato disease lesions, especially Target Spot false positives."],
        9,
    )

    slide = prs.slides.add_slide(blank)
    set_bg(slide)
    add_title(slide, "ResNet Training Curves", "Loss and validation accuracy across the five-epoch supervised runs")
    add_picture_if_exists(slide, resnet_apple / "training_history.png", 0.55, 1.25, 4.0)
    add_picture_if_exists(slide, resnet_strawberry / "training_history.png", 4.7, 1.25, 4.0)
    add_picture_if_exists(slide, resnet_tomato / "training_history.png", 8.85, 1.25, 4.0)
    add_bullets(
        slide,
        [
            "Each model keeps the epoch with the lowest validation loss before test evaluation.",
            "The curves demonstrate convergence on the controlled PlantVillage images; independent field-image testing would still be required for real-world deployment claims.",
        ],
        0.85, 5.85, 11.5, 0.65, 13,
    )
    add_footer(slide)

    # New OpenAI few-shot reference-image experiments.
    fewshot_runs = [
        ("Potato", "experiment_results_openai_potato_fewshot", 3),
        ("Peach", "experiment_results_openai_peach_fewshot", 2),
        ("Apple", "experiment_results_openai_apple_fewshot", 4),
    ]
    fewshot_summaries = []
    for plant_name, folder, class_count in fewshot_runs:
        summary_path = ROOT / folder / "metrics_summary.json"
        if not summary_path.exists():
            continue
        with summary_path.open(encoding="utf-8") as handle:
            summary = json.load(handle)
        fewshot_summaries.append({"plant": plant_name, "folder": folder,
                                  "class_count": class_count, **summary})

    if fewshot_summaries:
        slide = prs.slides.add_slide(blank)
        set_bg(slide)
        add_title(
            slide,
            "OpenAI Few-Shot Reference-Image Experiments",
            "Five labeled examples per class in each request, followed by one held-out test image",
        )
        cards = [
            (item["plant"], pct(item["accuracy"]),
             f"{item['test_images_scored']} test images | macro F1 {pct(item['macro_f1'])}")
            for item in fewshot_summaries
        ]
        add_metric_cards(slide, cards, 0.7, 1.35, 11.95, 1.15)
        summary_table = pd.DataFrame(
            [[item["plant"], item["class_count"], item["support_images"],
              item["test_images_scored"], pct(item["accuracy"]),
              pct(item["macro_f1"]), pct(item["weighted_f1"])]
             for item in fewshot_summaries],
            columns=["Plant", "Classes", "Reference images", "Test images",
                     "Accuracy", "Macro F1", "Weighted F1"],
        )
        add_table(slide, summary_table, 0.85, 3.0, 11.65, 1.35, max_rows=3)
        add_bullets(
            slide,
            [
                "Each API request included five labeled reference images for every class in that crop plus one query image. The test image label was not supplied to the model.",
                "This is few-shot in-context learning: examples are provided in each prompt; the OpenAI model weights are not fine-tuned.",
                "The balanced test sets contain 50 PlantVillage images per crop. Results measure held-out performance within PlantVillage, not field-photo accuracy.",
            ],
            0.9, 4.8, 11.7, 1.65, 14,
        )
        add_footer(slide)

        for item in fewshot_summaries:
            result_dir = ROOT / item["folder"]
            metrics = read_csv(item["folder"] + "/class_metrics.csv")
            if metrics.empty:
                continue
            table = metrics[["display_name", "support", "precision", "recall",
                             "f1-score", "specificity", "TP", "TN", "FP", "FN"]].copy()
            table.columns = ["Class", "N", "Precision", "Recall", "F1",
                             "Specificity", "TP", "TN", "FP", "FN"]
            for column in ["Precision", "Recall", "F1", "Specificity"]:
                table[column] = table[column].map(pct)

            slide = prs.slides.add_slide(blank)
            set_bg(slide)
            add_title(
                slide,
                f"OpenAI Few-Shot: {item['plant']}",
                f"{item['support_images']} labeled reference images ({5} per class) | "
                f"{item['test_images_scored']} held-out test images | "
                f"accuracy {pct(item['accuracy'])} | macro F1 {pct(item['macro_f1'])}",
            )
            add_picture_if_exists(slide, result_dir / "confusion_matrix.png", 0.55, 1.2, 4.6)
            add_picture_if_exists(slide, result_dir / "classification_metrics.png", 5.1, 1.2, 7.65)
            add_table(slide, table, 0.65, 5.55, 12.0, 1.02, max_rows=4)
            add_bullets(
                slide,
                ["Support images are separate from the test manifest; all test images are evaluated individually with the labeled examples in context."],
                0.78, 6.7, 11.8, 0.25, 10,
            )
            add_footer(slide)

    # Comparable task extension: OpenAI and supervised ResNet Black rot one-vs-rest.
    openai_grape_metrics = read_csv(
        "experiment_results_openai_grape_black_rot_fresh/one_vs_rest_confusion_metrics.csv"
    )
    resnet_grape_metrics = read_csv(
        "experiment_results_resnet_grape_black_rot_ovr/one_vs_rest_metrics.csv"
    )
    resnet_grape_cm = read_csv(
        "experiment_results_resnet_grape_black_rot_ovr/confusion_matrix.csv", 
    )
    if not openai_grape_metrics.empty and not resnet_grape_metrics.empty and not resnet_grape_cm.empty:
        comparison_chart = save_grape_black_rot_comparison_chart(
            openai_grape_metrics, resnet_grape_metrics
        )
        confusion_chart = save_grape_black_rot_confusion_comparison(
            openai_grape_metrics, resnet_grape_cm.set_index(resnet_grape_cm.columns[0])
        )
        openai_row = openai_grape_metrics.iloc[0]
        resnet_row = resnet_grape_metrics.iloc[0]

        slide = prs.slides.add_slide(blank)
        set_bg(slide)
        add_title(
            slide,
            "Grape Black Rot: OpenAI vs ResNet-18",
            "One-vs-rest classification | Black rot positive, Esca + Leaf blight + healthy negative",
        )
        add_picture_if_exists(slide, comparison_chart, 0.7, 1.2, 6.2)
        comparison_table = pd.DataFrame([
            ["OpenAI vision", 100, "0.70", pct(openai_row["accuracy"]),
             pct(openai_row["precision"]), pct(openai_row["recall"]),
             pct(openai_row["f1"]), pct(openai_row["specificity"])],
            ["ResNet-18", 610, "0.50", pct(resnet_row["accuracy"]),
             pct(resnet_row["precision"]), pct(resnet_row["recall"]),
             pct(resnet_row["f1"]), pct(resnet_row["specificity"])],
        ], columns=["Model", "Test N", "Threshold", "Accuracy", "Precision",
                    "Recall", "F1", "Specificity"])
        add_table(slide, comparison_table, 0.8, 4.65, 11.8, 0.95, max_rows=2)
        add_bullets(
            slide,
            [
                "OpenAI: 50 Black rot + 50 other grape leaves; threshold 0.70; TP/TN/FP/FN = "
                f"{int(openai_row['TP'])}/{int(openai_row['TN'])}/{int(openai_row['FP'])}/{int(openai_row['FN'])}.",
                "ResNet: 177 Black rot + 433 other grape leaves from a stratified held-out split; "
                "threshold 0.50; TP/TN/FP/FN = "
                f"{int(resnet_row['true_positive'])}/{int(resnet_row['true_negative'])}/"
                f"{int(resnet_row['false_positive'])}/{int(resnet_row['false_negative'])}.",
                "Scores are descriptive, not a controlled head-to-head: test images, sample sizes, "
                "and decision thresholds differ.",
            ],
            0.85, 5.8, 11.8, 1.0, 11,
        )
        add_footer(slide)

        slide = prs.slides.add_slide(blank)
        set_bg(slide)
        add_title(
            slide,
            "Grape Black Rot: Confusion Matrices",
            "Each panel uses that model's saved test set; counts are not normalized",
        )
        add_picture_if_exists(slide, confusion_chart, 2.0, 1.25, 9.0)
        add_bullets(
            slide,
            [
                "OpenAI marked all 50 Black rot test leaves positive, with 29 of 50 other grape leaves also marked positive.",
                "ResNet correctly classified all 610 images in its PlantVillage held-out split.",
                "PlantVillage has controlled image conditions; test on independent field photographs before making real-world performance claims.",
            ],
            0.9, 5.85, 11.7, 0.95, 12,
        )
        add_footer(slide)

    prs.save(PPTX_PATH)
    print(PPTX_PATH)


if __name__ == "__main__":
    main()
