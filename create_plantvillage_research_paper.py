"""Create a research-paper draft from the PlantVillage experiment artifacts."""

from pathlib import Path
import csv
import json
import math

import matplotlib.pyplot as plt
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "plantvillage_vision_models_research_paper_final.docx"
ASSETS = ROOT / "plantvillage_paper_assets"
ASSETS.mkdir(exist_ok=True)

GREEN = "286E58"
INK = "24302A"
PALE = "EAF2EE"
GRAY = "65716B"


def csv_rows(relpath):
    path = ROOT / relpath
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def json_obj(relpath):
    path = ROOT / relpath
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x, digits=1):
    try:
        return f"{float(x) * 100:.{digits}f}%"
    except (ValueError, TypeError):
        return "—"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=75, start=90, bottom=75, end=90):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for m, val in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{m}"))
        if node is None:
            node = OxmlElement(f"w:{m}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")


def keep_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)


def add_table(doc, headers, rows, widths=None, font_size=8.5):
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    keep_header(table.rows[0])
    for i, label in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = str(label)
        set_cell_shading(cell, GREEN)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        for p in cell.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in p.runs:
                run.bold = True
                run.font.name = "Aptos"
                run.font.size = Pt(font_size)
                run.font.color.rgb = RGBColor(255, 255, 255)
    for idx, values in enumerate(rows):
        cells = table.add_row().cells
        for i, value in enumerate(values):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cells[i])
            if idx % 2 == 1:
                set_cell_shading(cells[i], "F3F7F4")
            for p in cells[i].paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.name = "Aptos"
                    run.font.size = Pt(font_size)
                    run.font.color.rgb = RGBColor.from_string(INK)
        if widths:
            for i, width in enumerate(widths):
                cells[i].width = Inches(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def add_body(doc, text, style=None):
    p = doc.add_paragraph(style=style)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.08
    p.add_run(text)
    return p


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        p.add_run(item)


def heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.paragraph_format.keep_with_next = True
    return p


def add_figure(doc, path, caption, width=6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(path), width=Inches(width))
    cp = doc.add_paragraph(caption, style="Caption")
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER


def make_blackrot_figures(openai, resnet):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "Specificity"]
    keys = ["accuracy", "precision", "recall", "f1", "specificity"]
    x = list(range(len(keys)))
    fig, ax = plt.subplots(figsize=(8.5, 4.1), dpi=200)
    width = 0.34
    a = [float(openai[k]) for k in keys]
    b = [float(resnet[k]) for k in keys]
    bars_a = ax.bar([i - width / 2 for i in x], a, width, label="OpenAI vision (n=100)", color="#C18B22")
    bars_b = ax.bar([i + width / 2 for i in x], b, width, label="ResNet-18 (n=610)", color="#286E9B")
    ax.bar_label(bars_a, fmt="%.2f", fontsize=8, padding=2)
    ax.bar_label(bars_b, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.16)
    ax.set_ylabel("Score")
    ax.set_title("Black rot versus other grape classes")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    chart = ASSETS / "black_rot_model_comparison.png"
    fig.savefig(chart, bbox_inches="tight")
    plt.close(fig)

    open_cm = [[int(openai["TN"]), int(openai["FP"])], [int(openai["FN"]), int(openai["TP"])]]
    res_cm = [[int(resnet["true_negative"]), int(resnet["false_positive"])],
              [int(resnet["false_negative"]), int(resnet["true_positive"])]]
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 3.6), dpi=200)
    for ax, cm, title in zip(axes, (open_cm, res_cm), ("OpenAI (n=100)", "ResNet-18 (n=610)")):
        ax.imshow(cm, cmap="Blues", vmin=0)
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r][c]), ha="center", va="center", fontsize=12, color="#202820")
        ax.set_xticks([0, 1], ["Other", "Black rot"])
        ax.set_yticks([0, 1], ["Other", "Black rot"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)
    fig.tight_layout()
    matrix = ASSETS / "black_rot_confusion_matrices.png"
    fig.savefig(matrix, bbox_inches="tight")
    plt.close(fig)
    return chart, matrix


def make_plantvillage_to_real_chart(plantvillage, real):
    metrics = ["Accuracy", "Precision", "Recall", "F1", "Specificity"]
    keys = ["accuracy", "precision", "recall", "f1", "specificity"]
    x = list(range(len(keys)))
    pv = [float(plantvillage[k]) for k in keys]
    rd = [float(real[k]) for k in keys]
    fig, ax = plt.subplots(figsize=(8.2, 4.1), dpi=200)
    width = 0.34
    bars1 = ax.bar([i - width / 2 for i in x], pv, width, label="PlantVillage OpenAI (n=100)", color="#C18B22")
    bars2 = ax.bar([i + width / 2 for i in x], rd, width, label="Real COCO OpenAI (n=20)", color="#286E9B")
    ax.bar_label(bars1, fmt="%.2f", fontsize=8, padding=2)
    ax.bar_label(bars2, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Black rot one-vs-rest: PlantVillage and real-image set")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    path = ASSETS / "plantvillage_to_real_black_rot.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def setup_document():
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(.72)
    section.bottom_margin = Inches(.7)
    section.left_margin = Inches(.78)
    section.right_margin = Inches(.78)
    styles = doc.styles
    styles["Normal"].font.name = "Aptos"
    styles["Normal"].font.size = Pt(10)
    styles["Normal"].font.color.rgb = RGBColor.from_string(INK)
    for name, size in (("Title", 25), ("Heading 1", 16), ("Heading 2", 12)):
        styles[name].font.name = "Aptos Display"
        styles[name].font.size = Pt(size)
        styles[name].font.bold = True
        styles[name].font.color.rgb = RGBColor.from_string(GREEN)
    styles["Caption"].font.name = "Aptos"
    styles["Caption"].font.size = Pt(8)
    styles["Caption"].font.italic = True
    # Header and page number footer.
    header = section.header.paragraphs[0]
    header.text = "PLANTVILLAGE LEAF DISEASE EXPERIMENTS  |  MANUSCRIPT DRAFT"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for run in header.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string(GRAY)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Research manuscript draft  •  ")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    footer._p.append(fld)
    for run in footer.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string(GRAY)
    return doc


def main():
    doc = setup_document()
    grape_openai = csv_rows("experiment_results_openai_grape_black_rot_fresh/one_vs_rest_confusion_metrics.csv")[0]
    grape_resnet = csv_rows("experiment_results_resnet_grape_black_rot_ovr/one_vs_rest_metrics.csv")[0]
    real_class_rows = csv_rows("experiment_results_openai_grape_real_20/per_class_metrics.csv")
    real_blackrot = next(row for row in real_class_rows if row["class"] == "black_rot")
    real_esca = next(row for row in real_class_rows if row["class"] == "esca")
    real_powdery = next(row for row in real_class_rows if row["class"] == "powdery_mildew")
    real_healthy = next(row for row in real_class_rows if row["class"] == "healthy")
    real_aggregate = json_obj("experiment_results_openai_grape_real_20/aggregate_metrics.json")
    coco_crop_aggregate = json_obj("experiment_results_openai_grape_coco_crops_ovr_500/aggregate_metrics.json")
    coco_crop_classes = csv_rows("experiment_results_openai_grape_coco_crops_ovr_500/per_class_metrics.csv")
    chart, matrices = make_blackrot_figures(grape_openai, grape_resnet)
    real_comparison_chart = make_plantvillage_to_real_chart(grape_openai, real_blackrot)

    # Title page / abstract.
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(46)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("From Prompted Vision Models to Supervised CNNs")
    run.bold = True
    run.font.name = "Aptos Display"
    run.font.size = Pt(25)
    run.font.color.rgb = RGBColor.from_string(GREEN)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("An iterative PlantVillage study of leaf-disease recognition with Gemini-labeled baselines, OpenAI vision, and ResNet-18")
    r.italic = True
    r.font.size = Pt(13)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(10)
    r = p.add_run("Manuscript version | 7 December 2026 | Author(s): add names and affiliations")
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor.from_string(GRAY)

    heading(doc, "Abstract", 1)
    add_body(doc,
        "This manuscript documents an evolving image-based plant-disease experiment using PlantVillage leaf photographs. "
        "The work began with small closed-world and open-world multimodal model evaluations, expanded into disease-versus-rest prompts with confidence thresholds, "
        "added few-shot in-context reference images for Potato, Peach, and Apple, and then trained supervised ResNet-18 classifiers on labeled crop subsets. "
        "The latest focused experiment evaluated Grape Black rot against Esca, Leaf blight, and healthy leaves. The saved OpenAI vision run scored 71.0% accuracy and 0.775 F1 on 100 test images (50 positive, 50 negative), while the supervised ResNet-18 scored 100% on a separate 610-image held-out PlantVillage split. "
        "On 20 images from a user-supplied real-image COCO validation set, OpenAI Black rot accuracy was 55.0% and recall was 0% at the same 0.70 threshold; the apparent 16-point accuracy decline is observational because the test sets and annotation semantics differ. "
        "A follow-up real-image few-shot COCO experiment planned 500 grape images but could score only 402 before API credits were exhausted; on those 402 images, labelwise accuracy was 63.5%, exact-match accuracy 18.2%, and macro F1 34.2%. This partial multi-label result is not directly comparable to PlantVillage accuracy. "
        "A subsequent crop-level one-vs-rest study supplied 21 labeled COCO box crops as in-context references and scored 500 balanced test crops. Top-1 accuracy was 38.8%, labelwise accuracy 71.5%, exact-match accuracy 29.6%, and macro F1 30.9% at confidence threshold 0.70; Black rot recall was 5.6%. These are crop-classification results on COCO-annotated boxes, not object-localization results. "
        "Across the earlier few-shot runs, OpenAI vision reached 98.0% accuracy on Potato, 100.0% on Peach, and 96.0% on Apple, each on 50 test images. "
        "A subsequent 500-image few-shot evaluation scored 479/500 images correctly (95.8% pooled accuracy): 96.4% on Potato (167 images), 98.8% on Peach (167), and 92.2% on Apple (166), using five labeled support images per class in each request. "
        "ResNet-18 crop-specific held-out accuracies were 98.9% for Apple, 100.0% for Strawberry, and 93.7% for Tomato. "
        "These results are promising within the controlled PlantVillage domain but are not a fair head-to-head model comparison, do not establish field performance, and are affected by small samples and artifact-provenance inconsistencies in the earliest runs. "
        "The paper therefore presents a reproducible project record and a cautious analysis rather than a clinical or deployment claim.")
    add_body(doc, "Keywords: plant disease recognition; PlantVillage; vision-language models; few-shot prompting; ResNet-18; one-vs-rest; dataset shift")

    heading(doc, "1. Introduction and problem definition", 1)
    add_body(doc,
        "Plant disease identification from leaf images is a visual recognition problem with practical value for early screening, but disease classes often share colors, lesion shapes, and spatial patterns. "
        "A model may also confuse the task of recognizing a diseased leaf with the more demanding task of naming the specific disease. "
        "The project addresses this distinction by testing whole-image multiclass classification, binary disease-versus-rest decisions, and a supervised multiclass model whose class probabilities can be thresholded one class at a time.")
    add_body(doc,
        "Let x be an RGB leaf image and y its PlantVillage folder label. In a C-class closed-world task, a classifier produces p(y=c|x) for c in the selected label set and predicts the most probable class. "
        "For a target disease d, the one-vs-rest task is y_d=1 when y=d and y_d=0 otherwise; a score s_d(x) is converted to a positive detection when s_d(x)≥τ. "
        "The threshold τ changes the trade-off among precision, recall, false-positive rate, and false-negative rate. "
        "The work also includes open-world outputs where a model may answer Unknown or provide a free-form diagnosis; these abstentions must be counted explicitly rather than silently removed.")
    heading(doc, "Research questions", 2)
    add_bullets(doc, [
        "How did prompt format and evaluation framing (closed-world, open-world, binary, and one-vs-rest) affect observed disease-recognition behavior?",
        "Can a small number of labeled reference images in the prompt support useful crop-specific few-shot classification without fine-tuning model weights?",
        "How does a supervised ImageNet-pretrained ResNet-18 perform on held-out PlantVillage splits, including the focused Grape Black rot-versus-rest task?",
        "Which conclusions are supported by the saved experiment artifacts, and which require better controlled, external validation?",
    ])
    heading(doc, "Project contributions", 2)
    add_bullets(doc, [
        "A chronological record spanning prompt-only vision evaluations, thresholded one-vs-rest screening, few-shot in-context prompting, local zero-shot SigLIP2, and supervised ResNet-18 training.",
        "Per-image manifests and prediction outputs for several runs, enabling confusion matrices and class-level metrics to be reconstructed from the workspace.",
        "A focused grape Black rot comparison that makes test-set sizes, thresholds, and non-equivalent protocols explicit.",
        "A candid audit of missing predictions, inconsistent historical metadata, small samples, and domain limitations that should be resolved before publication.",
    ])

    heading(doc, "2. Related work", 1)
    add_body(doc,
        "Mohanty, Hughes, and Salathé introduced a widely used PlantVillage image-classification study based on 54,306 images covering 14 crop species and 26 disease or healthy categories. "
        "They reported strong performance under dataset-based evaluation while noting the distinction between controlled image collections and practical deployment conditions [1]. "
        "The present project uses PlantVillage for iterative prototyping and inherits the same limitation: high in-domain scores do not by themselves establish accuracy under field backgrounds, lighting, devices, cultivars, or disease stages.")
    add_body(doc,
        "ResNet was introduced by He et al. as a residual-learning architecture that uses shortcut connections to make deep networks easier to optimize [2]. "
        "This project used an ImageNet-pretrained ResNet-18 and replaced its final layer with crop-specific disease labels. The task is transfer learning: the network is fine-tuned on labeled PlantVillage images, unlike prompted API evaluations and the local SigLIP2 zero-shot baseline.")
    add_body(doc,
        "The project’s own related experimental stages form a practical comparison of interaction paradigms. The Gemini-labeled early results explored constrained answer choices and abstention; later OpenAI runs used structured disease decisions, confidence scores, and visual evidence descriptions; few-shot prompts supplied reference images at inference time; and ResNet-18 learned a task-specific decision boundary from labeled training data. "
        "These are not equivalent model conditions: model exposure, labels, thresholds, prompt content, test samples, and evaluation rules differ. The comparison is therefore framed as a project-wide method study, not a vendor leaderboard.")
    add_body(doc,
        "Current provider documentation confirms that both Gemini and OpenAI vision interfaces accept image content together with text instructions [3,4]. "
        "Those capabilities motivate the prompt-based experimental arms, but the present manuscript reports only the project’s saved behavior and does not infer model performance from provider documentation.")

    heading(doc, "3. Dataset and experimental materials", 1)
    add_body(doc,
        "The primary source was the extracted PlantVillage color-image folder tree. Folder names supplied ground-truth labels. "
        "The grape study used four canonical labels: Black rot, Esca (including the Black Measles folder alias), Leaf blight (including Isariopsis Leaf Spot), and healthy. "
        "The local grape collection comprised 4,062 images: 1,180 Black rot, 1,383 Esca, 1,076 Leaf blight, and 423 healthy. "
        "The renamed Grape_abc folder used in the final run was verified in the project workflow against the archive’s Black rot folder by matching all 1,180 filenames.")
    add_table(doc, ["Crop/task subset", "Classes", "Images and protocol"], [
        ["Grape full set", "Black rot, Esca, Leaf blight, healthy", "4,062 source images; stratified 70/15/15 for ResNet"],
        ["Apple few-shot", "Scab, Black rot, Cedar apple rust, healthy", "50 test images; 5 support images per class"],
        ["Potato few-shot", "Early blight, Late blight, healthy", "50 test images; 5 support images per class"],
        ["Peach few-shot", "Bacterial spot, healthy", "50 test images; 5 support images per class"],
        ["Fixed cross-crop subset", "17 folders: Apple, Grape, Strawberry, Tomato", "3,400 total; 200 sampled images per folder"],
    ], font_size=8.3)
    add_body(doc,
        "A separate fixed four-crop subset contained 3,400 images across 17 PlantVillage folders (including three grape disease folders and Strawberry healthy). A further local SigLIP2 run evaluated 2,800 images (Apple 600, Strawberry 400, Tomato 1,800). "
        "The exact samples differ across several project phases; only runs with the same manifest, labels, and evaluation rules should be treated as directly paired.")
    add_body(doc,
        "The real-image extension used the user-supplied Roboflow COCO export `grape-disease-sam3-Nov 2026 Vz 2.v1i.coco`, documented as 700 images. Its split contains 679 training images and 21 validation images. "
        "The validation annotations include Black rot, Esca, Powdery mildew, and healthy leaf instances. The evaluation selected 20 of the 21 validation images, retained every disease-positive image, and omitted one healthy-only image; image-level ground-truth labels were derived by marking a category present if any COCO instance of that category was annotated. "
        "This flattening of box labels to image-level presence does not evaluate localization quality.")

    heading(doc, "4. Methods and experiment evolution", 1)
    heading(doc, "4.1 Early Gemini-labeled prompt experiments", 2)
    add_body(doc,
        "The earliest saved outputs are labeled Gemini in their metric CSV files. They explored closed-world predictions and small sample sizes, followed by a larger multiclass run. "
        "A closed-world prompt restricts the answer to the candidate labels; open-world variants permit Unknown or a diagnosis outside the fixed set. "
        "This stage surfaced an operational issue that remained important later: invalid, rejected, and missing predictions can materially change reported accuracy and must be included in the denominator or separately reported.")
    heading(doc, "4.2 OpenAI vision: grape multiclass, binary, and one-vs-rest", 2)
    add_body(doc,
        "The subsequent OpenAI work evaluated a four-class grape diagnosis task, an Esca-versus-healthy task, and disease-specific one-vs-rest prompts. "
        "For the mixed-negative Esca task, the prompt described visible Esca signs and the likely alternatives; the output included a target probability and alternative diagnosis. "
        "For the later cross-crop one-vs-rest pilots, the model received a disease-specific prompt and returned JSON fields for target presence, confidence, and visual evidence; a score threshold determined positive calls.")
    add_body(doc,
        "A broader one-vs-rest study evaluated 50 positive examples per grape disease and counted target detections, false detections, and uncertain answers. Because the saved summary is centered on positive support and reports uncertainty separately, its precision/recall/F1 values are not directly interchangeable with a complete TP/TN/FP/FN evaluation unless the uncertainty policy is fixed.")
    heading(doc, "4.3 OpenAI few-shot in-context experiments", 2)
    add_body(doc,
        "The Potato, Peach, and Apple experiments supplied five labeled reference images per class in each API request, then asked for a prediction on one held-out query image. "
        "Support images were distinct from the 50-image test set. This is in-context few-shot evaluation, not model fine-tuning: model weights were not trained on these support examples.")
    add_body(doc,
        "The expanded follow-up allocated 500 held-out query images across the three crops: Potato 167, Peach 167, and Apple 166. Five support images per class were shown on every request, corresponding to 15 Potato support images, 10 Peach support images, or 20 Apple support images per prompt. "
        "A capacity-aware splitter preserved disjoint support/query images and balanced each test set as evenly as class availability allowed. The API made one request per query image. This is still few-shot in-context learning, not training or fine-tuning model weights.")
    heading(doc, "4.4 Supervised ResNet-18", 2)
    add_body(doc,
        "The ResNet implementation uses torchvision ResNet-18 with ImageNet initialization, a newly initialized final classification layer, image augmentation during training, AdamW optimization, and cross-entropy loss. "
        "Crop runs in the fixed 200-image-per-class subset used stratified train/validation/test manifests, generally 70/15/15; best checkpoints were selected by validation loss. "
        "The newest grape one-vs-rest run explicitly trained two output classes—Black rot versus all other grape categories—with weighted cross-entropy, a 0.5 threshold, 15 epochs, and 224×224 inputs. Its split was 2,843 train, 609 validation, and 610 test images; the test set was not used for fitting.")
    heading(doc, "4.5 Additional local zero-shot baseline", 2)
    add_body(doc,
        "A local Hugging Face SigLIP2 model (google/siglip2-base-patch16-224) was evaluated using disease-specific text candidates without training on the PlantVillage labels. This extension is included for completeness because it is saved in the maintained project results, but the central comparison requested here concerns Gemini-labeled/OpenAI vision and ResNet-18.")
    heading(doc, "4.6 OpenAI evaluation on real-image COCO data", 2)
    add_body(doc,
        "One OpenAI vision request evaluated each of the 20 selected validation images. The prompt independently assessed the presence of Black rot, Esca, Powdery mildew, and a healthy leaf instance; multiple labels were allowed per image. "
        "A prediction was positive at model-reported confidence 0.70, matching the nominal threshold of the earlier OpenAI grape Black rot-versus-rest run. Because all 20 selected images have at least one healthy-instance annotation, specificity for the healthy label is undefined. "
        "All 20 responses parsed successfully. Confidence values are model-reported scores and were not calibrated.")
    heading(doc, "4.7 Five-image few-shot evaluation on real COCO grape data", 2)
    add_body(doc,
        "A follow-up experiment used the same user-provided COCO export but sampled 500 test images from its 679-image `train` partition because the `valid` partition contains only 21 images. Five labeled support images were selected from the source partition and kept disjoint from the 500-image test manifest. The same five support images were included in each query prompt; all five carry all four categories in the COCO image-level labels, so each category has five positive support examples. This is in-context prompting, not model fine-tuning. "
        "The model produced independent presence confidences for Black rot, Esca, Powdery mildew, and healthy leaf instances. A fixed 0.70 threshold converted each confidence into a binary label. The source COCO instance annotations were flattened to image-level presence, and categories could co-occur. The API exhausted its available credits after 402 successful predictions; 98 planned test images therefore have no scored output.")
    heading(doc, "4.8 COCO leaf-crop one-vs-rest evaluation", 2)
    add_body(doc,
        "The crop-level follow-up applied `crop_coco_by_category.py` to the COCO bounding boxes using a 10% margin. The on-disk dataset contains 679 images in `train` and 21 in `valid`; the 21 validation images supplied 21 distinct reference crops, while 500 distinct training images supplied one test crop each. The class-balanced test set contained 125 crops per category. Reference counts were Black rot 6, Esca 3, Powdery mildew 5, and healthy 7; the reference set was constrained by the category distribution in the small validation split. "
        "Each OpenAI request included all 21 labeled reference crops and one test crop. Model-reported confidence scores were thresholded at 0.70 to compute four category-specific one-vs-rest decisions. This is in-context prompting, not fine-tuning. COCO bbox categories served as crop-level truth labels; all 500 API responses parsed successfully. The use of training-partition images as test crops and validation-partition crops as references is a custom split, not an official validation benchmark.")

    heading(doc, "5. Evaluation metrics", 1)
    add_body(doc,
        "For positive class d, precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2·precision·recall/(precision+recall), specificity=TN/(TN+FP), and accuracy=(TP+TN)/(TP+TN+FP+FN). "
        "Macro F1 averages class F1 values without weighting by support; weighted F1 weights each class by its support. A rejected or parse-error output is not a correct classification. "
        "In threshold sweeps, metrics must be interpreted at the explicitly stated threshold; choosing the best threshold on the test set would make the reported score optimistic. The project’s saved threshold sweeps are exploratory unless a separate validation set was used to select the final threshold.")
    add_body(doc,
        "For the COCO real-image run, category labels are multi-label image-level presence indicators. Labelwise accuracy averages the 20×4 binary decisions; exact-match accuracy requires every label for an image to be correct; micro and macro scores summarize the flattened label decisions. A category with no negative examples has undefined specificity.")
    add_body(doc,
        "For the crop-level one-vs-rest run, each test crop has one COCO box category. Labelwise accuracy counts the four category-present/category-absent decisions separately. Exact-match accuracy requires all four thresholded decisions to reproduce the crop's one-hot category label; top-1 accuracy selects the category with the highest score. Per-category precision, recall, F1, specificity, and balanced accuracy use the fixed 0.70 threshold.")

    heading(doc, "6. Results", 1)
    heading(doc, "6.1 Early Gemini-labeled grape results", 2)
    add_table(doc, ["Saved run", "Manifest N", "Reported scored N", "Accuracy", "Macro F1", "Invalid/rejected"], [
        ["5-test closed", "5", "5", "80.0%", "90.0%", "1"],
        ["20-test closed", "20", "3", "100.0%", "100.0%", "0"],
        ["100-test closed", "100", "42", "90.5%", "95.5%", "4"],
        ["Multiclass closed", "400", "21", "14.3%", "16.7%", "18 rejected/error"],
    ], font_size=8.1)
    add_body(doc,
        "Table 2 reproduces the saved summary CSV fields and places manifest size beside reported prediction count. The 20-test run’s metric file reports only 3 images; the 100-test run reports 42 total images, 38 valid predictions, and 4 invalid/error predictions despite a 100-row manifest; and the 400-row multiclass manifest has a 21-image summary with 18 rejected/error predictions. "
        "These discrepancies prevent treating the early scores as full-manifest benchmark results. The 5-test score is also too small for stable estimates.")
    add_body(doc,
        "There is also a model-provenance discrepancy: historical metric files label these runs Gemini, whereas the current file named gemini_plant_eval.py now contains an OpenAI model ID and OpenAI API code. "
        "Without archived request metadata or the exact contemporaneous source revision, the historical provider/model identity cannot be independently verified. The results are therefore called Gemini-labeled in this manuscript, not a verified model-version benchmark.")

    heading(doc, "6.2 Grape OpenAI prompt-based results", 2)
    add_table(doc, ["Experiment", "N and setup", "Accuracy", "Precision", "Recall", "F1 / macro F1", "Specificity"], [
        ["Closed-world 4-class", "20 images; 18 valid, 2 rejected/error", "65.0%", "57.5% macro", "65.0% macro", "60.4% macro", "—"],
        ["Esca vs mixed negatives", "40 images; 10 Esca, 30 other; best saved F1 threshold 0.02", "—", "31.0%", "90.0%", "46.2%", "33.3% derived"],
        ["Grape disease-vs-rest", "50 positive examples per target; uncertainty tracked", "—", "Esca 85.7%; Leaf blight 72.7%; Black rot 48.0%", "Esca 12%; Leaf blight 48%; Black rot 94%", "Esca 21.1%; Leaf blight 57.8%; Black rot 63.5%", "—"],
        ["Black rot vs rest (fresh)", "100 images; 50 positive/50 negative; threshold 0.70", "71.0%", "63.3%", "100.0%", "77.5%", "42.0%"],
    ], font_size=7.7)
    add_body(doc,
        "In the fresh Black rot run, TP/TN/FP/FN were 50/21/29/0. The classifier caught every sampled Black rot leaf but labeled 29 of 50 negative grape leaves as Black rot. "
        "For Esca versus mixed negatives, the saved best F1 was 0.462 at threshold 0.02 (precision 0.310, recall 0.900); at threshold 0.50, the saved sweep reported no positive predictions. This illustrates why threshold-specific results and the negative-class composition matter.")

    heading(doc, "6.3 Cross-crop OpenAI one-vs-rest pilot results", 2)
    apple_rows = csv_rows("experiment_results_openai_apple_pilot/one_vs_rest_confusion_metrics.csv")
    strawberry_rows = csv_rows("experiment_results_openai_strawberry_pilot/one_vs_rest_confusion_metrics.csv")
    tomato_rows = csv_rows("experiment_results_openai_tomato_pilot/one_vs_rest_confusion_metrics.csv")
    pilot_rows = []
    for r in apple_rows + strawberry_rows + tomato_rows:
        pilot_rows.append([r["target_disease"], f"{r['positive_images']}+{r['negative_images']}", r["threshold"],
                           pct(r["precision"]), pct(r["recall"]), pct(r["f1"]),
                           f"{r['TP']}/{r['TN']}/{r['FP']}/{r['FN']}"])
    add_table(doc, ["Target disease", "Pos+neg N", "τ", "Precision", "Recall", "F1", "TP/TN/FP/FN"], pilot_rows, font_size=7.4)
    add_body(doc,
        "These pilot runs used 5 positive images and 10 negatives per Apple target, 10 positives and 10 negatives for Strawberry leaf scorch, and 10 positives plus 80 negatives for each Tomato target. "
        "Apple Cedar apple rust was the strongest Apple pilot (F1 66.7%); Tomato results varied widely, with Septoria leaf spot F1 54.5% and Target Spot F1 11.8%; Strawberry leaf scorch was 100% on 20 images. "
        "These are small pilot estimates at τ=0.70. The 810 Tomato API requests represent nine 90-image target-vs-rest evaluations and reuse images across target tasks, not 810 unique photographs.")

    heading(doc, "6.4 OpenAI few-shot results", 2)
    fewshot = [
        ("Potato", "experiment_results_openai_potato_fewshot/metrics_summary.json", 3),
        ("Peach", "experiment_results_openai_peach_fewshot/metrics_summary.json", 2),
        ("Apple", "experiment_results_openai_apple_fewshot/metrics_summary.json", 4),
    ]
    rows = []
    for plant, file, classes in fewshot:
        s = json_obj(file)
        rows.append([plant, classes, s.get("support_images", "—"), s.get("test_images_scored", "—"),
                     pct(s.get("accuracy")), pct(s.get("macro_precision")), pct(s.get("macro_recall")),
                     pct(s.get("macro_f1")), pct(s.get("weighted_f1"))])
    add_table(doc, ["Crop", "Classes", "Support N", "Test N", "Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1"], rows, font_size=7.6)
    add_body(doc,
        "These few-shot results are in-context classification outcomes, not fine-tuned model results. Each crop used a balanced 50-image test set and five support images per class. "
        "A 100% score on 50 Peach test images is encouraging but still has substantial sampling uncertainty and is specific to the PlantVillage test sample.")
    fs_class_rows = []
    for plant, folder, _summary, _classes in [
        ("Potato", "experiment_results_openai_potato_fewshot", None, 3),
        ("Peach", "experiment_results_openai_peach_fewshot", None, 2),
        ("Apple", "experiment_results_openai_apple_fewshot", None, 4),
    ]:
        for row in csv_rows(f"{folder}/class_metrics.csv"):
            fs_class_rows.append([plant, row.get("display_name", row.get("class", "")), row.get("support", ""),
                                  pct(row.get("precision")), pct(row.get("recall")), pct(row.get("f1-score")),
                                  pct(row.get("specificity")),
                                  f"{row.get('TP','')}/{row.get('TN','')}/{row.get('FP','')}/{row.get('FN','')}"])
    add_table(doc, ["Crop", "Class", "N", "Precision", "Recall", "F1", "Specificity", "TP/TN/FP/FN"],
              fs_class_rows, font_size=7.0)

    heading(doc, "Expanded five-shot evaluation: 500 test images", 3)
    fewshot500 = json_obj("experiment_results_openai_fewshot_500total/aggregate_metrics.json")
    fewshot500_crops = csv_rows("experiment_results_openai_fewshot_500total/crop_metrics_summary.csv")
    fewshot500_classes = csv_rows("experiment_results_openai_fewshot_500total/per_class_metrics.csv")
    crop_rows = []
    for row in fewshot500_crops:
        crop_rows.append([
            row["plant"], row["test_images_selected"], row["support_images_per_prompt"],
            pct(row["accuracy"]), pct(row["macro_precision"]), pct(row["macro_recall"]),
            pct(row["macro_f1"]), pct(row["weighted_f1"]),
        ])
    add_table(doc, ["Crop", "Test N", "Support images/request", "Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1"], crop_rows, font_size=7.6)
    add_body(doc,
        f"Across all three crop-specific tasks, {fewshot500['correct_predictions']}/{fewshot500['test_images_total']} predictions were correct ({pct(fewshot500['accuracy_all_images'])} pooled image accuracy), with {fewshot500['parse_errors']} parse errors. "
        f"The unweighted mean F1 across the nine crop-specific classes was {pct(fewshot500['macro_f1_mean_across_all_9_classes'])}; support-weighted F1 pooled across these classes was {pct(fewshot500['weighted_f1_pooled_by_class_support'])}. "
        "These pooled values summarize three separate crop-specific classifiers/prompts; the 500 images do not form one shared taxonomy or universal plant classifier.")
    class_rows_500 = []
    for row in fewshot500_classes:
        class_rows_500.append([
            row["plant"], row["display_name"], row["support"], pct(row["precision"]), pct(row["recall"]),
            pct(row["f1-score"]), pct(row["specificity"]),
            f"{row['TP']}/{row['TN']}/{row['FP']}/{row['FN']}",
        ])
    add_table(doc, ["Crop", "Class", "N", "Precision", "Recall", "F1", "Specificity", "TP/TN/FP/FN"], class_rows_500, font_size=6.8)
    add_figure(doc, ROOT / "experiment_results_openai_fewshot_500total" / "crop_metrics_comparison.png",
               "Figure 5. Crop-level scores for the 500-image in-context few-shot evaluation.", 5.9)
    add_figure(doc, ROOT / "experiment_results_openai_fewshot_500total" / "confusion_matrices_all_crops.png",
               "Figure 6. Crop-specific confusion matrices for Potato (n=167), Peach (n=167), and Apple (n=166).", 6.3)
    add_body(doc,
        "Compared with the earlier 50-image results, accuracy changed from 98.0% to 96.4% for Potato, 100.0% to 98.8% for Peach, and 96.0% to 92.2% for Apple. "
        "The old 50-image test manifests are subsets of the expanded test sets, and the support manifests are identical within each crop. Therefore this is an expanded, overlapping test cohort rather than an independent replication. "
        "The expanded run re-queried the images; output variation can reflect both the larger denominator and API response variability. The five examples were supplied in-context on every request; no weights were trained.")

    heading(doc, "6.5 Supervised ResNet-18 held-out results", 2)
    resnet_runs = [
        ("Grape (4 class)", "experiment_results_resnet/classification_report.csv", "experiment_results_resnet/test_manifest.csv", "4-class, 15 epochs; 224/384 input config not preserved in training_config"),
        ("Apple", "experiment_results_resnet_apple/classification_report.csv", "experiment_results_resnet_apple/test_manifest.csv", "3 classes; 5 epochs; 224×224"),
        ("Strawberry", "experiment_results_resnet_strawberry_fixed/classification_report.csv", "experiment_results_resnet_strawberry_fixed/test_manifest.csv", "2 classes; 10 epochs; 224×224"),
        ("Tomato", "experiment_results_resnet_tomato/classification_report.csv", "experiment_results_resnet_tomato/test_manifest.csv", "9 classes; 5 epochs; 224×224"),
    ]
    def manifest_n(path):
        try:
            return len(csv_rows(path))
        except Exception:
            return "—"
    def summary_from_report(path):
        rs = csv_rows(path)
        for row in rs:
            if row.get("") == "accuracy" or row.get("Unnamed: 0") == "accuracy":
                return float(row.get("f1-score", 0))
        return None
    resnet_summary = [
        ["Grape (4 class)", 610, "4", "100.0%", "100.0%", "15 epochs; 384×384", "train/val/test 70/15/15"],
        ["Apple", 90, "3", "98.9%", "98.9%", "5 epochs; 224×224", "30 test images/class"],
        ["Strawberry", 60, "2", "100.0%", "100.0%", "10 epochs; 224×224", "30 test images/class"],
        ["Tomato", 270, "9", "93.7%", "93.6%", "5 epochs; 224×224", "30 test images/class"],
    ]
    add_table(doc, ["Crop", "Test N", "Classes", "Accuracy", "Macro F1†", "Training", "Split"], resnet_summary, font_size=7.8)
    add_body(doc,
        "Macro F1 is taken from each saved classification report (rounded to one decimal percentage point). The supervised runs used class labels during fitting and therefore should not be directly ranked against prompt-only or zero-shot scores without aligned samples and protocols.")
    ovr_results = [
        ("Grape", "experiment_results_resnet/one_vs_rest_metrics.csv", "class"),
        ("Apple", "experiment_results_resnet_apple/one_vs_rest_confusion_metrics.csv", "class"),
        ("Strawberry", "experiment_results_resnet_strawberry_fixed/one_vs_rest_confusion_metrics.csv", "class"),
        ("Tomato", "experiment_results_resnet_tomato/one_vs_rest_confusion_metrics.csv", "class"),
    ]
    ovr_table = []
    for crop, path, label_col in ovr_results:
        for row in csv_rows(path):
            label = row.get(label_col, row.get("class", ""))
            label = label.split("___")[-1].replace("_", " ")
            ovr_table.append([crop, label, pct(row.get("precision")), pct(row.get("recall")),
                              pct(row.get("f1")), pct(row.get("specificity")),
                              f"{row.get('true_positive', row.get('TP', '—'))}/"
                              f"{row.get('true_negative', row.get('TN', '—'))}/"
                              f"{row.get('false_positive', row.get('FP', '—'))}/"
                              f"{row.get('false_negative', row.get('FN', '—'))}"])
    add_table(doc, ["Crop", "One-vs-rest target", "Precision", "Recall", "F1", "Specificity", "TP/TN/FP/FN"],
              ovr_table, font_size=7.0)
    add_body(doc,
        "For the grape rows, the counts and scores are computed by treating each class as positive versus the other three grape classes using the four-class model. "
        "Apple, Strawberry, and Tomato rows use the saved crop-specific held-out predictions. ResNet confusion counts and per-class scores are available in the run folders listed in Appendix A.")
    add_body(doc,
        "The initial full-grape ResNet run was a four-class model. The newer `--one-vs-rest Grape___Black_rot` experiment is an explicitly binary model with class-weighted training. "
        "On its 610-image held-out test set it achieved accuracy, precision, recall, F1, specificity, and balanced accuracy of 100%; TP/TN/FP/FN were 177/433/0/0. "
        "This perfect result is a result on this split, not proof of perfect field performance.")

    heading(doc, "6.6 Focused Black rot comparison", 2)
    add_figure(doc, chart, "Figure 1. Saved Black rot one-vs-rest metrics. Test samples and thresholds differ between model arms.", 6.1)
    add_table(doc, ["Model arm", "Test N", "Threshold", "Accuracy", "Precision", "Recall", "F1", "Specificity", "TP/TN/FP/FN"], [
        ["OpenAI vision", "100 (50/50)", "0.70", pct(grape_openai["accuracy"]), pct(grape_openai["precision"]), pct(grape_openai["recall"]), pct(grape_openai["f1"]), pct(grape_openai["specificity"]), "50/21/29/0"],
        ["ResNet-18 binary", "610 (177/433)", "0.50", pct(grape_resnet["accuracy"]), pct(grape_resnet["precision"]), pct(grape_resnet["recall"]), pct(grape_resnet["f1"]), pct(grape_resnet["specificity"]), "177/433/0/0"],
    ], font_size=7.3)
    add_figure(doc, matrices, "Figure 2. Confusion matrices at each arm’s saved threshold. Rows are actual classes; columns are predictions.", 5.9)
    add_body(doc,
        "This comparison is informative as an iterative project result but not a controlled benchmark. The ResNet test set came from a stratified random split of the grape folders, whereas the OpenAI evaluation used a separately assembled balanced 100-image set. "
        "The thresholds differ (0.50 versus 0.70), and the negative examples’ exact composition and image identities are not paired. A definitive comparison requires freezing one shared test manifest and choosing each operating threshold using independent validation data.")

    heading(doc, "6.7 Local SigLIP2 zero-shot reference", 2)
    add_table(doc, ["Crop", "Images", "Classes", "Accuracy", "Interpretation"], [
        ["Apple", "600", "3", "26.7%", "Weak multiclass recognition; Cedar apple rust recall was low"],
        ["Strawberry", "400", "2", "96.8%", "Leaf scorch versus healthy separated well in-domain"],
        ["Tomato", "1,800", "9", "22.1%", "Weak nine-class disease recognition"],
    ], font_size=8)
    add_body(doc,
        "SigLIP2 is included as a local zero-shot reference, not a learned supervised model. Its results underscore that zero-shot image-text similarity can perform very differently by crop and disease taxonomy, and that high accuracy on an easy two-class task does not imply specialist multiclass skill.")

    heading(doc, "6.8 OpenAI evaluation on real grape images", 2)
    add_body(doc,
        "The real-image evaluation used 20 of 21 COCO validation images and 20 API calls with no parse failures. COCO instance annotations were converted to image-level presence labels, allowing diseases and healthy leaves to co-occur. The selected set contained 9 Black rot, 3 Esca, 10 Powdery mildew, and 20 healthy-instance labels.")
    real_class_table = []
    for row in (real_blackrot, real_esca, real_powdery, real_healthy):
        specificity = "N/A" if not row.get("specificity") else pct(row["specificity"])
        real_class_table.append([
            row["display_name"], row["support_positive"], row["support_negative"],
            pct(row["accuracy"]), pct(row["precision"]), pct(row["recall"]), pct(row["f1"]), specificity,
            f"{row['TP']}/{row['TN']}/{row['FP']}/{row['FN']}",
        ])
    add_table(doc, ["Image-level label", "Pos N", "Neg N", "Accuracy", "Precision", "Recall", "F1", "Specificity", "TP/TN/FP/FN"], real_class_table, font_size=7.4)
    add_table(doc, ["Aggregate multi-label metric", "Result"], [
        ["Labelwise accuracy", pct(real_aggregate["labelwise_accuracy"])],
        ["Exact-match accuracy", pct(real_aggregate["exact_match_accuracy"])],
        ["Hamming loss", f"{real_aggregate['hamming_loss']:.3f}"],
        ["Micro precision / recall / F1", f"{pct(real_aggregate['micro_precision'])} / {pct(real_aggregate['micro_recall'])} / {pct(real_aggregate['micro_f1'])}"],
        ["Macro precision / recall / F1", f"{pct(real_aggregate['macro_precision'])} / {pct(real_aggregate['macro_recall'])} / {pct(real_aggregate['macro_f1'])}"],
    ], font_size=8)
    add_figure(doc, ROOT / "experiment_results_openai_grape_real_20" / "confusion_matrices.png",
               "Figure 3. Per-label confusion matrices for the 20 real-image COCO validation sample at confidence threshold 0.70.", 6.3)
    add_body(doc,
        "At the 0.70 threshold, OpenAI did not call any image positive for Black rot or Esca. Black rot therefore had 0% recall and F1 despite 100% specificity; Esca also had 0% recall and F1, based on only three positive images. Powdery mildew reached 50% recall and 55.6% F1. Healthy-instance recall was 60%, but the sample contained no negative healthy-instance labels, so specificity was undefined. Exact-match accuracy was 20%, meaning all four image labels matched on 4 of 20 images.")

    heading(doc, "6.9 Five-image few-shot evaluation on 500 planned real COCO images", 2)
    coco_fewshot = json_obj("experiment_results_openai_grape_coco_fewshot_500/aggregate_metrics.json")
    coco_fewshot_classes = csv_rows("experiment_results_openai_grape_coco_fewshot_500/per_class_metrics.csv")
    add_body(doc,
        f"The experiment planned 500 test images and scored {coco_fewshot.get('images_evaluated', 0)} valid API responses ({coco_fewshot.get('images_unscored', 0)} remain unscored). Metrics below are computed only on successfully scored images. The API returned a credit-balance exhaustion error after the 402nd valid response; this is an incomplete evaluation, not a 500-image result. At the 0.70 threshold, labelwise accuracy was {pct(coco_fewshot.get('labelwise_accuracy'))}, exact-match accuracy was {pct(coco_fewshot.get('exact_match_accuracy'))}, and macro F1 across the four labels was {pct(coco_fewshot.get('macro_f1'))}.")
    coco_rows=[]
    for row in coco_fewshot_classes:
        coco_rows.append([row["display_name"], row["support_positive"], row["support_negative"], pct(row["accuracy"]), pct(row["precision"]), pct(row["recall"]), pct(row["f1"]), pct(row["specificity"]), f"{row['TP']}/{row['TN']}/{row['FP']}/{row['FN']}"])
    add_table(doc, ["Image-level label", "Pos N", "Neg N", "Accuracy", "Precision", "Recall", "F1", "Specificity", "TP/TN/FP/FN"], coco_rows, font_size=7.2)
    add_table(doc, ["Aggregate multi-label metric", "On 402 scored images"], [
        ["Labelwise accuracy", pct(coco_fewshot.get("labelwise_accuracy"))],
        ["Exact-match accuracy", pct(coco_fewshot.get("exact_match_accuracy"))],
        ["Hamming loss", f"{coco_fewshot.get('hamming_loss', float('nan')):.3f}"],
        ["Micro precision / recall / F1", f"{pct(coco_fewshot.get('micro_precision'))} / {pct(coco_fewshot.get('micro_recall'))} / {pct(coco_fewshot.get('micro_f1'))}"],
        ["Macro precision / recall / F1", f"{pct(coco_fewshot.get('macro_precision'))} / {pct(coco_fewshot.get('macro_recall'))} / {pct(coco_fewshot.get('macro_f1'))}"],
    ], font_size=8)
    add_figure(doc, ROOT / "experiment_results_openai_grape_coco_fewshot_500" / "confusion_matrices.png",
               "Figure 5. Per-category confusion matrices for the 402 successfully scored real COCO images at confidence threshold 0.70.", 6.2)
    add_figure(doc, ROOT / "experiment_results_openai_grape_coco_fewshot_500" / "per_class_metrics.png",
               "Figure 6. Per-category accuracy, precision, recall, F1, and specificity for the partial real COCO few-shot run.", 6.0)
    add_figure(doc, ROOT / "experiment_results_openai_grape_coco_fewshot_500" / "threshold_graph.png",
               "Figure 7. Precision, recall, and F1 across confidence thresholds on the same 402 scored images; exploratory, not a held-out threshold selection.", 6.0)
    add_body(doc,
        "Disease detection was conservative at this threshold: Black rot recall was 1.9% and Esca recall was 3.2%, despite precision of 100.0% and 80.0%, respectively. Powdery mildew F1 was 36.6%; healthy-instance F1 was 90.3%, although only two scored images were negative for the healthy label, making its specificity estimate unstable. These results measure image-level category presence and provide no localization or COCO mAP. They cannot be directly ranked against the PlantVillage few-shot accuracy because the dataset, label structure, and metric differ, and 98 of the planned queries were not scored.")

    heading(doc, "6.10 Observed Black rot accuracy change: PlantVillage to real images", 2)
    add_figure(doc, real_comparison_chart,
               "Figure 4. OpenAI Black rot one-vs-rest metrics across PlantVillage and the real-image COCO sample. Same nominal threshold; evaluation sets and labels differ.", 6.1)
    pv_accuracy = float(grape_openai["accuracy"])
    real_accuracy = float(real_blackrot["accuracy"])
    accuracy_delta_pp = 100 * (real_accuracy - pv_accuracy)
    add_table(doc, ["OpenAI Black rot evaluation", "PlantVillage", "Real-image COCO", "Observed change"], [
        ["Test images", "100 (50 positive/50 negative)", "20 (9 positive/11 negative)", "Different samples"],
        ["Threshold", "0.70", "0.70", "Same nominal value"],
        ["Accuracy", pct(pv_accuracy), pct(real_accuracy), f"{accuracy_delta_pp:.0f} percentage points"],
        ["Precision", pct(grape_openai["precision"]), pct(real_blackrot["precision"]), "−63.3 percentage points"],
        ["Recall", pct(grape_openai["recall"]), pct(real_blackrot["recall"]), "−100 percentage points"],
        ["F1", pct(grape_openai["f1"]), pct(real_blackrot["f1"]), "−77.5 percentage points"],
        ["Specificity", pct(grape_openai["specificity"]), pct(real_blackrot["specificity"]), "+58 percentage points"],
    ], font_size=7.8)
    add_body(doc,
        "Observed Black rot accuracy fell from 71% on the PlantVillage OpenAI set to 55% on the real-image COCO sample: a 16-percentage-point drop (about a 22.5% relative decrease from the PlantVillage accuracy). More consequentially, recall fell from 100% to 0% at the 0.70 threshold, while specificity rose from 42% to 100%. The real-image model made no Black rot positive calls at this threshold.")
    add_body(doc,
        "This is a descriptive change, not an isolated estimate of domain shift. PlantVillage used a balanced, single-label 50-positive/50-negative cohort; the COCO set used 9 annotated Black rot-positive and 11 Black rot-negative images, image-level labels flattened from instance boxes, and a multi-label prompt in which categories could co-occur. The 20-image sample is small, and exact historical model-version metadata for the PlantVillage API run is incomplete. No paired images were used. Thus the 16-point difference should not be interpreted as a causal model degradation estimate. The separate 100% ResNet result on PlantVillage is not directly comparable to this OpenAI real-image run, and no ResNet evaluation on the COCO sample was performed.")

    heading(doc, "6.11 OpenAI one-vs-rest results on cropped COCO leaves", 2)
    add_body(doc,
        f"The crop-level run scored {coco_crop_aggregate.get('images_scored', 0)} of {coco_crop_aggregate.get('planned_test_crops', 0)} test crops with no API or parse errors. The 21 support crops were shown in every request. The 500 test crops were drawn from 500 distinct images in the partition named train and balanced to 125 crops per category; support crops came from the 21 distinct valid images. The fixed decision threshold was 0.70. Top-1 crop accuracy was {pct(coco_crop_aggregate.get('top1_accuracy'))}; labelwise accuracy was {pct(coco_crop_aggregate.get('labelwise_accuracy'))}; and exact-match accuracy was {pct(coco_crop_aggregate.get('exact_match_accuracy'))}.")
    crop_rows=[]
    for row in coco_crop_classes:
        crop_rows.append([
            row["display_name"], f"{row['positive_support']}/{row['negative_support']}",
            pct(row["accuracy"]), pct(row["precision"]), pct(row["recall"]), pct(row["f1"]),
            pct(row["specificity"]), pct(row["balanced_accuracy"]),
            f"{row['TP']}/{row['TN']}/{row['FP']}/{row['FN']}",
        ])
    add_table(doc, ["Category", "Pos/Neg", "Accuracy", "Precision", "Recall", "F1", "Specificity", "Balanced acc.", "TP/TN/FP/FN"], crop_rows, font_size=6.7)
    add_table(doc, ["Overall crop metric", "Result"], [
        ["Top-1 accuracy", pct(coco_crop_aggregate.get("top1_accuracy"))],
        ["Exact-match accuracy (all four thresholded decisions correct)", pct(coco_crop_aggregate.get("exact_match_accuracy"))],
        ["Labelwise accuracy (2,000 binary decisions)", pct(coco_crop_aggregate.get("labelwise_accuracy"))],
        ["Macro precision / recall / F1", f"{pct(coco_crop_aggregate.get('macro_precision'))} / {pct(coco_crop_aggregate.get('macro_recall'))} / {pct(coco_crop_aggregate.get('macro_f1'))}"],
    ], font_size=8)
    add_figure(doc, ROOT / "experiment_results_openai_grape_coco_crops_ovr_500" / "confusion_matrices.png",
               "Figure 8. Crop-level one-vs-rest confusion matrices for the 500-image test sample at threshold 0.70.", 6.2)
    add_figure(doc, ROOT / "experiment_results_openai_grape_coco_crops_ovr_500" / "per_class_metrics.png",
               "Figure 9. Per-category accuracy, precision, recall, F1, and specificity for cropped-leaf classification.", 6.0)
    add_figure(doc, ROOT / "experiment_results_openai_grape_coco_crops_ovr_500" / "threshold_graph.png",
               "Figure 10. Per-category precision, recall, and F1 over thresholds; shown as exploratory analysis, with 0.70 used for the reported test metrics.", 6.0)
    add_body(doc,
        "Black rot had 74.4% one-vs-rest accuracy but only 5.6% recall and 9.9% F1 (TP/TN/FP/FN=7/365/10/118), showing that accuracy alone overstates its detection performance. Esca recall was 21.6% (F1 32.0%); Powdery mildew recall was 51.2% (F1 44.4%); and healthy-crop recall was 40.0% (F1 37.5%). Exact-match accuracy is lower than labelwise accuracy because an image counts as exact only when all four thresholded category decisions match. The 21 references contained 6 Black rot, 3 Esca, 5 Powdery mildew, and 7 healthy examples.")
    add_body(doc,
        "These results evaluate classification of pre-cropped COCO bounding-box regions, not detection or localization of leaves in full images. The balanced test distribution is a designed evaluation sample and does not represent natural category prevalence. COCO box categories were treated as reference truth without independent expert review. Since the 500 crops came from the official train partition and support images came from valid, this is a custom split, and it is not directly comparable with the full-image COCO run or PlantVillage results.")

    heading(doc, "7. Discussion", 1)
    add_body(doc,
        "Three findings stand out. First, task formulation mattered: closed-world multiclass labels, a binary target question, and independent one-vs-rest detections produced different error profiles. "
        "The mixed-negative Esca results show why disease detection should be tested against other diseases, not only healthy leaves. Second, reference images in the OpenAI few-shot prompts coincided with high scores on the balanced crop test sets, but the test sets were small and the context examples are an additional source of information unavailable to zero-shot models. "
        "Third, supervised ResNet-18 performed strongly on the fixed PlantVillage splits; the focused grape binary model was perfect on its held-out sample. These outcomes support feasibility in-domain, not deployment readiness.")
    add_body(doc,
        "The expanded 500-image few-shot run retained high accuracy overall (95.8%) and shows crop-dependent performance: Peach was highest at 98.8%, Potato reached 96.4%, and Apple was 92.2%. "
        "The decrease from the first 50-image estimates is consistent with a less optimistic larger estimate, but because the original 50 query images and support examples overlap exactly, and the model was queried again, this does not constitute an independent replication or isolate sample-size effects.")
    add_body(doc,
        "The Black rot comparison also shows why a single accuracy number can hide practical behavior. OpenAI had perfect recall but lower specificity (42%), indicating many false alarms. ResNet had no errors in the larger held-out split. "
        "However, because the test sets, thresholds, and protocols differ, this observed gap cannot be causally attributed to architecture or model family. The next experiment should provide both arms the same image set, blind the prompts to labels, pre-register thresholds or tune them on validation data, and report paired confidence intervals.")
    add_body(doc,
        "The real-image extension provides an important stress signal: at the nominal threshold, OpenAI did not detect any Black rot or Esca cases, even though both were annotated in the validation data. Its 55% Black rot accuracy is 16 points below its PlantVillage result, but the recall collapse (100% to 0%) is more diagnostic than accuracy because the model defaulted to negative predictions. A threshold sweep on these same 20 examples gives a best observed Black rot F1 of 0.625 at 0.02; this is exploratory only and would require a separate validation set before selection. The dataset-specific annotation and sampling differences preclude a direct benchmark claim.")
    add_body(doc,
        "The larger few-shot COCO follow-up reinforces the difference between high precision and useful disease screening. On the 402 scored images, Black rot and Esca had very low recall at the fixed 0.70 threshold, while the strong healthy-label F1 partly reflects the fact that nearly every image has a healthy leaf instance annotation. This is a preliminary, partial analysis because the test images were sampled from the dataset's training partition and 98 API predictions are missing after credit exhaustion. It should motivate a complete evaluation on the held-out validation partition or a newly collected test set, not a direct PlantVillage-to-field accuracy claim.")
    add_body(doc,
        "The completed crop-level one-vs-rest evaluation scored all 500 planned crops, but Black rot recall remained 5.6% at the 0.70 threshold despite 97.3% specificity. Its 74.4% class accuracy is therefore not evidence of useful Black rot screening; the F1 score was 9.9%. Across four thresholded labels, 71.5% of individual decisions were correct but only 29.6% of crops had all four decisions correct. This gap illustrates why labelwise accuracy should be accompanied by exact-match and per-disease precision/recall/F1. The result is still exploratory because the support set was small and imbalanced, and the test sample was balanced by design.")

    heading(doc, "8. Limitations and validity threats", 1)
    add_bullets(doc, [
        "Real-image extension is preliminary: only 20 of 21 COCO validation images were evaluated, with three Esca-positive cases and nine Black rot-positive cases; the source data’s collection conditions and label review process are not independently verified.",
        "The 500-image real COCO few-shot run is incomplete: 402 of 500 prompts returned valid outputs before the API account exhausted its credits. Reported metrics apply to these 402 responses only; the other 98 planned images are not scored.",
        "For the real COCO few-shot run, the 500-image test sample was drawn from the dataset partition named train because valid contains only 21 images. The test images were disjoint from the support examples but were not from the dataset's official validation partition.",
        "All five few-shot support images in the real COCO run were annotated with all four target labels. They provide five positive examples per label but do not give contrasting single-category support cases; label co-occurrence and annotation policy may influence the task.",
        "The crop-level one-vs-rest test is a custom 500-crop sample drawn from the dataset partition named train; the 21 crops in valid were used for references. It is not an official held-out validation test, and the balanced test category proportions do not estimate natural prevalence.",
        "Crop-level reference labels are taken from COCO bounding-box categories. The evaluator classifies crops after ground-truth boxes have already been applied, so it does not test leaf detection, box quality, or COCO mAP. The annotations were not independently expert-verified.",
        "The 21 crop references are imbalanced (6 Black rot, 3 Esca, 5 Powdery mildew, 7 healthy); only three Esca-positive source images are available in the small valid partition. The OpenAI model receives these as in-context examples; its weights are not fine-tuned.",
        "Annotation mismatch: real COCO object/instance labels were flattened into image-level presence labels. OpenAI produced no boxes, so this is not object-detection evaluation and does not measure localization or COCO mAP.",
        "Healthy-instance labels occur in all 20 selected images and may co-occur with disease labels; healthy specificity is undefined and the label is not equivalent to a mutually exclusive healthy-versus-diseased diagnosis.",
        "Controlled-domain limitation: PlantVillage photos have relatively uniform framing and backgrounds. The new user-supplied real-image sample is still small and is not an independently verified field trial.",
        "Non-comparable runs: samples, class balance, prompts, thresholds, and answer parsing vary by run; many historical experiments are pilots rather than benchmarks.",
        "Historical accounting/provenance: early metrics do not always reconcile with manifest sizes; the Gemini-labeled CSVs cannot be matched confidently to the current evaluator’s OpenAI model ID.",
        "Split integrity: the random image-level split was not audited for near-duplicate images or source-level grouping. No claim is made that train/test image families are independent.",
        "Sample-size and repeatability: the expanded few-shot test contains 41–84 examples per class, but the first 50-image results overlap the expanded cohort and query outputs can vary. The experiment uses one support set and one run per crop; no independent support-set replication or confidence intervals were produced.",
        "No repeated seeds or confidence intervals: training outcomes may vary with split, initialization, and optimization. The current tables report single saved runs.",
        "Threshold selection: exploratory threshold sweeps may use the same images to inspect trade-offs; a final threshold must be fixed on validation data before test evaluation.",
        "Class taxonomy and label noise: folder labels are treated as truth, but image labels may not capture symptom stage, mixed infection, or visual ambiguity.",
        "Version metadata: exact provider model revisions, prompt versions, API parameters, and preprocessing are missing for some historical runs.",
    ])

    heading(doc, "9. Conclusions and next steps", 1)
    add_body(doc,
        "This project evolved from small multimodal prompt trials into structured one-vs-rest evaluation, few-shot reference prompting, local zero-shot comparison, and supervised ResNet-18 training. "
        "The expanded OpenAI five-shot run scored 479 of 500 PlantVillage query images correctly (95.8%); crop-level accuracy ranged from 92.2% on Apple to 98.8% on Peach. "
        "The saved outputs show useful disease-specific behavior and exceptionally high in-domain ResNet scores, while also exposing false-positive, abstention, and real-image recall problems in prompt-based runs. "
        "In the latest real-image sample, OpenAI Black rot accuracy was 55% and recall was 0% at 0.70, compared with 71% accuracy and 100% recall on the PlantVillage sample; this 16-point observed accuracy decrease is not a controlled estimate because of sample and annotation differences. "
        "The partial real COCO few-shot run scored 402 of 500 planned images and achieved 34.2% macro F1 at the fixed threshold; low Black rot and Esca recall cautions against treating the in-domain PlantVillage scores as evidence of field readiness. "
        "The subsequent cropped-leaf one-vs-rest run scored 500 crops: top-1 accuracy was 38.8%, exact-match accuracy 29.6%, labelwise accuracy 71.5%, and macro F1 30.9%. Black rot recall was 5.6% at the fixed threshold, so the results do not support good Black rot detection yet. "
        "The evidence supports a careful conclusion: the models recognize selected PlantVillage categories in-domain, but the current artifacts do not establish real-world reliability or a fair model ranking.")
    add_bullets(doc, [
        "Run a paired OpenAI-versus-ResNet Black rot evaluation over one frozen, stratified test manifest; keep training/support/validation/test images disjoint.",
        "Deduplicate or group images by source/near-duplicate family before splitting; repeat training with multiple seeds and report bootstrap confidence intervals.",
        "Select thresholds on a validation set; report sensitivity, specificity, precision, recall, F1, calibration, abstention, and per-negative-class false-positive rates.",
        "Archive exact API model identifiers, timestamps, prompts, request/response JSON, image hashes, and parsing status; reconcile the historical Gemini labels before attributing those runs.",
        "Test on independently collected field photographs with expert-verified labels and plant-level grouping before making deployment claims.",
    ])

    heading(doc, "Data and code availability", 1)
    add_body(doc,
        "The analyzed manifests, metrics, prediction CSVs, training scripts, and presentation are stored in the companion project workspace. "
        "The main training entry point is train_resnet_plantvillage.py; OpenAI prompt evaluations are implemented in evaluate_plantvillage_openai.py, evaluate_openai_potato_fewshot.py, evaluate_openai_grape_coco_real.py, evaluate_openai_grape_coco_fewshot_500.py, and evaluate_openai_grape_coco_crops_ovr.py. The expanded PlantVillage few-shot results are summarized by summarize_openai_fewshot_500total.py. "
        "The legacy Gemini-labeled result files and their current script naming require provenance reconciliation before the repository is archived for public release. "
        "The PlantVillage dataset is public. The additional real-image COCO dataset was user-provided and is not redistributed in this manuscript.")

    heading(doc, "References", 1)
    refs = [
        "[1] Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. Frontiers in Plant Science, 7, 1419. https://doi.org/10.3389/fpls.2016.01419",
        "[2] He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 770–778. https://doi.org/10.1109/CVPR.2016.90",
        "[3] Google AI for Developers. Gemini API: Image understanding. https://ai.google.dev/gemini-api/docs/image-understanding (accessed 18 November 2026).",
        "[4] OpenAI. Images and vision | API documentation. https://developers.openai.com/api/docs/guides/images-vision (accessed 18 November 2026).",
        "[5] Sarah's Workspace (Roboflow Universe). grape-disease-sam3-Nov 2026 Vz 2, version 1, COCO export (700 images; exported 6 November 2026). https://universe.roboflow.com/sarahs-workspace-spmf3/grape-disease-sam3-nov-2026-vz-2",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Inches(.22)
        p.paragraph_format.first_line_indent = Inches(-.22)
        p.paragraph_format.space_after = Pt(5)
        for run in p.runs:
            run.font.size = Pt(9)

    heading(doc, "Appendix A. Principal saved artifacts", 1)
    add_table(doc, ["Experiment", "Primary outputs"], [
        ["Gemini-labeled grape prototypes", "experiment_results_5test, experiment_results_20test, experiment_results_100test, experiment_results_multiclass"],
        ["OpenAI grape and target checks", "experiment_results_openai_test, experiment_results_binary_esca, experiment_results_large_one_vs_rest, experiment_results_openai_grape_black_rot_fresh"],
        ["OpenAI crop pilots", "experiment_results_openai_apple_pilot, experiment_results_openai_strawberry_pilot, experiment_results_openai_tomato_pilot"],
        ["OpenAI few-shot", "experiment_results_openai_potato_fewshot, experiment_results_openai_peach_fewshot, experiment_results_openai_apple_fewshot"],
        ["OpenAI expanded few-shot (500 test images)", "experiment_results_openai_fewshot_500total plus crop-specific folders experiment_results_openai_{potato,peach,apple}_fewshot_500total"],
        ["ResNet-18", "experiment_results_resnet, experiment_results_resnet_grape_black_rot_ovr, experiment_results_resnet_apple, experiment_results_resnet_strawberry_fixed, experiment_results_resnet_tomato"],
        ["Local zero-shot reference", "experiment_results_huggingface_apple, experiment_results_huggingface_strawberry, experiment_results_huggingface_tomato"],
        ["OpenAI real-image COCO evaluation", "experiment_results_openai_grape_real_20 (20-image manifest, predictions, metrics, threshold sweep, graphs, confusion matrices)"],
        ["OpenAI real COCO five-shot partial run", "experiment_results_openai_grape_coco_fewshot_500 (402 scored of 500 planned; prediction and split manifests, metrics, confusion matrices, graphs)"],
        ["OpenAI cropped COCO one-vs-rest", "experiment_results_openai_grape_coco_crops_ovr_500 (500 predictions, support/test manifests, per-class metrics, confusion matrices and threshold graphs)"],
    ], font_size=7.5)

    doc.core_properties.title = "From Prompted Vision Models to Supervised CNNs: PlantVillage Experiment Manuscript"
    doc.core_properties.subject = "Research paper draft based on saved PlantVillage experiment artifacts"
    doc.core_properties.author = "Author(s) to be added"
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
