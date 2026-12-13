"""Few-shot OpenAI evaluation on 500 labeled images from the real COCO grape dataset.

Five labeled support examples per category are included in every query prompt.
This is in-context few-shot evaluation; model weights are not fine-tuned.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from evaluate_openai_grape_coco_real import (
    DEFAULT_DATASET, LABELS, DISPLAY, DESCRIPTIONS, ROOT, load_coco,
    parse_response, response_text,
)

DEFAULT_OUTPUT = Path("experiment_results_openai_grape_coco_fewshot_500")
DEFAULT_MODEL = "gpt-5.6-terra"


def choose_support_and_test(records: list[dict], test_n: int, per_class: int, seed: int):
    eligible = [r for r in records if r["image_path"].is_file() and r["actual_labels"]]
    rng = random.Random(seed)
    order = eligible[:]
    rng.shuffle(order)
    counts = {label: 0 for label in LABELS}
    supports = []
    # Greedily select examples that cover the most still-underrepresented labels.
    while any(counts[label] < per_class for label in LABELS):
        candidates = [r for r in order if r not in supports and any(
            label in r["actual_labels"] and counts[label] < per_class for label in LABELS
        )]
        if not candidates:
            missing = {k: per_class-v for k, v in counts.items() if v < per_class}
            raise ValueError(f"Cannot select requested support examples; missing category capacity: {missing}")
        best = max(candidates, key=lambda r: sum(
            label in r["actual_labels"] and counts[label] < per_class for label in LABELS
        ))
        supports.append(best)
        for label in LABELS:
            if label in best["actual_labels"] and counts[label] < per_class:
                counts[label] += 1
    remaining = [r for r in eligible if r not in supports]
    if len(remaining) < test_n:
        raise ValueError(f"Need {test_n} test images after support selection; only {len(remaining)} remain.")
    test = rng.sample(remaining, test_n)
    return sorted(supports, key=lambda r: r["file_name"]), sorted(test, key=lambda r: r["file_name"]), counts


def image_data_url(path: Path, max_side: int, quality: int = 82) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buff = io.BytesIO()
        im.save(buff, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buff.getvalue()).decode("ascii")


def make_prompt(supports: list[dict]) -> str:
    examples = []
    for index, record in enumerate(supports, start=1):
        labels = record["actual_labels"]
        examples.append(f"Support image {index}: the COCO ground-truth image-level categories are {json.dumps(labels)}.")
    descriptions = "\n".join(f"- {label}: {DESCRIPTIONS[label]}" for label in LABELS)
    return f"""You classify real-world photographs of grape foliage. Use the labeled support images below as examples of how these COCO categories appear. They are multi-label examples: categories can co-occur in the same image.

LABELED SUPPORT EXAMPLES
{chr(10).join(examples)}

Now evaluate the final image. The support examples are separate images; return labels for the final image only. Judge visible evidence conservatively. For each category provide a confidence from 0.0 to 1.0 that at least one annotated category instance is visibly present.

Categories and visual descriptions:
{descriptions}

Return only valid JSON with this exact structure:
{{"detections": {{"black_rot": {{"confidence": 0.0, "evidence": "short visible evidence"}}, "esca": {{"confidence": 0.0, "evidence": "short visible evidence"}}, "powdery_mildew": {{"confidence": 0.0, "evidence": "short visible evidence"}}, "healthy": {{"confidence": 0.0, "evidence": "short visible evidence"}}}}}}
Confidence is a model-reported score, not a calibrated probability."""


def compute_metrics(predictions: list[dict], threshold: float, output: Path):
    yt = np.array([[int(label in row["actual_labels"]) for label in LABELS] for row in predictions], dtype=int)
    yp = np.array([[int(row["scores"][label] >= threshold) for label in LABELS] for row in predictions], dtype=int)
    rows, conf_rows, threshold_rows = [], [], []
    for j, label in enumerate(LABELS):
        tn, fp, fn, tp = confusion_matrix(yt[:, j], yp[:, j], labels=[0, 1]).ravel()
        p, r, f, _ = precision_recall_fscore_support(yt[:, j], yp[:, j], average="binary", zero_division=0)
        spec = tn/(tn+fp) if tn+fp else float("nan")
        rows.append({"class": label, "display_name": DISPLAY[label], "support_positive": int(yt[:, j].sum()),
                     "support_negative": int(len(yt)-yt[:, j].sum()), "threshold": threshold,
                     "accuracy": float((tn+tp)/len(yt)), "precision": float(p), "recall": float(r), "f1": float(f),
                     "specificity": float(spec), "balanced_accuracy": float((r+spec)/2) if np.isfinite(spec) else float("nan"),
                     "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)})
        conf_rows.extend([{"class":label,"actual":"Absent","predicted_absent":int(tn),"predicted_present":int(fp)},
                          {"class":label,"actual":"Present","predicted_absent":int(fn),"predicted_present":int(tp)}])
        for t in np.linspace(0, 1, 101):
            at = (np.array([row["scores"][label] for row in predictions]) >= t).astype(int)
            pp, rr, ff, _ = precision_recall_fscore_support(yt[:, j], at, average="binary", zero_division=0)
            threshold_rows.append({"class":label,"display_name":DISPLAY[label],"threshold":float(t),
                                   "precision":float(pp),"recall":float(rr),"f1":float(ff),"predicted_positive":int(at.sum())})
    pd.DataFrame(rows).to_csv(output/"per_class_metrics.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(output/"confusion_matrix.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(output/"threshold_metrics.csv", index=False)
    mi = precision_recall_fscore_support(yt, yp, average="micro", zero_division=0)
    ma = precision_recall_fscore_support(yt, yp, average="macro", zero_division=0)
    aggregate = {"model":"OpenAI vision few-shot (in-context)","images_evaluated":len(yt),"threshold":threshold,
                 "label_count":len(LABELS),"labelwise_accuracy":float((yt==yp).mean()),
                 "exact_match_accuracy":float(np.all(yt==yp,axis=1).mean()),"hamming_loss":float((yt!=yp).mean()),
                 "micro_precision":float(mi[0]),"micro_recall":float(mi[1]),"micro_f1":float(mi[2]),
                 "macro_precision":float(ma[0]),"macro_recall":float(ma[1]),"macro_f1":float(ma[2]),
                 "note":"Multi-label image-level metrics from COCO annotations; not object-detection mAP. Healthy leaf instances can co-occur with disease labels."}
    (output/"aggregate_metrics.json").write_text(json.dumps(aggregate,indent=2),encoding="utf-8")

    fig, axes = plt.subplots(1, len(LABELS), figsize=(13.6, 3.5), dpi=180)
    for j,(ax,label) in enumerate(zip(axes,LABELS)):
        row=rows[j]; cm=np.array([[row["TN"],row["FP"]],[row["FN"],row["TP"]]])
        ax.imshow(cm,cmap="Blues",vmin=0)
        for a in range(2):
            for b in range(2): ax.text(b,a,str(cm[a,b]),ha="center",va="center",color="#17231c")
        ax.set_xticks([0,1],["Absent","Present"],rotation=25,ha="right"); ax.set_yticks([0,1],["Absent","Present"])
        ax.set_title(DISPLAY[label]); ax.set_xlabel("Predicted")
        if j==0: ax.set_ylabel("Actual")
    fig.suptitle(f"Few-shot OpenAI real grape COCO (n={len(yt)}, threshold={threshold:.2f})"); fig.tight_layout()
    fig.savefig(output/"confusion_matrices.png",bbox_inches="tight"); plt.close(fig)
    plot=pd.DataFrame(rows).set_index("display_name")[["accuracy","precision","recall","f1","specificity"]]
    ax=plot.plot(kind="bar",figsize=(9,4.8),ylim=(0,1.08),width=.78,color=["#6A9F7D","#4B83C0","#D88C3A","#8A6FBC","#CA6C67"])
    ax.set_ylabel("Score"); ax.set_xlabel(""); ax.set_title("Few-shot per-category metrics"); ax.grid(axis="y",alpha=.25); ax.legend(ncol=3,fontsize=8)
    plt.tight_layout(); plt.savefig(output/"per_class_metrics.png",dpi=180,bbox_inches="tight"); plt.close()
    frame=pd.DataFrame(threshold_rows); fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True,dpi=180)
    for ax,label in zip(axes.flat,LABELS):
        f=frame[frame["class"]==label]
        for metric in ["precision","recall","f1"]: ax.plot(f["threshold"],f[metric],label=metric.capitalize())
        ax.axvline(threshold,color="#333",linestyle="--",linewidth=.8); ax.set_title(DISPLAY[label]); ax.set_ylim(0,1.05); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7); fig.suptitle("Precision, recall, and F1 by confidence threshold"); fig.tight_layout()
    fig.savefig(output/"threshold_graph.png",bbox_inches="tight"); plt.close(fig)
    return aggregate, rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=DEFAULT_DATASET)
    parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument("--split",choices=["train","valid"],default="train",help="train is required for 500 images; valid contains only 21.")
    parser.add_argument("--images",type=int,default=500)
    parser.add_argument("--support-per-class",type=int,default=5)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--model",default=DEFAULT_MODEL)
    parser.add_argument("--threshold",type=float,default=.70)
    parser.add_argument("--request-delay",type=float,default=.25)
    parser.add_argument("--dry-run",action="store_true")
    args=parser.parse_args()
    dataset=args.dataset.resolve(); output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    records,metadata=load_coco(dataset,args.split)
    supports,test,support_counts=choose_support_and_test(records,args.images,args.support_per_class,args.seed)
    def manifest_row(r): return {"image_id":r["image_id"],"file_name":r["file_name"],"image_path":str(r["image_path"]),"actual_labels":r["actual_labels_json"]}
    pd.DataFrame([manifest_row(r) for r in supports]).to_csv(output/"support_manifest.csv",index=False)
    pd.DataFrame([manifest_row(r) for r in test]).to_csv(output/"test_manifest.csv",index=False)
    metadata.update({"dataset_root":str(dataset),"source_split":args.split,"selected_test_images":len(test),
                    "seed":args.seed,"test_sampling":"Seeded random sample from source split, excluding all support images.",
                    "support_images_unique":len(supports),"support_examples_per_category":args.support_per_class,
                    "support_positive_example_counts":support_counts,"test_label_prevalence":{l:sum(l in r["actual_labels"] for r in test) for l in LABELS},
                    "categories_used":LABELS,"model":args.model,"threshold":args.threshold,
                    "method":"Each API query includes the selected labeled support images and one held-out test image; no model weight fine-tuning."})
    (output/"dataset_summary.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(f"Support examples: {len(supports)} unique images; positive examples per category: {support_counts}")
    print(f"Test images: {len(test)}; seeded, disjoint from support; test prevalence: {metadata['test_label_prevalence']}")
    if args.dry_run: print("Dry run complete; no API calls made."); return

    prediction_path=output/"openai_fewshot_grape_coco_predictions.csv"
    fieldnames=["image_id","file_name","image_path","actual_labels","predicted_labels","per_label_confidence_json","per_label_evidence_json","parse_error","raw_response"]
    existing={}
    if prediction_path.exists():
        with prediction_path.open(encoding="utf-8-sig",newline="") as f:
            existing={r["file_name"]:r for r in csv.DictReader(f)}
    load_dotenv(ROOT/".env"); api_key=os.getenv("OPENAI_API_KEY")
    if not api_key: raise RuntimeError("OPENAI_API_KEY is missing from environment or project .env file.")
    from openai import OpenAI
    client=OpenAI(api_key=api_key)
    prompt=make_prompt(supports)
    support_urls=[image_data_url(r["image_path"],512,75) for r in supports]
    done=set()
    for filename, saved in existing.items():
        try:
            if set(json.loads(saved["per_label_confidence_json"])) == set(LABELS):
                done.add(filename)
        except Exception:
            pass
    for index,record in enumerate(test,1):
        if record["file_name"] in done:
            print(f"[{index}/{len(test)}] already saved: {record['file_name']}"); continue
        raw=""
        try:
            content=[{"type":"input_text","text":prompt}]
            for u in support_urls: content.append({"type":"input_image","image_url":u,"detail":"low"})
            content.append({"type":"input_text","text":"The final image to classify follows."})
            content.append({"type":"input_image","image_url":image_data_url(record["image_path"],1536,88),"detail":"high"})
            response=client.responses.create(model=args.model,input=[{"role":"user","content":content}])
            raw=response_text(response); parsed=parse_response(raw)
            scores={label:parsed[label]["confidence"] for label in LABELS}; evidence={label:parsed[label]["evidence"] for label in LABELS}
            row={"image_id":record["image_id"],"file_name":record["file_name"],"image_path":str(record["image_path"]),
                 "actual_labels":record["actual_labels_json"],"predicted_labels":json.dumps([l for l in LABELS if scores[l]>=args.threshold]),
                 "per_label_confidence_json":json.dumps(scores),"per_label_evidence_json":json.dumps(evidence),"parse_error":"","raw_response":raw}
        except Exception as exc:
            row={"image_id":record["image_id"],"file_name":record["file_name"],"image_path":str(record["image_path"]),
                 "actual_labels":record["actual_labels_json"],"predicted_labels":"[]","per_label_confidence_json":"{}",
                 "per_label_evidence_json":"{}","parse_error":str(exc),"raw_response":raw}
        write_header=not prediction_path.exists()
        with prediction_path.open("a",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fieldnames)
            if write_header: writer.writeheader()
            writer.writerow(row)
        print(f"[{index}/{len(test)}] {record['file_name']} | error={bool(row['parse_error'])}")
        if args.request_delay: time.sleep(args.request_delay)

    # Keep the latest attempt if a prior API error was retried after credits were added.
    latest_rows={}
    with prediction_path.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            if row["file_name"] not in {r["file_name"] for r in test}: continue
            latest_rows[row["file_name"]]=row
    predictions=[]
    for row in latest_rows.values():
            try:
                scores=json.loads(row["per_label_confidence_json"])
                if set(scores)==set(LABELS): predictions.append({"actual_labels":json.loads(row["actual_labels"]),"scores":scores})
            except Exception: continue
    if len(predictions)!=len(test): print(f"WARNING: metrics use {len(predictions)}/{len(test)} parseable responses.")
    aggregate,per_class=compute_metrics(predictions,args.threshold,output)
    aggregate["api_calls_requested"]=len(test); aggregate["parse_or_api_errors"]=len(test)-len(predictions)
    (output/"aggregate_metrics.json").write_text(json.dumps(aggregate,indent=2),encoding="utf-8")
    md=["# OpenAI few-shot real grape COCO experiment — 500-image results","",
        f"- **Model:** `{args.model}`",f"- **Source:** `{dataset}` ({args.split} partition; validation has only 21 images)",
        f"- **Method:** {len(supports)} unique labeled support images ({args.support_per_class} positive examples per category) included in every request. In-context prompting; no weight fine-tuning.",
        "- **Test:** seeded, disjoint sample; image-level multi-label presence from COCO annotations.",
        f"- **Images evaluated:** {len(predictions)}/{len(test)}; API/parse errors: {len(test)-len(predictions)}",f"- **Threshold:** {args.threshold:.2f} (model-reported confidence is not calibrated)",
        f"- **Labelwise accuracy:** {aggregate['labelwise_accuracy']:.4f}",f"- **Exact-match accuracy:** {aggregate['exact_match_accuracy']:.4f}",
        f"- **Micro P/R/F1:** {aggregate['micro_precision']:.4f} / {aggregate['micro_recall']:.4f} / {aggregate['micro_f1']:.4f}",
        f"- **Macro P/R/F1:** {aggregate['macro_precision']:.4f} / {aggregate['macro_recall']:.4f} / {aggregate['macro_f1']:.4f}","",
        "COCO labels indicate instance presence in an image. Healthy leaves can coexist with diseased leaves. The model returns image-level labels, not boxes; these are not object-detection mAP results.","",
        "## Per-category metrics","","| Category | Positive | Negative | Accuracy | Precision | Recall | F1 | Specificity | TP/TN/FP/FN |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in per_class:
        spec="N/A" if not np.isfinite(x["specificity"]) else f"{x['specificity']:.4f}"
        md.append(f"| {x['display_name']} | {x['support_positive']} | {x['support_negative']} | {x['accuracy']:.4f} | {x['precision']:.4f} | {x['recall']:.4f} | {x['f1']:.4f} | {spec} | {x['TP']}/{x['TN']}/{x['FP']}/{x['FN']} |")
    md += ["","See the CSV manifests and predictions, class-wise confusion matrices, per-class metric graph, and confidence-threshold graph in this folder."]
    (output/"experiment_summary.md").write_text("\n".join(md)+"\n",encoding="utf-8")
    print(json.dumps(aggregate,indent=2)); print(f"Saved results to {output}")


if __name__=="__main__": main()
