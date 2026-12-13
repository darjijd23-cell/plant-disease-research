"""Few-shot one-vs-rest evaluation on COCO box crops (one crop per source image).

The 21 support crops come from COCO valid; 500 balanced test crops come from
500 distinct COCO train images. OpenAI sees support crops in-context; no weights
are fine-tuned. The cropper must have been run first.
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
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from evaluate_openai_grape_coco_real import ROOT, DEFAULT_DATASET, LABELS, DISPLAY, DESCRIPTIONS, parse_response, response_text

CROP_ROOT = Path(os.getenv("GRAPE_COCO_CROPS", "data/grape_coco_leaf_crops_ovr_500"))
DEFAULT_OUTPUT = Path("experiment_results_openai_grape_coco_crops_ovr_500")
DEFAULT_MODEL = "gpt-5.6-terra"


def get_split_records(dataset: Path, crop_root: Path, split: str) -> list[dict]:
    ann_path = dataset / split / "_annotations.coco.json"
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    category_names = {int(c["id"]): c["name"] for c in data["categories"]}
    image_info = {int(im["id"]): im for im in data["images"]}
    records_by_image = {}
    for ann in data["annotations"]:
        category = category_names.get(int(ann["category_id"]))
        if category not in LABELS:
            continue
        image = image_info[int(ann["image_id"])]
        original_name = image.get("extra", {}).get("name", image["file_name"])
        stem = Path(original_name).stem
        crop_path = crop_root / category / f"{split}_{stem}_{ann['id']}.jpg"
        if not crop_path.is_file():
            continue
        records_by_image.setdefault(int(ann["image_id"]), []).append({
            "split": split,
            "image_id": int(ann["image_id"]),
            "source_file": image["file_name"],
            "annotation_id": int(ann["id"]),
            "category": category,
            "crop_path": crop_path.resolve(),
        })
    return list(records_by_image.values())


def choose_unique_source_examples(groups: list[list[dict]], counts: dict[str, int], seed: int) -> list[dict]:
    """Allocate one category crop per source image, satisfying class quotas."""
    rng = random.Random(seed)
    shuffled = []
    source_groups = groups[:]
    rng.shuffle(source_groups)
    for group in source_groups:
        items = group[:]
        rng.shuffle(items)
        shuffled.append(items)
    category_slots = [category for category, count in counts.items() for _ in range(count)]
    costs = np.full((len(shuffled), len(category_slots)), 1_000_000, dtype=np.int32)
    for i, group in enumerate(shuffled):
        available = {r["category"] for r in group}
        for j, category in enumerate(category_slots):
            if category in available:
                costs[i, j] = 0
    row_indexes, col_indexes = linear_sum_assignment(costs)
    if len(row_indexes) != len(category_slots) or any(costs[i, j] != 0 for i, j in zip(row_indexes, col_indexes)):
        raise ValueError(f"Could not assign distinct source images to requested category counts: {counts}")
    selected = []
    for i, j in zip(row_indexes, col_indexes):
        category = category_slots[j]
        selected.append(next(r for r in shuffled[i] if r["category"] == category))
    return selected


def make_splits(dataset: Path, crop_root: Path, test_n: int, seed: int):
    test_groups = get_split_records(dataset, crop_root, "train")
    support_groups = get_split_records(dataset, crop_root, "valid")
    if len(support_groups) < 21:
        raise ValueError(f"Expected 21 annotated validation source images, found {len(support_groups)}")
    per_category = test_n // len(LABELS)
    if test_n % len(LABELS):
        raise ValueError("For this balanced crop test, --images must be divisible by four.")
    test_counts = {label: per_category for label in LABELS}
    # Esca appears in only 3 of the 21 valid images; use every such source image.
    support_counts = {"esca": 3, "black_rot": 6, "powdery_mildew": 5, "healthy": 7}
    supports = choose_unique_source_examples(support_groups, support_counts, seed + 1)
    tests = choose_unique_source_examples(test_groups, test_counts, seed)
    return supports, tests, support_counts, test_counts


def image_data_url(path: Path, max_side: int, quality: int = 85) -> str:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buff = io.BytesIO()
        im.save(buff, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buff.getvalue()).decode("ascii")


def prompt_text(supports: list[dict]) -> str:
    examples = "\n".join(
        f"Reference crop {i}: its COCO annotated category is {item['category']}."
        for i, item in enumerate(supports, 1)
    )
    categories = "\n".join(f"- {label}: {DESCRIPTIONS[label]}" for label in LABELS)
    return f"""Classify the final cropped grape-leaf instance. It is a crop around one COCO annotation box, with a small margin. Use the labeled reference crops below to understand the visual categories. Choose the single best category for the final crop; return an independent confidence from 0 to 1 for each category so one-vs-rest metrics can be calculated.

Labeled reference crops (these are separate images, not parts of the final crop):
{examples}

Categories:
{categories}

Return only JSON in this exact structure:
{{"detections": {{"black_rot": {{"confidence": 0.0, "evidence": "brief visible cues"}}, "esca": {{"confidence": 0.0, "evidence": "brief visible cues"}}, "powdery_mildew": {{"confidence": 0.0, "evidence": "brief visible cues"}}, "healthy": {{"confidence": 0.0, "evidence": "brief visible cues"}}}}}}
The confidence is model-reported, not calibrated. The final crop is the only image to classify."""


def write_manifest(path: Path, items: list[dict]):
    rows = [{"split": r["split"], "source_image_id": r["image_id"], "source_file": r["source_file"],
             "annotation_id": r["annotation_id"], "true_category": r["category"], "crop_path": str(r["crop_path"])} for r in items]
    pd.DataFrame(rows).to_csv(path, index=False)


def compute_metrics(rows: list[dict], threshold: float, output: Path):
    truth = np.array([[int(r["true_category"] == label) for label in LABELS] for r in rows], dtype=int)
    pred = np.array([[int(r["scores"][label] >= threshold) for label in LABELS] for r in rows], dtype=int)
    score_matrix = np.array([[r["scores"][label] for label in LABELS] for r in rows], dtype=float)
    classes, confusion_rows, thresholds = [], [], []
    for j, label in enumerate(LABELS):
        tn, fp, fn, tp = confusion_matrix(truth[:, j], pred[:, j], labels=[0, 1]).ravel()
        precision, recall, f1, _ = precision_recall_fscore_support(truth[:, j], pred[:, j], average="binary", zero_division=0)
        specificity = tn/(tn+fp) if tn+fp else float("nan")
        classes.append({"class":label,"display_name":DISPLAY[label],"positive_support":int(truth[:,j].sum()),
                        "negative_support":int(len(rows)-truth[:,j].sum()),"threshold":threshold,
                        "accuracy":float((tn+tp)/len(rows)),"precision":float(precision),"recall":float(recall),
                        "f1":float(f1),"specificity":float(specificity),"balanced_accuracy":float((recall+specificity)/2),
                        "TP":int(tp),"TN":int(tn),"FP":int(fp),"FN":int(fn)})
        confusion_rows.extend([{"class":label,"actual":"Absent","predicted_absent":int(tn),"predicted_present":int(fp)},
                               {"class":label,"actual":"Present","predicted_absent":int(fn),"predicted_present":int(tp)}])
        score = np.array([r["scores"][label] for r in rows])
        for t in np.linspace(0,1,101):
            p=(score>=t).astype(int)
            pr,re,ff,_=precision_recall_fscore_support(truth[:,j],p,average="binary",zero_division=0)
            thresholds.append({"class":label,"display_name":DISPLAY[label],"threshold":float(t),"precision":float(pr),"recall":float(re),"f1":float(ff)})
    pd.DataFrame(classes).to_csv(output/"per_class_metrics.csv",index=False)
    pd.DataFrame(confusion_rows).to_csv(output/"one_vs_rest_confusion_matrix.csv",index=False)
    pd.DataFrame(thresholds).to_csv(output/"threshold_metrics.csv",index=False)
    overall={"images_scored":len(rows),"threshold":threshold,"top1_accuracy":float((truth.argmax(1)==score_matrix.argmax(1)).mean()),
             "exact_match_accuracy":float(np.all(truth==pred,axis=1).mean()),
             "labelwise_accuracy":float((truth==pred).mean()),"macro_precision":float(precision_recall_fscore_support(truth,pred,average='macro',zero_division=0)[0]),
             "macro_recall":float(precision_recall_fscore_support(truth,pred,average='macro',zero_division=0)[1]),
             "macro_f1":float(precision_recall_fscore_support(truth,pred,average='macro',zero_division=0)[2]),
             "note":"Each category is evaluated one-vs-rest at image-crop level. COCO box category is crop-level reference; this is not box localization mAP."}
    (output/"aggregate_metrics.json").write_text(json.dumps(overall,indent=2),encoding="utf-8")
    fig,axes=plt.subplots(1,len(LABELS),figsize=(13.5,3.6),dpi=180)
    for ax,c in zip(axes,classes):
        cm=np.array([[c['TN'],c['FP']],[c['FN'],c['TP']]])
        ax.imshow(cm,cmap='Blues',vmin=0)
        for y in range(2):
            for x in range(2): ax.text(x,y,str(cm[y,x]),ha='center',va='center')
        ax.set_xticks([0,1],['Absent','Present'],rotation=20,ha='right'); ax.set_yticks([0,1],['Absent','Present']); ax.set_title(c['display_name'])
    fig.suptitle(f'Leaf crop one-vs-rest confusion matrices (n={len(rows)}, threshold={threshold:.2f})'); fig.tight_layout(); fig.savefig(output/'confusion_matrices.png',bbox_inches='tight'); plt.close(fig)
    metrics=pd.DataFrame(classes).set_index('display_name')[['accuracy','precision','recall','f1','specificity']]
    ax=metrics.plot(kind='bar',figsize=(9,4.8),ylim=(0,1.08),width=.78); ax.set_ylabel('Score'); ax.set_xlabel(''); ax.set_title('Per-category crop metrics'); ax.grid(axis='y',alpha=.25); plt.tight_layout(); plt.savefig(output/'per_class_metrics.png',dpi=180,bbox_inches='tight'); plt.close()
    frame=pd.DataFrame(thresholds); fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True,sharey=True,dpi=180)
    for ax,label in zip(axes.flat,LABELS):
        subset=frame[frame['class']==label]
        for m in ['precision','recall','f1']: ax.plot(subset['threshold'],subset[m],label=m.capitalize())
        ax.set_title(DISPLAY[label]); ax.set_ylim(0,1.05); ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7); fig.suptitle('One-vs-rest precision, recall, and F1 by threshold'); fig.tight_layout(); fig.savefig(output/'threshold_graph.png',bbox_inches='tight'); plt.close(fig)
    return overall, classes


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=DEFAULT_DATASET)
    parser.add_argument('--crop-root',type=Path,default=CROP_ROOT)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--images',type=int,default=500)
    parser.add_argument('--references',type=int,default=21,help='This run expects all 21 COCO validation source images.')
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--model',default=DEFAULT_MODEL)
    parser.add_argument('--threshold',type=float,default=.70)
    parser.add_argument('--request-delay',type=float,default=.25)
    parser.add_argument('--plan-only',action='store_true',help='Write and verify support/test manifests without calling the API.')
    args=parser.parse_args()
    if args.references!=21: parser.error('This configured protocol uses exactly 21 reference crops.')
    if args.images%4: parser.error('--images must be divisible by four for balanced category sampling.')
    dataset=args.dataset.resolve(); crop_root=args.crop_root.resolve(); output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    supports,tests,support_counts,test_counts=make_splits(dataset,crop_root,args.images,args.seed)
    write_manifest(output/'support_manifest.csv',supports); write_manifest(output/'test_manifest.csv',tests)
    config={"dataset":str(dataset),"crop_root":str(crop_root),"source_test_partition":"train","reference_partition":"valid",
            "test_crop_count":len(tests),"test_category_distribution":test_counts,"test_distinct_source_images":len({r['image_id'] for r in tests}),
            "reference_crop_count":len(supports),"reference_source_images":len({r['image_id'] for r in supports}),"reference_category_distribution":support_counts,
            "threshold":args.threshold,"random_seed":args.seed,"crop_margin":0.1,"model":args.model,
            "training_semantics":"In-context visual references in each query; no fine-tuning of OpenAI model weights.",
            "evaluation_unit":"one annotated leaf bounding-box crop per source image; per-category one-vs-rest metrics"}
    (output/'experiment_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('Reference crops:',len(supports),'from',len({r['image_id'] for r in supports}),'source images; category counts:',support_counts)
    print('Test crops:',len(tests),'from',len({r['image_id'] for r in tests}),'distinct train images; category counts:',test_counts)
    support_sources={(r['split'],r['image_id']) for r in supports}
    test_sources={(r['split'],r['image_id']) for r in tests}
    print('Support/test source disjoint:',not bool(support_sources&test_sources))
    if args.plan_only: print('Plan only: no API calls made.'); return

    result_path=output/'openai_coco_leaf_crop_ovr_predictions.csv'
    fields=['source_image_id','source_file','annotation_id','true_category','crop_path','predicted_category','per_category_confidence_json','per_category_evidence_json','parse_error','raw_response']
    saved={}
    if result_path.exists():
        with result_path.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f): saved[row['annotation_id']]=row
    done=set()
    for ann_id,row in saved.items():
        try:
            if set(json.loads(row['per_category_confidence_json']))==set(LABELS): done.add(ann_id)
        except Exception: pass
    load_dotenv(ROOT/'.env'); key=os.getenv('OPENAI_API_KEY')
    if not key: raise RuntimeError('OPENAI_API_KEY missing. API evaluation cannot start.')
    from openai import OpenAI
    client=OpenAI(api_key=key); prompt=prompt_text(supports)
    support_urls=[image_data_url(r['crop_path'],384,75) for r in supports]
    for i,r in enumerate(tests,1):
        aid=str(r['annotation_id'])
        if aid in done: print(f'[{i}/{len(tests)}] already saved: {aid}'); continue
        raw=''
        try:
            content=[{'type':'input_text','text':prompt}]
            content.extend({'type':'input_image','image_url':u,'detail':'low'} for u in support_urls)
            content += [{'type':'input_text','text':'Classify the final leaf crop now.'},
                        {'type':'input_image','image_url':image_data_url(r['crop_path'],1024,88),'detail':'high'}]
            response=client.responses.create(model=args.model,input=[{'role':'user','content':content}])
            raw=response_text(response); parsed=parse_response(raw); scores={l:parsed[l]['confidence'] for l in LABELS}; evidence={l:parsed[l]['evidence'] for l in LABELS}
            predicted=max(LABELS,key=lambda l:scores[l])
            row={'source_image_id':r['image_id'],'source_file':r['source_file'],'annotation_id':aid,'true_category':r['category'],
                 'crop_path':str(r['crop_path']),'predicted_category':predicted,'per_category_confidence_json':json.dumps(scores),
                 'per_category_evidence_json':json.dumps(evidence),'parse_error':'','raw_response':raw}
        except Exception as exc:
            error_text=str(exc)
            row={'source_image_id':r['image_id'],'source_file':r['source_file'],'annotation_id':aid,'true_category':r['category'],
                 'crop_path':str(r['crop_path']),'predicted_category':'','per_category_confidence_json':'{}',
                 'per_category_evidence_json':'{}','parse_error':error_text,'raw_response':raw}
        with result_path.open('a',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            if f.tell()==0: writer.writeheader()
            writer.writerow(row)
        print(f'[{i}/{len(tests)}] {aid}: error={bool(row["parse_error"])}')
        if 'credit_balance_exhausted' in row['parse_error'] or 'insufficient_quota' in row['parse_error']:
            print('OpenAI API credits are exhausted; stopping before sending more requests.')
            break
        if args.request_delay: time.sleep(args.request_delay)
    # Latest row per annotation handles an API error retried after billing is restored.
    latest={}
    with result_path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f): latest[row['annotation_id']]=row
    scored=[]
    test_ids={str(r['annotation_id']) for r in tests}
    for aid,row in latest.items():
        if aid not in test_ids: continue
        try:
            scores=json.loads(row['per_category_confidence_json'])
            if set(scores)==set(LABELS): scored.append({'true_category':row['true_category'],'scores':scores})
        except Exception: pass
    if scored:
        aggregate,classes=compute_metrics(scored,args.threshold,output)
    else:
        aggregate={'images_scored':0,'threshold':args.threshold,'note':'No API predictions were scored; check the saved parse/API error.'}
    aggregate.update({'planned_test_crops':len(tests),'images_unscored':len(tests)-len(scored),'run_complete':len(scored)==len(tests)})
    (output/'aggregate_metrics.json').write_text(json.dumps(aggregate,indent=2),encoding='utf-8')
    lines=[
        '# OpenAI COCO leaf-crop one-vs-rest evaluation','',
        f'- Planned test crops: {len(tests)}',
        f'- Successfully scored: {len(scored)}',
        f'- Unscored: {len(tests)-len(scored)}',
        f'- Labeled support crops per prompt: {len(supports)}',
        f'- Confidence threshold: {args.threshold:.2f}',
        f'- Run complete: {len(scored)==len(tests)}',
    ]
    if scored:
        lines += [
            '',
            '## Overall metrics',
            '',
            f'- Top-1 crop accuracy: {aggregate["top1_accuracy"]:.3%}',
            f'- Exact-match accuracy across all four thresholded labels: {aggregate["exact_match_accuracy"]:.3%}',
            f'- Labelwise accuracy across four one-vs-rest decisions: {aggregate["labelwise_accuracy"]:.3%}',
            f'- Macro precision / recall / F1: {aggregate["macro_precision"]:.3%} / {aggregate["macro_recall"]:.3%} / {aggregate["macro_f1"]:.3%}',
            '',
            '## Per-category metrics',
            '',
            '| Category | Positive N | Negative N | Accuracy | Precision | Recall | F1 | Specificity | TP/TN/FP/FN |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for row in classes:
            lines.append(f'| {row["display_name"]} | {row["positive_support"]} | {row["negative_support"]} | {row["accuracy"]:.3%} | {row["precision"]:.3%} | {row["recall"]:.3%} | {row["f1"]:.3%} | {row["specificity"]:.3%} | {row["TP"]}/{row["TN"]}/{row["FP"]}/{row["FN"]} |')
    lines += [
        '',
        'Categories are evaluated one-vs-rest using COCO crop annotations as reference labels. This is in-context prompting, not model-weight fine-tuning. Crops are one annotated bounding-box instance each; localization accuracy and COCO mAP are not evaluated.',
    ]
    (output/'experiment_summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(aggregate,indent=2)); print('Per-class:')
    for row in classes: print(row['class'],row['positive_support'],'P',round(row['precision'],3),'R',round(row['recall'],3),'F1',round(row['f1'],3),'TN/FP/FN/TP',row['TN'],row['FP'],row['FN'],row['TP'])


if __name__=='__main__': main()
