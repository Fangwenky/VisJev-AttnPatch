# job_12a2_3b_full1272_ar_paired.py
# Stage 1B (~42 min on L4, resumable every 100 samples):
#   1. Full n=1,272 Official Qwen2.5-VL-3B-Instruct Autoregressive Baseline (single-sample synchronized latency + parse diagnostics).
#   2. Exact same-split comparisons (full_1272, heldout_1192, eval_300) + paired McNemar & Holm-Bonferroni vs Stage 1A vectors.

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import warnings
warnings.filterwarnings("ignore")
import time, math, json, re, random, gc
import numpy as np
import torch
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
CKPT_PROG = "/content/ar3b_progress_1272.json"
IN_NPZ = "/content/p6_vectors.npz"
OUT_JSON = "/content/visjev_p0_3b_stage1b_fullar.json"

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256*28*28, max_pixels=768*28*28)
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=DTYPE, device_map={"": 0})
base_model.eval()
vcfg = getattr(base_model.config, "vision_config", None)
PATCH_SIZE = getattr(vcfg, "patch_size", 14) if vcfg is not None else 14

ss_ds = load_dataset("lmms-lab/ScreenSpot-v2", split="train")
ss_all = []
for row in ss_ds:
    img = row["image"]
    if not isinstance(img, Image.Image):
        continue
    img = img.convert("RGB")
    W, H = img.size
    x, y, w, h = [float(v) for v in row["bbox"]]
    ss_all.append({
        "orig_idx": len(ss_all),
        "image": img,
        "instruction": str(row["instruction"]).strip(),
        "bbox_norm": [max(0.0, min(1.0, x/W)), max(0.0, min(1.0, y/H)), max(0.0, min(1.0, (x+w)/W)), max(0.0, min(1.0, (y+h)/H))],
        "data_type": str(row.get("data_type", "unknown")).lower(),
        "data_source": str(row.get("data_source", "unknown")).lower(),
    })

rng42 = random.Random(42)
ss_shuf = list(ss_all)
rng42.shuffle(ss_shuf)
eval_300 = ss_shuf[:300]
val_cal_80 = ss_shuf[300:380]
val_cal_80_ids = set(s["orig_idx"] for s in val_cal_80)
idx_full = list(range(len(ss_all)))
idx_1192 = [i for i in idx_full if i not in val_cal_80_ids]
idx_300 = [s["orig_idx"] for s in eval_300]

def parse_ar_point_diag(text, W_proc, H_proc):
    m4 = re.search(r'"bbox_2d"\s*:\s*\[\s*([-+]?[0-9.]+)\s*,\s*([-+]?[0-9.]+)\s*,\s*([-+]?[0-9.]+)\s*,\s*([-+]?[0-9.]+)\s*\]', text)
    mode = "strict_json"
    if m4:
        x1, y1, x2, y2 = [float(m4.group(i)) for i in range(1, 5)]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    else:
        nums = re.findall(r'[-+]?\d*\.?\d+', text)
        if len(nums) >= 4:
            mode = "fallback_4num"
            x1, y1, x2, y2 = [float(v) for v in nums[:4]]
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        elif len(nums) >= 2:
            mode = "fallback_2num"
            cx, cy = float(nums[0]), float(nums[1])
        else:
            return None, None, "parse_fail", False
    if 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0:
        nx, ny = cx, cy
    else:
        nx, ny = cx / float(W_proc), cy / float(H_proc)
    oor = not (0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0)
    return nx, ny, mode, oor

ar_hits, ar_lats, ar_toks, ar_modes, ar_oors = [], [], [], [], []
if os.path.exists(CKPT_PROG):
    saved = json.load(open(CKPT_PROG))
    ar_hits = saved["hits"]
    ar_lats = saved["lats"]
    ar_toks = saved["toks"]
    ar_modes = saved["modes"]
    ar_oors = saved["oors"]
    print(f"Resuming 3B Full-1272 AR from sample {len(ar_hits)}/1272...", flush=True)

start_idx = len(ar_hits)
with torch.no_grad():
    if start_idx == 0:
        for ws in ss_all[:2]:
            prompt = f"Locate the UI element: {ws['instruction']}, report the bbox coordinates in JSON format."
            msgs = [{"role": "user", "content": [{"type": "image", "image": ws["image"]}, {"type": "text", "text": prompt}]}]
            inp = processor(text=[processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)], images=[ws["image"]], return_tensors="pt").to(DEVICE)
            _ = base_model.generate(**inp, max_new_tokens=48, do_sample=False)

    for idx in range(start_idx, len(ss_all)):
        s = ss_all[idx]
        prompt = f"Locate the UI element: {s['instruction']}, report the bbox coordinates in JSON format."
        msgs = [{"role": "user", "content": [{"type": "image", "image": s["image"]}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[s["image"]], return_tensors="pt").to(DEVICE)
        grid_thw = inputs.image_grid_thw[0].cpu().tolist()
        H_proc, W_proc = grid_thw[1] * PATCH_SIZE, grid_thw[2] * PATCH_SIZE
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = base_model.generate(**inputs, max_new_tokens=48, do_sample=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        new_toks = gen_ids[:, inputs.input_ids.shape[1]:]
        ar_toks.append(int(new_toks.shape[1]))
        out_txt = processor.batch_decode(new_toks, skip_special_tokens=True)[0]
        px, py, mode, oor = parse_ar_point_diag(out_txt, W_proc, H_proc)
        x1, y1, x2, y2 = s["bbox_norm"]
        h = int(px is not None and not oor and x1 <= px <= x2 and y1 <= py <= y2)
        ar_hits.append(h); ar_lats.append(ms); ar_modes.append(mode); ar_oors.append(int(oor))

        if (idx + 1) % 100 == 0 or (idx + 1) == len(ss_all):
            with open(CKPT_PROG, "w") as f:
                json.dump({"hits": ar_hits, "lats": ar_lats, "toks": ar_toks, "modes": ar_modes, "oors": ar_oors}, f)
            print(f"  [1B AR {idx+1}/1272] Acc={100*np.mean(ar_hits):.2f}% | p50={np.median(ar_lats):.1f}ms | Mean={np.mean(ar_lats):.1f}ms | Toks={np.mean(ar_toks):.1f}", flush=True)

def bootstrap_ci(arr, n_boot=5000, seed=42):
    a = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1) * 100.0
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]

def lat_summary(ms_list):
    a = np.asarray(ms_list, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 2),
        "mean_ms": round(float(np.mean(a)), 2),
        "p95_ms": round(float(np.percentile(a, 95)), 2),
    }

def exact_mcnemar_p(hits_a, hits_b):
    b = sum(1 for a, c in zip(hits_a, hits_b) if a == 0 and c == 1)
    c = sum(1 for a, d in zip(hits_a, hits_b) if a == 1 and d == 0)
    n = b + c
    if n == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0}
    k = min(b, c)
    log_half_n = -n * math.log(2.0)
    tail, log_c = 0.0, 0.0
    for i in range(k + 1):
        if i > 0:
            log_c += math.log(n - i + 1) - math.log(i)
        tail += math.exp(log_c + log_half_n)
    return {"n01": int(b), "n10": int(c), "p_value": min(1.0, 2.0 * tail)}

def holm_bonferroni(named_pvals):
    items = sorted(named_pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running_max = {}, 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj

def summarize_subset(indices):
    hs = [ar_hits[i] for i in indices]
    ts = [ar_hits[i] for i in indices if ss_all[i]["data_type"] == "text"]
    ic = [ar_hits[i] for i in indices if ss_all[i]["data_type"] == "icon"]
    ls = [ar_lats[i] for i in indices]
    tk = [ar_toks[i] for i in indices]
    return {
        "n": len(indices),
        "overall": round(100.0 * np.mean(hs), 2),
        "ci95": bootstrap_ci(hs),
        "text": round(100.0 * np.mean(ts), 2),
        "icon": round(100.0 * np.mean(ic), 2),
        "latency": lat_summary(ls),
        "mean_generated_tokens": round(float(np.mean(tk)), 2),
        "p95_generated_tokens": round(float(np.percentile(tk, 95)), 1),
    }

mode_cnt = {m: ar_modes.count(m) for m in ["strict_json", "fallback_4num", "fallback_2num", "parse_fail"]}
out = {
    "ar3b_full_1272": summarize_subset(idx_full),
    "ar3b_heldout_1192": summarize_subset(idx_1192),
    "ar3b_eval_300": summarize_subset(idx_300),
    "parse_diagnostics_full1272": {
        "strict_json_pct": round(100.0 * mode_cnt["strict_json"] / len(ss_all), 2),
        "fallback_numeric_pct": round(100.0 * (mode_cnt["fallback_4num"] + mode_cnt["fallback_2num"]) / len(ss_all), 2),
        "parse_fail_pct": round(100.0 * mode_cnt["parse_fail"] / len(ss_all), 2),
        "out_of_range_pct": round(100.0 * sum(ar_oors) / len(ss_all), 2),
        "raw_counts": mode_cnt,
    },
}

if os.path.exists(IN_NPZ):
    v = np.load(IN_NPZ)
    disc = v["disc"].tolist()
    sp = v["sp"].tolist()
    cv85 = v["orig_cv85"].tolist()
    nz85 = v["orig_nz85"].tolist()
    wcv = v["wave_cv_sel"].tolist()
    tests = {
        "full1272_3x3_vs_1x1": exact_mcnemar_p(disc, sp),
        "full1272_sp_vs_ar3b": exact_mcnemar_p(ar_hits, sp),
        "full1272_cv85_vs_ar3b": exact_mcnemar_p(ar_hits, cv85),
        "full1272_wavecv_vs_ar3b": exact_mcnemar_p(ar_hits, wcv),
        "full1272_cv85_vs_sp": exact_mcnemar_p(sp, cv85),
        "full1272_cv85_vs_naive85": exact_mcnemar_p(nz85, cv85),
        "held1192_sp_vs_ar3b": exact_mcnemar_p([ar_hits[i] for i in idx_1192], [sp[i] for i in idx_1192]),
        "held1192_wavecv_vs_ar3b": exact_mcnemar_p([ar_hits[i] for i in idx_1192], [wcv[i] for i in idx_1192]),
        "eval300_sp_vs_ar3b": exact_mcnemar_p([ar_hits[i] for i in idx_300], [sp[i] for i in idx_300]),
    }
    holm = holm_bonferroni({k: val["p_value"] for k, val in tests.items()})
    for k in tests:
        tests[k]["holm_adjusted_p"] = holm[k]
    out["paired_mcnemar_with_holm"] = tests

with open(OUT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print("\n[Stage 1B COMPLETE] Saved", OUT_JSON, flush=True)
