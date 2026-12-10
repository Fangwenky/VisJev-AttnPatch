# job_11a_cross_arch_llava.py
# Exp 11A: Cross-Architecture Generalization to LLaVA-1.5-7B (CLIP ViT-L/14-336 static 24x24 grid + Llama-2-7B 32-layer MHA)
#   1. Matched n=300 Official LLaVA-1.5-7B AR Baseline (accuracy + median/mean latency)
#   2. Train Top-12 Llama-2 MHA LoRA (r=16) + 384-Head QK-Pointer Router on exact same 1,200 WaveUI-25k samples (seed=108)
#   3. Full ScreenSpot-v2 (n=1,272 & held-out n=1,192): Discrete, 3x3 Sub-Patch, Naive Crop-Zoom, CV-Zoom + Bootstrap CIs + McNemar
#   4. Multi-Difficulty Abstention (Easy Cross-Platform & Hard Same-Platform/Same-Type) + ECE
#   5. Mechanistic Router Layer & Head Specialization Analysis on Llama-2-7B MHA (Layers 20..31)

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import warnings
warnings.filterwarnings("ignore")
import time, math, json, re, random, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from transformers import AutoProcessor, LlavaForConditionalGeneration

import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao
_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False
from peft import LoraConfig, get_peft_model

SEED = 108
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
OUT_JSON = "/content/visjev_exp11a_cross_arch_llava.json"
CKPT_OUT = "/content/visjev_llava15_7b_best.pt"

gpu_name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
print(f"[Exp 11A: LLaVA-1.5-7B Cross-Architecture] GPU: {gpu_name} ({vram_gb} GB) | dtype: {DTYPE}", flush=True)

MODEL_ID = "llava-hf/llava-1.5-7b-hf"
processor = AutoProcessor.from_pretrained(MODEL_ID)
# Critical for full-screen GUI grounding: warp full (W, H) screen to 336x336 (24x24=576 patches) rather than center-cropping away 44% of horizontal desktop edges!
processor.image_processor.do_center_crop = False
processor.image_processor.size = {"height": 336, "width": 336}

base_model = LlavaForConditionalGeneration.from_pretrained(MODEL_ID, dtype=DTYPE, device_map="auto")
base_model.eval()

tcfg = base_model.config.text_config
HIDDEN_SIZE = tcfg.hidden_size          # 4096
NUM_LAYERS = tcfg.num_hidden_layers     # 32
NUM_HEADS = tcfg.num_attention_heads    # 32
NUM_KV_HEADS = getattr(tcfg, "num_key_value_heads", NUM_HEADS)  # 32 (full MHA)
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS     # 128
IMAGE_TOKEN_ID = base_model.config.image_token_index  # 32000
H_GRID_STATIC, W_GRID_STATIC = 24, 24   # CLIP ViT-L/14-336 -> 24x24 = 576 patches
print(f"LLaVA-1.5-7B Config: hidden={HIDDEN_SIZE}, layers={NUM_LAYERS}, heads={NUM_HEADS}, kv_heads={NUM_KV_HEADS}, grid=24x24 (576)", flush=True)

results = {
    "gpu": gpu_name,
    "vram_gb": vram_gb,
    "model_id": MODEL_ID,
    "arch_summary": {
        "vision_encoder": "CLIP-ViT-L/14-336 (static 24x24 = 576 tokens, no 2x2 merger)",
        "llm_backbone": "Vicuna/Llama-2-7B (32 layers, 32 MHA heads, 1D RoPE)",
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "num_heads": NUM_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
    }
}
def save_progress():
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

# Load Full ScreenSpot-v2 (n=1,272) & exact matched splits (seed=42)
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
print(f"Loaded {len(ss_all)} ScreenSpot-v2 samples (disjoint held-out n={len(ss_all)-len(val_cal_80_ids)}).", flush=True)

# =========================================================================
# PART 1: MATCHED n=300 OFFICIAL LLaVA-1.5-7B AR BASELINE
# =========================================================================
print("\n[Part 1] Running Matched n=300 Official LLaVA-1.5-7B AR Baseline...", flush=True)

def parse_llava_ar_point(text, W_orig, H_orig):
    nums = [float(v) for v in re.findall(r'[-+]?\d*\.?\d+', text)]
    if len(nums) >= 4:
        x1, y1, x2, y2 = nums[0], nums[1], nums[2], nums[3]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    elif len(nums) >= 2:
        cx, cy = nums[0], nums[1]
    else:
        return None, None
    if 0.0 <= cx <= 1.05 and 0.0 <= cy <= 1.05:
        return min(1.0, max(0.0, cx)), min(1.0, max(0.0, cy))
    if cx <= 336.0 and cy <= 336.0 and max(nums[:min(4, len(nums))]) <= 336.0:
        return cx / 336.0, cy / 336.0
    if max(nums[:min(4, len(nums))]) <= 1000.0:
        return cx / 1000.0, cy / 1000.0
    return cx / float(W_orig), cy / float(H_orig)

ar_hits, ar_txt, ar_icn, ar_lats = [], [], [], []
with torch.no_grad():
    for idx, s in enumerate(eval_300):
        # LLaVA-1.5 native RefCOCO-style bounding box grounding prompt
        prompt = f"USER: <image>\nProvide the bounding box coordinate of the UI element this sentence describes: {s['instruction']}\nASSISTANT:"
        inputs = processor(text=prompt, images=s["image"], return_tensors="pt").to(DEVICE)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_ids = base_model.generate(**inputs, max_new_tokens=32, do_sample=False)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        out_txt = processor.batch_decode(gen_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
        W_o, H_o = s["image"].size
        px, py = parse_llava_ar_point(out_txt, W_o, H_o)
        x1, y1, x2, y2 = s["bbox_norm"]
        h = int(px is not None and x1 <= px <= x2 and y1 <= py <= y2)
        ar_hits.append(h); ar_lats.append(ms)
        if s["data_type"] == "text": ar_txt.append(h)
        elif s["data_type"] == "icon": ar_icn.append(h)
        if (idx + 1) % 100 == 0:
            print(f"  LLaVA AR [{idx+1}/300] Acc={100*np.mean(ar_hits):.2f}% | Med={np.median(ar_lats):.1f}ms | Mean={np.mean(ar_lats):.1f}ms | sample='{out_txt[:40]}'", flush=True)

AR_MEAN_MS = float(np.mean(ar_lats))
AR_MED_MS = float(np.median(ar_lats))
results["part1_matched_300_ar_llava"] = {
    "n": 300,
    "acc": round(100.0 * np.mean(ar_hits), 2),
    "text_acc": round(100.0 * np.mean(ar_txt), 2),
    "icon_acc": round(100.0 * np.mean(ar_icn), 2),
    "median_ms": round(AR_MED_MS, 1),
    "mean_ms": round(AR_MEAN_MS, 1),
}
save_progress()
torch.cuda.empty_cache(); gc.collect()

# =========================================================================
# PART 2: STREAM 1,200 CLEAN WAVEUI-25K + 100 DISJOINT WAVEUI VAL & TRAIN
# =========================================================================
GENERIC_BAD = ("statictext", "generic", "none", "null", "unknown", "div", "span")
def extract_clean_waveui_instruction(row):
    for key in ("purpose", "description", "name"):
        val = row.get(key)
        if val is None:
            continue
        txt = str(val).strip()
        low = txt.lower()
        if len(txt) < 10 or len(txt.split()) < 2:
            continue
        if any(bad in low for bad in GENERIC_BAD):
            continue
        txt = txt.split("\n")[0].strip()
        if len(txt) > 120:
            txt = txt[:120].rsplit(" ", 1)[0]
        return txt
    return None

N_TRAIN_TARGET = 1200
print(f"\n[Part 2] Streaming {N_TRAIN_TARGET} unique clean WaveUI-25k train + 100 disjoint WaveUI cal samples...", flush=True)
train_data = []
wave_val_100 = []
wave_stream = load_dataset("agentsea/wave-ui-25k", split="train", streaming=True)
for r_idx, row in enumerate(wave_stream):
    if len(train_data) >= N_TRAIN_TARGET and r_idx < 3000:
        continue
    if len(train_data) >= N_TRAIN_TARGET and len(wave_val_100) >= 100:
        break
    instr = extract_clean_waveui_instruction(row)
    img = row.get("image")
    raw_bbox = row.get("bbox")
    if not instr or img is None or raw_bbox is None or len(raw_bbox) != 4 or not isinstance(img, Image.Image):
        continue
    img = img.convert("RGB")
    W, H = img.size
    res = row.get("resolution")
    rw, rh = (float(res[0]), float(res[1])) if (res is not None and len(res) == 2 and res[0] > 0 and res[1] > 0) else (float(W), float(H))
    x1, y1, x2, y2 = [float(v) for v in raw_bbox]
    if max(x1, y1, x2, y2) > 1.05:
        x1, x2 = x1 / rw, x2 / rw
        y1, y2 = y1 / rh, y2 / rh
    if x2 > x1 + 1e-3 and y2 > y1 + 1e-3 and 0.0 <= x1 < 1.0 and 0.0 <= y1 < 1.0:
        item = {"image": img, "instruction": instr, "bbox_norm": [max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)]}
        if len(train_data) < N_TRAIN_TARGET:
            train_data.append(item)
        elif r_idx >= 3000 and len(wave_val_100) < 100:
            wave_val_100.append(item)

print(f"Loaded {len(train_data)} WaveUI train samples and {len(wave_val_100)} disjoint WaveUI cal samples.", flush=True)

# Freeze vision tower & projector; apply LoRA strictly to top-12 Llama-2 decoder layers (20..31)
for p in base_model.parameters():
    p.requires_grad = False

base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base_model.enable_input_require_grads()

POINTER_LAYERS = list(range(NUM_LAYERS - 12, NUM_LAYERS))  # [20..31]
N_PTR_HEADS = len(POINTER_LAYERS) * NUM_HEADS              # 12 * 32 = 384
KV_REPEAT = NUM_HEADS // NUM_KV_HEADS                      # 1 (MHA)

lora_regex = r".*language_model\.layers\.(2[0-9]|3[0-1])\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"
lora_cfg = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=lora_regex,
    bias="none",
)
backbone = get_peft_model(base_model, lora_cfg)
backbone.print_trainable_parameters()

def get_decoder_layers(model):
    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) == NUM_LAYERS:
            if hasattr(module[0], "self_attn") and hasattr(module[0], "input_layernorm"):
                return module
    raise AttributeError("Cannot locate Llama-2 decoder layers!")

# Verify decoder layers & LoRA count
dec_layers_check = get_decoder_layers(backbone)
lora_params = [p for p in backbone.parameters() if p.requires_grad]
lora_n = sum(p.numel() for p in lora_params)
print(f"Verified Llama-2 decoder layers ({len(dec_layers_check)}) | LoRA tensors: {len(lora_params)} ({lora_n/1e6:.2f}M params)", flush=True)

def extract_qk_pointer_maps(outputs, input_ids, model):
    layers = get_decoder_layers(model)
    img_mask = (input_ids == IMAGE_TOKEN_ID)
    img_idx = torch.where(img_mask)[0]
    after_img = int(img_idx[-1].item()) + 1
    all_scores = []
    scale = 1.0 / math.sqrt(HEAD_DIM)
    for l_idx in POINTER_LAYERS:
        layer = layers[l_idx]
        h_in = outputs.hidden_states[l_idx][0]
        q_norm = layer.input_layernorm(h_in[-1:])
        k_norm = layer.input_layernorm(h_in[img_mask])
        q = layer.self_attn.q_proj(q_norm).view(NUM_HEADS, HEAD_DIM).float()
        k = layer.self_attn.k_proj(k_norm).view(-1, NUM_KV_HEADS, HEAD_DIM).float()
        if KV_REPEAT > 1:
            k = k.repeat_interleave(KV_REPEAT, dim=1)
        all_scores.append(torch.einsum("hd,nhd->hn", q, k) * scale)
    attn_maps = torch.cat(all_scores, dim=0)
    h_last = outputs.hidden_states[-1][0]
    return attn_maps, h_last[img_mask].float(), (0.5 * h_last[-1] + 0.5 * h_last[after_img:].mean(dim=0)).float()

class VisJevAttnPatchHeadV3(nn.Module):
    def __init__(self, hidden_size, n_ptr_heads, proj_dim=256):
        super().__init__()
        self.head_router = nn.Sequential(
            nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 256), nn.GELU(), nn.Linear(256, n_ptr_heads),
        )
        self.head_prior = nn.Parameter(torch.zeros(n_ptr_heads))
        self.attn_temp = nn.Parameter(torch.tensor(1.5))
        self.q_res = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, proj_dim))
        self.v_res = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, proj_dim))
        self.pos_mlp = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, proj_dim))
        self.res_scale = nn.Parameter(torch.tensor(0.5))
        self.abstain_head = nn.Sequential(nn.Linear(hidden_size * 2 + 2, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, attn_maps, h_vis, h_q, H_grid, W_grid, return_details=False):
        device = attn_maps.device
        m_mean = attn_maps.mean(dim=-1, keepdim=True)
        m_std = attn_maps.std(dim=-1, keepdim=True).clamp(min=1e-4)
        norm_maps = (attn_maps - m_mean) / m_std
        gate_w = F.softmax(self.head_router(h_q) + self.head_prior, dim=0)
        ptr_logits = (gate_w.unsqueeze(1) * norm_maps).sum(dim=0) * self.attn_temp.clamp(min=0.2, max=12.0)

        ys = (torch.arange(H_grid, device=device, dtype=torch.float32) + 0.5) / H_grid
        xs = (torch.arange(W_grid, device=device, dtype=torch.float32) + 0.5) / W_grid
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        qr = F.normalize(self.q_res(h_q), dim=-1)
        vr = F.normalize(self.v_res(h_vis) + self.pos_mlp(coords), dim=-1)
        res_logits = (vr @ qr) * (self.res_scale * 10.0)

        patch_logits = ptr_logits + res_logits
        patch_p = F.softmax(patch_logits, dim=-1)
        v_att = (patch_p.unsqueeze(1) * h_vis).sum(dim=0)
        max_logit = patch_logits.max().unsqueeze(0)
        entropy = -(patch_p * (patch_p.clamp(min=1e-8).log())).sum().unsqueeze(0)
        abstain_logit = self.abstain_head(torch.cat([h_q, v_att, max_logit, entropy], dim=0))
        out = torch.cat([patch_logits, abstain_logit], dim=0)
        if return_details:
            return out, gate_w, ptr_logits, res_logits
        return out

head = VisJevAttnPatchHeadV3(HIDDEN_SIZE, N_PTR_HEADS, proj_dim=256).to(DEVICE)
head_params = sum(p.numel() for p in head.parameters())
print(f"LLaVA Head params: {head_params/1e6:.2f}M | LoRA params: {lora_n/1e6:.2f}M", flush=True)

def build_gaussian_soft_target(bbox_norm, H_grid, W_grid, sigma_patches=1.0, gauss_weight=0.25):
    x1, y1, x2, y2 = bbox_norm
    bx, by = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    box_t = torch.zeros(H_grid * W_grid, dtype=torch.float32)
    gauss_t = torch.zeros(H_grid * W_grid, dtype=torch.float32)
    for r in range(H_grid):
        cy = (r + 0.5) / H_grid
        dy = (cy - by) * H_grid
        for c in range(W_grid):
            cx = (c + 0.5) / W_grid
            dx = (cx - bx) * W_grid
            idx = r * W_grid + c
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                box_t[idx] = 1.0
            gauss_t[idx] = math.exp(-0.5 * (dx * dx + dy * dy) / (sigma_patches * sigma_patches))
    if box_t.sum() == 0:
        cr = min(H_grid - 1, max(0, int(by * H_grid)))
        cc = min(W_grid - 1, max(0, int(bx * W_grid)))
        box_t[cr * W_grid + cc] = 1.0
    box_t = box_t / box_t.sum()
    gauss_t = gauss_t / gauss_t.sum().clamp(min=1e-8)
    mixed = (1.0 - gauss_weight) * box_t + gauss_weight * gauss_t
    return mixed / mixed.sum()

def soft_argmax_3x3(patch_p, Hg, Wg):
    p2d = patch_p.view(Hg, Wg)
    idx = int(patch_p.argmax().item())
    pr, pc = idx // Wg, idx % Wg
    r0, r1 = max(0, pr - 1), min(Hg, pr + 2)
    c0, c1 = max(0, pc - 1), min(Wg, pc + 2)
    sub = p2d[r0:r1, c0:c1]
    mass = float(sub.sum().item())
    ys = (torch.arange(r0, r1, device=patch_p.device, dtype=torch.float32) + 0.5) / Hg
    xs = (torch.arange(c0, c1, device=patch_p.device, dtype=torch.float32) + 0.5) / Wg
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    denom = max(mass, 1e-8)
    return float((sub * gx).sum().item() / denom), float((sub * gy).sum().item() / denom), mass, (pc + 0.5) / Wg, (pr + 0.5) / Hg

def forward_visjev(img, instruction, measure_time=False, return_details=False):
    prompt = f"USER: <image>\nLocate the UI element: {instruction}, report the bbox coordinates in JSON format.\nASSISTANT:"
    inputs = processor(text=prompt, images=img, return_tensors="pt").to(DEVICE)
    if measure_time:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
    outputs = backbone(**inputs, output_hidden_states=True, use_cache=False)
    attn_maps, h_vis, h_q = extract_qk_pointer_maps(outputs, inputs.input_ids[0], backbone)
    Hg, Wg = H_GRID_STATIC, W_GRID_STATIC
    if return_details:
        logits, gw, ptr_lg, res_lg = head(attn_maps, h_vis, h_q, Hg, Wg, return_details=True)
        ms = (time.perf_counter() - t0) * 1000.0 if measure_time and (torch.cuda.synchronize() or True) else None
        return logits, Hg, Wg, ms, gw, ptr_lg, res_lg
    logits = head(attn_maps, h_vis, h_q, Hg, Wg)
    ms = (time.perf_counter() - t0) * 1000.0 if measure_time and (torch.cuda.synchronize() or True) else None
    return logits, Hg, Wg, ms

GRAD_ACCUM = 4
NEG_PROB = 0.20
optimizer = torch.optim.AdamW([
    {"params": lora_params, "lr": 8e-5, "weight_decay": 0.01},
    {"params": head.parameters(), "lr": 8e-4, "weight_decay": 0.01},
])
total_steps = math.ceil(len(train_data) / GRAD_ACCUM)
warmup_steps = max(10, int(0.08 * total_steps))
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))
)

@torch.no_grad()
def eval_val(samples):
    backbone.eval(); head.eval()
    hits = 0
    for s in samples:
        lg, Hg, Wg, _ = forward_visjev(s["image"], s["instruction"])
        px, py, _, _, _ = soft_argmax_3x3(F.softmax(lg, dim=-1)[:-1], Hg, Wg)
        x1, y1, x2, y2 = s["bbox_norm"]
        hits += int(x1 <= px <= x2 and y1 <= py <= y2)
    backbone.train(); head.train()
    return round(100.0 * hits / len(samples), 2)

best_val, best_state = -1.0, None
backbone.train(); head.train(); optimizer.zero_grad()
t_train0 = time.time()
r_pos, r_neg, n_pos, n_neg = 0.0, 0.0, 0, 0
order = list(range(len(train_data)))
random.shuffle(order)

for step_i, i in enumerate(order):
    s = train_data[i]
    if random.random() < NEG_PROB:
        j = (i + random.randint(1, len(train_data) - 1)) % len(train_data)
        lg, Hg, Wg, _ = forward_visjev(s["image"], train_data[j]["instruction"])
        loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([lg.shape[0] - 1], device=DEVICE))
        r_neg += float(loss.item()); n_neg += 1
    else:
        lg, Hg, Wg, _ = forward_visjev(s["image"], s["instruction"])
        soft_t = build_gaussian_soft_target(s["bbox_norm"], Hg, Wg).to(DEVICE)
        target_full = torch.cat([soft_t, torch.zeros(1, device=DEVICE)])
        loss_kl = -(target_full * F.log_softmax(lg, dim=-1)).sum()
        p_pres = 1.0 - F.softmax(lg, dim=-1)[-1]
        loss = loss_kl + 0.25 * (1.0 - p_pres) ** 2
        r_pos += float(loss.item()); n_pos += 1

    (loss / GRAD_ACCUM).backward()
    if (step_i + 1) % GRAD_ACCUM == 0 or (step_i + 1) == len(order):
        torch.nn.utils.clip_grad_norm_(list(head.parameters()) + lora_params, 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad()

    if (step_i + 1) % 300 == 0 or (step_i + 1) == len(order):
        va = eval_val(val_cal_80)
        tag = ""
        if va >= best_val:
            best_val = va
            best_state = {
                "lora": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items() if "lora_" in k},
                "head": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
            }
            tag = " [NEW BEST]"
        print(f"LLaVA Step [{step_i+1}/{len(order)}] | PosLoss: {r_pos/max(1,n_pos):.3f} | NegLoss: {r_neg/max(1,n_neg):.3f} | Val(SP): {va:.2f}%{tag} | {(time.time()-t_train0)/60:.1f} min", flush=True)

train_min = round((time.time() - t_train0) / 60.0, 1)
backbone.load_state_dict(best_state["lora"], strict=False)
head.load_state_dict(best_state["head"], strict=True)
torch.save(best_state, CKPT_OUT)
ckpt_mb = round(os.path.getsize(CKPT_OUT) / (1024 * 1024), 1)
backbone.eval(); head.eval()
print(f"Saved LLaVA-1.5-7B VisJev checkpoint ({ckpt_mb} MB) in {train_min} min.", flush=True)

# Fit Platt calibration on val_cal_80 AND on disjoint WaveUI-100
def fit_platt(c_list, h_list):
    eps = 1e-4
    xp = torch.tensor([math.log(min(1-eps, max(eps, float(c))) / (1.0 - min(1-eps, max(eps, float(c))))) for c in c_list], device=DEVICE)
    yp = torch.tensor([float(h) for h in h_list], device=DEVICE)
    pa = nn.Parameter(torch.tensor(1.0, device=DEVICE))
    pb = nn.Parameter(torch.tensor(0.0, device=DEVICE))
    po = torch.optim.LBFGS([pa, pb], lr=0.1, max_iter=50)
    def pcl():
        po.zero_grad(); l = F.binary_cross_entropy_with_logits(pa * xp + pb, yp); l.backward(); return l
    po.step(pcl)
    return float(pa.item()), float(pb.item())

def apply_platt(c3, pa, pb):
    eps = 1e-4
    c = min(1.0 - eps, max(eps, float(c3)))
    return 1.0 / (1.0 + math.exp(-(pa * math.log(c / (1.0 - c)) + pb)))

val_c, val_h = [], []
with torch.no_grad():
    for s in val_cal_80:
        lg, Hg, Wg, _ = forward_visjev(s["image"], s["instruction"])
        px, py, c3, _, _ = soft_argmax_3x3(F.softmax(lg, dim=-1)[:-1], Hg, Wg)
        x1, y1, x2, y2 = s["bbox_norm"]
        val_c.append(c3); val_h.append(float(x1 <= px <= x2 and y1 <= py <= y2))
PA, PB = fit_platt(val_c, val_h)

wc, wh = [], []
with torch.no_grad():
    for s in wave_val_100:
        lg, Hg, Wg, _ = forward_visjev(s["image"], s["instruction"])
        px, py, c3, _, _ = soft_argmax_3x3(F.softmax(lg, dim=-1)[:-1], Hg, Wg)
        x1, y1, x2, y2 = s["bbox_norm"]
        wc.append(c3); wh.append(float(x1 <= px <= x2 and y1 <= py <= y2))
PA_W, PB_W = fit_platt(wc, wh)

results["part2_training_llava"] = {
    "train_samples": len(train_data),
    "train_minutes": train_min,
    "head_params_m": round(head_params / 1e6, 2),
    "lora_params_m": round(lora_n / 1e6, 2),
    "ckpt_mb": ckpt_mb,
    "best_val_sp": best_val,
    "platt_ss80": {"a": round(PA, 3), "b": round(PB, 3)},
    "platt_waveui100": {"a": round(PA_W, 3), "b": round(PB_W, 3)},
}
save_progress()

# =========================================================================
# PART 3: FULL SCREENSPOT-V2 (n=1,272 & held-out n=1,192) + MECHANISTIC ROUTING
# =========================================================================
print("\n[Part 3] Running Full ScreenSpot-v2 (n=1,272) + Mechanistic Layer Routing on VisJev-LLaVA-7B...", flush=True)
disc_h, sp_h, ptr_h, res_h = [], [], [], []
nz85_h, cv82_h, cv85_h, cv90_h = [], [], [], []
sp_lats, cv82_lats, cv85_lats, cv90_lats = [], [], [], []
esc82, acc82, esc85, acc85, esc90, acc90 = 0, 0, 0, 0, 0, 0
confs_all, confs_wave_all = [], []
plat_stats = {}

layer_w_txt = np.zeros(len(POINTER_LAYERS), dtype=np.float64)
layer_w_icn = np.zeros(len(POINTER_LAYERS), dtype=np.float64)
head_w_all = np.zeros((len(POINTER_LAYERS), NUM_HEADS), dtype=np.float64)
nt_c, ni_c = 0, 0

with torch.no_grad():
    for idx, s in enumerate(ss_all):
        lg, Hg, Wg, ms1, gw, ptr_lg, res_lg = forward_visjev(s["image"], s["instruction"], measure_time=True, return_details=True)
        probs = F.softmax(lg, dim=-1)
        p_abs = float(probs[-1].item())
        px, py, c3, dx, dy = soft_argmax_3x3(probs[:-1], Hg, Wg)
        cc = apply_platt(c3, PA, PB)
        cc_w = apply_platt(c3, PA_W, PB_W)
        x1, y1, x2, y2 = s["bbox_norm"]

        hd = int(x1 <= dx <= x2 and y1 <= dy <= y2)
        hsp = int(x1 <= px <= x2 and y1 <= py <= y2)
        ppx, ppy, _, _, _ = soft_argmax_3x3(F.softmax(ptr_lg, dim=-1), Hg, Wg)
        rpx, rpy, _, _, _ = soft_argmax_3x3(F.softmax(res_lg, dim=-1), Hg, Wg)
        hptr = int(x1 <= ppx <= x2 and y1 <= ppy <= y2)
        hres = int(x1 <= rpx <= x2 and y1 <= rpy <= y2)

        disc_h.append(hd); sp_h.append(hsp); ptr_h.append(hptr); res_h.append(hres)
        sp_lats.append(ms1); confs_all.append(cc); confs_wave_all.append(cc_w)

        gw_mat = gw.view(len(POINTER_LAYERS), NUM_HEADS).cpu().numpy()
        head_w_all += gw_mat
        lw = gw_mat.sum(axis=1)
        if s["data_type"] == "text":
            layer_w_txt += lw; nt_c += 1
        elif s["data_type"] == "icon":
            layer_w_icn += lw; ni_c += 1

        hnz85, hcv82, hcv85, hcv90 = hsp, hsp, hsp, hsp
        l82, l85, l90 = ms1, ms1, ms1
        if cc < 0.90 and p_abs < 0.5:
            img = s["image"]; W, H = img.size
            cx1 = max(0.0, min(0.5, px - 0.25))
            cy1 = max(0.0, min(0.5, py - 0.25))
            crop = img.crop((int(cx1*W), int(cy1*H), int((cx1+0.5)*W), int((cy1+0.5)*H)))
            lg2, Hg2, Wg2, ms2 = forward_visjev(crop, s["instruction"], measure_time=True)
            probs2 = F.softmax(lg2, dim=-1)
            p_abs2 = float(probs2[-1].item())
            lx, ly, c3_2, _, _ = soft_argmax_3x3(probs2[:-1], Hg2, Wg2)
            cc2 = apply_platt(c3_2, PA, PB)
            gx, gy = cx1 + lx * 0.5, cy1 + ly * 0.5
            hcrop = int(x1 <= gx <= x2 and y1 <= gy <= y2)
            accept = (cc2 >= cc and p_abs2 < 0.5)

            esc90 += 1; l90 = ms1 + ms2
            if accept:
                acc90 += 1; hcv90 = hcrop
            if cc < 0.85:
                esc85 += 1; l85 = ms1 + ms2; hnz85 = hcrop
                if accept:
                    acc85 += 1; hcv85 = hcrop
            if cc < 0.82:
                esc82 += 1; l82 = ms1 + ms2
                if accept:
                    acc82 += 1; hcv82 = hcrop

        nz85_h.append(hnz85); cv82_h.append(hcv82); cv85_h.append(hcv85); cv90_h.append(hcv90)
        cv82_lats.append(l82); cv85_lats.append(l85); cv90_lats.append(l90)

        pk = f"{s['data_source']}_{s['data_type']}"
        plat_stats.setdefault(pk, {"sp": [], "nz": [], "cv85": [], "cv90": []})
        plat_stats[pk]["sp"].append(hsp); plat_stats[pk]["nz"].append(hnz85)
        plat_stats[pk]["cv85"].append(hcv85); plat_stats[pk]["cv90"].append(hcv90)

        if (idx + 1) % 400 == 0 or (idx + 1) == len(ss_all):
            print(f"  LLaVA Full [{idx+1}/1272] Disc={100*np.mean(disc_h):.2f}% | SP={100*np.mean(sp_h):.2f}% | NZ85={100*np.mean(nz85_h):.2f}% | CV85={100*np.mean(cv85_h):.2f}% | CV90={100*np.mean(cv90_h):.2f}%", flush=True)

def bootstrap_ci(arr, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=np.float64)
    means = rng.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1) * 100.0
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]

def mcnemar_exact(a, b):
    # b outperforms a: n01 = (a==0 & b==1), n10 = (a==1 & b==0)
    a = np.asarray(a); b = np.asarray(b)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0}
    from math import comb
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    return {"n01": n01, "n10": n10, "p_value": p}

def compute_ece(cs, hs, n_bins=10):
    cs, hs = np.asarray(cs, dtype=np.float64), np.asarray(hs, dtype=np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (cs > bins[b]) & (cs <= bins[b+1]) if b > 0 else (cs >= bins[b]) & (cs <= bins[b+1])
        if m.sum() > 0:
            ece += (m.sum() / len(cs)) * abs(hs[m].mean() - cs[m].mean())
    return round(float(ece), 4)

def weighted_summary(hits_arr, lats_arr):
    t_h = [h for h, s in zip(hits_arr, ss_all) if s["data_type"] == "text"]
    i_h = [h for h, s in zip(hits_arr, ss_all) if s["data_type"] == "icon"]
    m_lat = float(np.mean(lats_arr))
    return {
        "overall": round(100.0 * np.mean(hits_arr), 2),
        "ci95": bootstrap_ci(hits_arr),
        "text": round(100.0 * np.mean(t_h), 2),
        "icon": round(100.0 * np.mean(i_h), 2),
        "median_ms": round(float(np.median(lats_arr)), 1),
        "mean_ms": round(m_lat, 1),
        "speedup_mean": round(AR_MEAN_MS / m_lat, 2),
    }

held_mask = [s["orig_idx"] not in val_cal_80_ids for s in ss_all]
head_w_mean = head_w_all / len(ss_all)
flat_top5 = np.argsort(head_w_mean.reshape(-1))[::-1][:5]
top5_heads = [
    {"layer": int(POINTER_LAYERS[idx // NUM_HEADS]), "head": int(idx % NUM_HEADS), "depth_pct": round(100.0 * (POINTER_LAYERS[idx // NUM_HEADS] + 1) / NUM_LAYERS, 1), "weight": round(float(head_w_mean.reshape(-1)[idx]), 4)}
    for idx in flat_top5
]

results["part3_full1272_llava"] = {
    "discrete": weighted_summary(disc_h, sp_lats),
    "ptr_only_acc": round(100.0 * np.mean(ptr_h), 2),
    "res_only_acc": round(100.0 * np.mean(res_h), 2),
    "sp": weighted_summary(sp_h, sp_lats),
    "naive85": weighted_summary(nz85_h, cv85_lats),
    "cv82": {**weighted_summary(cv82_h, cv82_lats), "esc_pct": round(100*esc82/len(ss_all), 1), "accept_pct": round(100*acc82/max(1,esc82), 1)},
    "cv85": {**weighted_summary(cv85_h, cv85_lats), "esc_pct": round(100*esc85/len(ss_all), 1), "accept_pct": round(100*acc85/max(1,esc85), 1)},
    "cv90": {**weighted_summary(cv90_h, cv90_lats), "esc_pct": round(100*esc90/len(ss_all), 1), "accept_pct": round(100*acc90/max(1,esc90), 1)},
    "ece_full1272_ss_platt": compute_ece(confs_all, sp_h),
    "ece_full1272_waveui_platt": compute_ece(confs_wave_all, sp_h),
    "heldout_1192": {
        "sp_acc": round(100.0 * np.mean([h for h, m in zip(sp_h, held_mask) if m]), 2),
        "cv85_acc": round(100.0 * np.mean([h for h, m in zip(cv85_h, held_mask) if m]), 2),
        "cv90_acc": round(100.0 * np.mean([h for h, m in zip(cv90_h, held_mask) if m]), 2),
    },
    "mcnemar": {
        "3x3_vs_1x1": mcnemar_exact(disc_h, sp_h),
        "cv85_vs_sp": mcnemar_exact(sp_h, cv85_h),
        "cv90_vs_sp": mcnemar_exact(sp_h, cv90_h),
        "cv85_vs_naive85": mcnemar_exact(nz85_h, cv85_h),
    },
    "mechanistic_routing": {
        "pointer_layers": POINTER_LAYERS,
        "text_layer_weights": [round(float(x), 4) for x in (layer_w_txt / max(1, nt_c))],
        "icon_layer_weights": [round(float(x), 4) for x in (layer_w_icn / max(1, ni_c))],
        "top5_heads": top5_heads,
        "attn_temp": round(float(head.attn_temp.item()), 4),
        "res_scale": round(float(head.res_scale.item()), 4),
    },
    "by_platform": {
        k: {
            "n": len(v["sp"]),
            "sp": round(100*np.mean(v["sp"]), 2),
            "nz": round(100*np.mean(v["nz"]), 2),
            "cv85": round(100*np.mean(v["cv85"]), 2),
            "cv90": round(100*np.mean(v["cv90"]), 2),
        }
        for k, v in sorted(plat_stats.items())
    },
}
save_progress()

# =========================================================================
# PART 4: MATCHED n=300 ACCURACY + MULTI-DIFFICULTY ABSTENTION + ECE
# =========================================================================
print("\n[Part 4] Running Matched n=300 Eval & Multi-Difficulty Abstention on VisJev-LLaVA-7B...", flush=True)
pos_pabs, easy_pabs, hard_pabs, confs300, hits300, cv85_300 = [], [], [], [], [], []
by_pt = {}
for idx, s in enumerate(eval_300):
    by_pt.setdefault((s["data_source"], s["data_type"]), []).append(idx)

orig_to_pos = {s["orig_idx"]: i for i, s in enumerate(ss_all)}
with torch.no_grad():
    for i, s in enumerate(eval_300):
        g_idx = orig_to_pos[s["orig_idx"]]
        hits300.append(sp_h[g_idx])
        cv85_300.append(cv85_h[g_idx])
        confs300.append(confs_all[g_idx])

        lg, _, _, _ = forward_visjev(s["image"], s["instruction"])
        pos_pabs.append(float(F.softmax(lg, dim=-1)[-1].item()))

        diff_cands = [j for j, o in enumerate(eval_300) if o["data_source"] != s["data_source"]]
        j_easy = diff_cands[(i * 13 + 7) % len(diff_cands)]
        lge, _, _, _ = forward_visjev(s["image"], eval_300[j_easy]["instruction"])
        easy_pabs.append(float(F.softmax(lge, dim=-1)[-1].item()))

        same_cands = [j for j in by_pt[(s["data_source"], s["data_type"])] if j != i and eval_300[j]["instruction"].lower() != s["instruction"].lower()]
        j_hard = same_cands[(i * 7 + 3) % len(same_cands)] if same_cands else j_easy
        lgh, _, _, _ = forward_visjev(s["image"], eval_300[j_hard]["instruction"])
        hard_pabs.append(float(F.softmax(lgh, dim=-1)[-1].item()))

def abs_metrics(pos_p, neg_p):
    y_true = np.array([0]*len(pos_p) + [1]*len(neg_p))
    y_score = np.array(list(pos_p) + list(neg_p))
    auroc = roc_auc_score(y_true, y_score)
    auprc = average_precision_score(y_true, y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    tpr5 = float(np.interp(0.05, fpr, tpr))
    return {"auroc": round(float(auroc), 4), "auprc": round(float(auprc), 4), "tpr_at_5pct_fpr": round(tpr5, 4)}

results["part4_matched300_and_abstention_llava"] = {
    "sp_acc_300": round(100.0 * np.mean(hits300), 2),
    "cv85_acc_300": round(100.0 * np.mean(cv85_300), 2),
    "ece_300": compute_ece(confs300, hits300),
    "easy_cross_platform": abs_metrics(pos_pabs, easy_pabs),
    "hard_same_platform_same_type": abs_metrics(pos_pabs, hard_pabs),
}
save_progress()
print("\n[Exp 11A DONE] Summary:", json.dumps({
    "ar_300": results["part1_matched_300_ar_llava"],
    "train": results["part2_training_llava"],
    "sp_1272": results["part3_full1272_llava"]["sp"],
    "cv85_1272": results["part3_full1272_llava"]["cv85"],
    "cv90_1272": results["part3_full1272_llava"]["cv90"],
    "routing": results["part3_full1272_llava"]["mechanistic_routing"],
    "abstention": results["part4_matched300_and_abstention_llava"],
}, indent=2), flush=True)
os._exit(0)
