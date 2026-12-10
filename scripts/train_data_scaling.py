# job_11c_data_scaling.py
# Exp 11C: Controlled WaveUI-25k Sample-Efficiency Scaling Law on VisJev-AttnPatch-3B
# Evaluates N in {150, 300, 600, 1200, 2400} under the EXACT SAME 768-tok HiRes Gaussian soft-target recipe (seed=108).
# Reuses /content/visjev_phase6_best.pt for N=1200 and trains N in {150, 300, 600, 2400} cleanly by resetting LoRA A/B + Head
# on a single in-VRAM Qwen2.5-VL-3B-Instruct instance (0 VRAM fragmentation).

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import warnings
warnings.filterwarnings("ignore")
import time, math, json, random, gc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from datasets import load_dataset
from sklearn.metrics import roc_auc_score
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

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
CKPT_1200 = "/content/visjev_phase6_best.pt"
OUT_JSON = "/content/visjev_exp11c_scaling.json"

gpu_name = torch.cuda.get_device_name(0)
print(f"[Exp 11C: WaveUI-25k Data Scaling Law (150..2400)] GPU: {gpu_name}", flush=True)

# 1. Load ScreenSpot-v2 (n=1,272)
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

# 2. Stream 2,400 unique clean WaveUI-25k samples once (nested prefixes 150 c 300 c 600 c 1200 c 2400!)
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

print("Streaming 2,400 clean WaveUI-25k samples...", flush=True)
wave_2400 = []
wave_stream = load_dataset("agentsea/wave-ui-25k", split="train", streaming=True)
for row in wave_stream:
    if len(wave_2400) >= 2400:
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
        wave_2400.append({"image": img, "instruction": instr, "bbox_norm": [max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)]})
print(f"Loaded {len(wave_2400)} WaveUI-25k samples.", flush=True)

# 3. Load single in-VRAM Qwen2.5-VL-3B-Instruct + PEFT wrapper
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256*28*28, max_pixels=768*28*28)
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=DTYPE, device_map="auto")
base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
base_model.enable_input_require_grads()

tcfg = getattr(base_model.config, "text_config", base_model.config)
vcfg = getattr(base_model.config, "vision_config", None)
HIDDEN_SIZE = getattr(tcfg, "hidden_size", 2048)
NUM_LAYERS = getattr(tcfg, "num_hidden_layers", 36)
NUM_HEADS = getattr(tcfg, "num_attention_heads", 16)
NUM_KV_HEADS = getattr(tcfg, "num_key_value_heads", 2)
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
IMAGE_TOKEN_ID = getattr(base_model.config, "image_token_id", 151655)
SPATIAL_MERGE = getattr(vcfg, "spatial_merge_size", 2) if vcfg is not None else 2

POINTER_LAYERS = list(range(NUM_LAYERS - 12, NUM_LAYERS))
N_PTR_HEADS = len(POINTER_LAYERS) * NUM_HEADS
KV_REPEAT = NUM_HEADS // NUM_KV_HEADS

lora_cfg = LoraConfig(
    r=24, lora_alpha=48, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    layers_pattern="layers", layers_to_transform=list(range(NUM_LAYERS - 16, NUM_LAYERS)), bias="none",
)
backbone = get_peft_model(base_model, lora_cfg)

def reset_lora_weights(model, seed=108):
    torch.manual_seed(seed)
    for name, param in model.named_parameters():
        if "lora_A" in name:
            nn.init.kaiming_uniform_(param, a=math.sqrt(5))
        elif "lora_B" in name:
            nn.init.zeros_(param)

def get_decoder_layers(model):
    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) == NUM_LAYERS:
            if hasattr(module[0], "self_attn") and hasattr(module[0], "input_layernorm"):
                return module
    raise AttributeError("Cannot locate decoder layers!")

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

    def forward(self, attn_maps, h_vis, h_q, H_grid, W_grid):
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
        return torch.cat([patch_logits, abstain_logit], dim=0)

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

def forward_model(head_mod, img, instruction):
    prompt = f"Locate the UI element: {instruction}, report the bbox coordinates in JSON format."
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(DEVICE)
    outputs = backbone(**inputs, output_hidden_states=True, use_cache=False)
    layers = get_decoder_layers(backbone)
    input_ids = inputs.input_ids[0]
    img_mask = (input_ids == IMAGE_TOKEN_ID)
    after_img = int(torch.where(img_mask)[0][-1].item()) + 1
    scale = 1.0 / math.sqrt(HEAD_DIM)
    scores = []
    for l_idx in POINTER_LAYERS:
        layer = layers[l_idx]
        h_in = outputs.hidden_states[l_idx][0]
        q = layer.self_attn.q_proj(layer.input_layernorm(h_in[-1:])).view(NUM_HEADS, HEAD_DIM).float()
        k = layer.self_attn.k_proj(layer.input_layernorm(h_in[img_mask])).view(-1, NUM_KV_HEADS, HEAD_DIM).float()
        k = k.repeat_interleave(KV_REPEAT, dim=1)
        scores.append(torch.einsum("hd,nhd->hn", q, k) * scale)
    attn_maps = torch.cat(scores, dim=0)
    h_last = outputs.hidden_states[-1][0]
    grid_thw = inputs.image_grid_thw[0].cpu().tolist()
    Hg, Wg = grid_thw[1] // SPATIAL_MERGE, grid_thw[2] // SPATIAL_MERGE
    logits = head_mod(attn_maps, h_last[img_mask].float(), (0.5 * h_last[-1] + 0.5 * h_last[after_img:].mean(dim=0)).float(), Hg, Wg)
    return logits, Hg, Wg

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

@torch.no_grad()
def evaluate_checkpoint(head_mod):
    backbone.eval(); head_mod.eval()
    vc, vh = [], []
    for s in val_cal_80:
        lg, Hg, Wg = forward_model(head_mod, s["image"], s["instruction"])
        px, py, c3, _, _ = soft_argmax_3x3(F.softmax(lg, dim=-1)[:-1], Hg, Wg)
        x1, y1, x2, y2 = s["bbox_norm"]
        vc.append(c3); vh.append(float(x1 <= px <= x2 and y1 <= py <= y2))
    PA, PB = fit_platt(vc, vh)

    disc_h, sp_h, cv85_h = [], [], []
    sp_txt, sp_icn, cv_txt, cv_icn = [], [], [], []
    for s in ss_all:
        lg, Hg, Wg = forward_model(head_mod, s["image"], s["instruction"])
        probs = F.softmax(lg, dim=-1)
        p_abs = float(probs[-1].item())
        px, py, c3, dx, dy = soft_argmax_3x3(probs[:-1], Hg, Wg)
        cc = apply_platt(c3, PA, PB)
        x1, y1, x2, y2 = s["bbox_norm"]
        hd = int(x1 <= dx <= x2 and y1 <= dy <= y2)
        hsp = int(x1 <= px <= x2 and y1 <= py <= y2)
        hcv = hsp
        if cc < 0.85 and p_abs < 0.5:
            img = s["image"]; W, H = img.size
            cx1, cy1 = max(0.0, min(0.5, px - 0.25)), max(0.0, min(0.5, py - 0.25))
            crop = img.crop((int(cx1*W), int(cy1*H), int((cx1+0.5)*W), int((cy1+0.5)*H)))
            lg2, Hg2, Wg2 = forward_model(head_mod, crop, s["instruction"])
            probs2 = F.softmax(lg2, dim=-1)
            lx, ly, c3_2, _, _ = soft_argmax_3x3(probs2[:-1], Hg2, Wg2)
            if apply_platt(c3_2, PA, PB) >= cc and float(probs2[-1].item()) < 0.5:
                gx, gy = cx1 + lx * 0.5, cy1 + ly * 0.5
                hcv = int(x1 <= gx <= x2 and y1 <= gy <= y2)
        disc_h.append(hd); sp_h.append(hsp); cv85_h.append(hcv)
        if s["data_type"] == "text":
            sp_txt.append(hsp); cv_txt.append(hcv)
        elif s["data_type"] == "icon":
            sp_icn.append(hsp); cv_icn.append(hcv)

    # Hard same-platform abstention on n=150 subset of eval_300 for fast exact comparison
    by_pt = {}
    for idx, s in enumerate(eval_300):
        by_pt.setdefault((s["data_source"], s["data_type"]), []).append(idx)
    pos_p, hard_p = [], []
    for i in range(150):
        s = eval_300[i]
        lg, _, _ = forward_model(head_mod, s["image"], s["instruction"])
        pos_p.append(float(F.softmax(lg, dim=-1)[-1].item()))
        same_cands = [j for j in by_pt[(s["data_source"], s["data_type"])] if j != i and eval_300[j]["instruction"].lower() != s["instruction"].lower()]
        j_h = same_cands[(i * 7 + 3) % len(same_cands)]
        lgh, _, _ = forward_model(head_mod, s["image"], eval_300[j_h]["instruction"])
        hard_p.append(float(F.softmax(lgh, dim=-1)[-1].item()))
    auroc_hard = float(roc_auc_score([0]*len(pos_p) + [1]*len(hard_p), pos_p + hard_p))

    return {
        "discrete_1272": round(100.0 * np.mean(disc_h), 2),
        "sp_1272": round(100.0 * np.mean(sp_h), 2),
        "sp_text_1272": round(100.0 * np.mean(sp_txt), 2),
        "sp_icon_1272": round(100.0 * np.mean(sp_icn), 2),
        "cv85_1272": round(100.0 * np.mean(cv85_h), 2),
        "cv85_text_1272": round(100.0 * np.mean(cv_txt), 2),
        "cv85_icon_1272": round(100.0 * np.mean(cv_icn), 2),
        "hard_abstain_auroc": round(auroc_hard, 4),
    }

results = {"gpu": gpu_name, "model_id": MODEL_ID, "scaling_curve": {}}
def save_progress():
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

for N in [150, 300, 600, 1200, 2400]:
    print(f"\n=== Scaling Point N = {N} ===", flush=True)
    if N == 1200 and os.path.exists(CKPT_1200):
        print("  Loading verified N=1200 checkpoint /content/visjev_phase6_best.pt...", flush=True)
        head_cur = VisJevAttnPatchHeadV3(HIDDEN_SIZE, N_PTR_HEADS, proj_dim=256).to(DEVICE)
        ck = torch.load(CKPT_1200, map_location="cpu")
        backbone.load_state_dict(ck["lora"], strict=False)
        head_cur.load_state_dict(ck["head"], strict=True)
        ev = evaluate_checkpoint(head_cur)
        ev["train_minutes"] = 17.8
        results["scaling_curve"][str(N)] = ev
        save_progress()
        print(f"  [N={N} Done]", ev, flush=True)
        del head_cur; torch.cuda.empty_cache(); gc.collect()
        continue

    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    reset_lora_weights(backbone, seed=SEED)
    head_cur = VisJevAttnPatchHeadV3(HIDDEN_SIZE, N_PTR_HEADS, proj_dim=256).to(DEVICE)

    subset = wave_2400[:N]
    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": 8e-5, "weight_decay": 0.01},
        {"params": head_cur.parameters(), "lr": 8e-4, "weight_decay": 0.01},
    ])
    GRAD_ACCUM = 4
    NEG_PROB = 0.20
    total_steps = math.ceil(N / GRAD_ACCUM)
    warmup_steps = max(6, int(0.08 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: (s + 1) / warmup_steps if s < warmup_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup_steps) / max(1, total_steps - warmup_steps)))
    )

    eval_interval = max(150, N // 4)
    best_val, best_state = -1.0, None
    backbone.train(); head_cur.train(); optimizer.zero_grad()
    t0 = time.time()
    order = list(range(N))
    random.shuffle(order)

    for step_i, idx in enumerate(order):
        s = subset[idx]
        if random.random() < NEG_PROB:
            j = (idx + random.randint(1, N - 1)) % N
            lg, Hg, Wg = forward_model(head_cur, s["image"], subset[j]["instruction"])
            loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([lg.shape[0] - 1], device=DEVICE))
        else:
            lg, Hg, Wg = forward_model(head_cur, s["image"], s["instruction"])
            soft_t = build_gaussian_soft_target(s["bbox_norm"], Hg, Wg).to(DEVICE)
            target_full = torch.cat([soft_t, torch.zeros(1, device=DEVICE)])
            loss_kl = -(target_full * F.log_softmax(lg, dim=-1)).sum()
            p_pres = 1.0 - F.softmax(lg, dim=-1)[-1]
            loss = loss_kl + 0.25 * (1.0 - p_pres) ** 2

        (loss / GRAD_ACCUM).backward()
        if (step_i + 1) % GRAD_ACCUM == 0 or (step_i + 1) == N:
            torch.nn.utils.clip_grad_norm_(list(head_cur.parameters()) + lora_params, 1.0)
            optimizer.step(); scheduler.step(); optimizer.zero_grad()

        if (step_i + 1) % eval_interval == 0 or (step_i + 1) == N:
            backbone.eval(); head_cur.eval()
            vhits = 0
            with torch.no_grad():
                for vs in val_cal_80:
                    vlg, vHg, vWg = forward_model(head_cur, vs["image"], vs["instruction"])
                    vpx, vpy, _, _, _ = soft_argmax_3x3(F.softmax(vlg, dim=-1)[:-1], vHg, vWg)
                    vx1, vy1, vx2, vy2 = vs["bbox_norm"]
                    vhits += int(vx1 <= vpx <= vx2 and vy1 <= vpy <= vy2)
            va = round(100.0 * vhits / len(val_cal_80), 2)
            if va >= best_val:
                best_val = va
                best_state = {
                    "lora": {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items() if "lora_" in k},
                    "head": {k: v.detach().cpu().clone() for k, v in head_cur.state_dict().items()},
                }
            backbone.train(); head_cur.train()
            print(f"  [N={N}] Step {step_i+1}/{N} | Val(SP)={va:.2f}% (best={best_val:.2f}%) | {(time.time()-t0)/60:.1f}m", flush=True)

    train_min = round((time.time() - t0) / 60.0, 1)
    backbone.load_state_dict(best_state["lora"], strict=False)
    head_cur.load_state_dict(best_state["head"], strict=True)
    ev = evaluate_checkpoint(head_cur)
    ev["train_minutes"] = train_min
    ev["best_val_80"] = best_val
    results["scaling_curve"][str(N)] = ev
    save_progress()
    print(f"  [N={N} Done in {train_min}m]", ev, flush=True)
    del head_cur, best_state, optimizer, scheduler
    torch.cuda.empty_cache(); gc.collect()

print("\n[Exp 11C ALL DONE] Summary:\n" + json.dumps(results, indent=2), flush=True)
os._exit(0)
