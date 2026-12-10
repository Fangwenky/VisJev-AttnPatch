# job_12a3_3b_trained_mrope_and_multiseed.py
# Stage 1C (~44 min per batch, resumable per sub-experiment!):
#   Strictly Zero-ScreenSpot-Exposure Training Suite (checkpoint + Platt selected 100% on disjoint WaveUI-val n=150):
#     1. pre_rope_seed108  (saves /content/visjev_qwen3b_zeroexp_s108.pt + SHA-256)
#     2. post_mrope_trained_seed108 (exact native Qwen2.5-VL 3D M-RoPE applied during training & inference!)
#     3. random_qk_trained_seed108  (frozen norm-matched random orthogonal Q/K projections + trained router & residual!)
#     4. pre_rope_seed2027
#     5. pre_rope_seed3407
#   Automatically skips any sub-experiment already recorded in /content/visjev_p0_3b_stage1c_suite.json!

import os, sys
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import warnings
warnings.filterwarnings("ignore")
import time, math, json, random, gc, hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from datasets import load_dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb

import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao
_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False
from peft import LoraConfig, get_peft_model

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
OUT_JSON = "/content/visjev_p0_3b_stage1c_suite.json"
ZEROEXP_CKPT_OUT = "/content/visjev_qwen3b_zeroexp_s108.pt"

# Optional CLI filter: e.g., pass "batch1" (runs 1,2) or "batch2" (runs 3,4,5) to stay well under 50 min!
BATCH_ARG = os.environ.get("RUN_ONLY", sys.argv[1] if len(sys.argv) > 1 else "all")

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256*28*28, max_pixels=768*28*28)
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=DTYPE, device_map={"": 0})
base_model.eval()

tcfg = getattr(base_model.config, "text_config", base_model.config)
vcfg = getattr(base_model.config, "vision_config", None)
HIDDEN_SIZE = getattr(tcfg, "hidden_size", 2048)
NUM_LAYERS = getattr(tcfg, "num_hidden_layers", 36)
NUM_HEADS = getattr(tcfg, "num_attention_heads", 16)
NUM_KV_HEADS = getattr(tcfg, "num_key_value_heads", 2)
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
IMAGE_TOKEN_ID = getattr(base_model.config, "image_token_id", 151655)
SPATIAL_MERGE = getattr(vcfg, "spatial_merge_size", 2) if vcfg is not None else 2

POINTER_LAYERS = list(range(NUM_LAYERS - 12, NUM_LAYERS)) # 24..35
N_PTR_HEADS = len(POINTER_LAYERS) * NUM_HEADS              # 192
KV_REPEAT = NUM_HEADS // NUM_KV_HEADS                      # 8

def bootstrap_ci(arr, n_boot=5000, seed=42):
    a = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1) * 100.0
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]

def get_decoder_layers(model):
    for name, module in model.named_modules():
        if name.endswith("language_model.layers") and isinstance(module, nn.ModuleList) and len(module) == NUM_LAYERS:
            return module
    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) == NUM_LAYERS:
            if hasattr(module[0], "self_attn") and hasattr(module[0], "input_layernorm"):
                return module
    raise AttributeError("Cannot locate decoder layers!")

_captured_pos_emb = {}
def _pos_emb_pre_hook(module, args, kwargs):
    if "position_embeddings" in kwargs and kwargs["position_embeddings"] is not None:
        _captured_pos_emb["cos_sin"] = kwargs["position_embeddings"]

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

def fit_platt(c_list, h_list):
    eps = 1e-4
    xp = torch.tensor([math.log(min(1-eps, max(eps, float(c))) / (1.0 - min(1-eps, max(eps, float(c))))) for c in c_list], device=DEVICE)
    yp = torch.tensor([float(h) for h in h_list], device=DEVICE)
    pa = nn.Parameter(torch.tensor(1.0, device=DEVICE))
    pb = nn.Parameter(torch.tensor(0.0, device=DEVICE))
    po = torch.optim.LBFGS([pa, pb], lr=0.1, max_iter=50)
    def closure():
        po.zero_grad()
        loss = F.binary_cross_entropy_with_logits(pa * xp + pb, yp)
        loss.backward()
        return loss
    po.step(closure)
    return float(pa.item()), float(pb.item())

def apply_platt(c3, pa, pb):
    eps = 1e-4
    c = min(1.0 - eps, max(eps, float(c3)))
    return 1.0 / (1.0 + math.exp(-(pa * math.log(c / (1.0 - c)) + pb)))

def build_gaussian_soft_target(bbox_norm, H_grid, W_grid, sigma_patches=1.0, gauss_weight=0.25):
    x1, y1, x2, y2 = bbox_norm
    bx, by = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    ys = (torch.arange(H_grid, dtype=torch.float32) + 0.5) / H_grid
    xs = (torch.arange(W_grid, dtype=torch.float32) + 0.5) / W_grid
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    box_t = ((gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)).float().reshape(-1)
    if box_t.sum() == 0:
        cr = min(H_grid - 1, max(0, int(by * H_grid)))
        cc = min(W_grid - 1, max(0, int(bx * W_grid)))
        box_t[cr * W_grid + cc] = 1.0
    box_t = box_t / box_t.sum()
    dx = (gx - bx) * W_grid
    dy = (gy - by) * H_grid
    gauss_t = torch.exp(-0.5 * (dx * dx + dy * dy) / (sigma_patches ** 2)).reshape(-1)
    gauss_t = gauss_t / gauss_t.sum().clamp(min=1e-8)
    mixed = (1.0 - gauss_weight) * box_t + gauss_weight * gauss_t
    return mixed / mixed.sum()

def make_random_qk_banks(dec_layers, seed=999):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    banks = {}
    for l_idx in POINTER_LAYERS:
        qmod = dec_layers[l_idx].self_attn.q_proj
        kmod = dec_layers[l_idx].self_attn.k_proj
        wq = (qmod.base_layer.weight if hasattr(qmod, "base_layer") else qmod.weight).detach().float().cpu()
        wk = (kmod.base_layer.weight if hasattr(kmod, "base_layer") else kmod.weight).detach().float().cpu()
        rq = torch.randn(wq.shape, generator=gen)
        rk = torch.randn(wk.shape, generator=gen)
        nn.init.orthogonal_(rq)
        nn.init.orthogonal_(rk)
        rq = (rq * (wq.norm() / rq.norm())).to(device=DEVICE, dtype=DTYPE)
        rk = (rk * (wk.norm() / rk.norm())).to(device=DEVICE, dtype=DTYPE)
        banks[l_idx] = (rq, rk)
    return banks

# Load ScreenSpot-v2 & disjoint WaveUI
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
val_cal_80_ids = set(s["orig_idx"] for s in ss_shuf[300:380])
idx_1192 = [i for i in range(len(ss_all)) if i not in val_cal_80_ids]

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

train_data, wave_val_150 = [], []
seen_clean = 0
for row in load_dataset("agentsea/wave-ui-25k", split="train", streaming=True):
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
    if not (x2 > x1 + 1e-3 and y2 > y1 + 1e-3 and 0.0 <= x1 < 1.0 and 0.0 <= y1 < 1.0):
        continue
    item = {"image": img, "instruction": instr, "bbox_norm": [max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)]}
    if seen_clean < 1200:
        train_data.append(item)
    elif 2400 <= seen_clean < 2550:
        wave_val_150.append(item)
    seen_clean += 1
    if len(wave_val_150) >= 150:
        break

results = json.load(open(OUT_JSON)) if os.path.exists(OUT_JSON) else {"runs": {}}
def save_progress():
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

def run_exp(key, mode, seed, save_ckpt_path=None):
    global base_model
    if key in results["runs"]:
        print(f"Skipping already completed {key}...", flush=True)
        return
    print(f"\n[Stage 1C — {key}] mode={mode} | seed={seed} | 0 ScreenSpot-v2 exposure...", flush=True)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base_model.enable_input_require_grads()

    lora_c = LoraConfig(
        r=24, lora_alpha=48, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        layers_pattern="layers", layers_to_transform=POINTER_LAYERS, bias="none",
    )
    bb = get_peft_model(base_model, lora_c)
    hd = VisJevAttnPatchHeadV3(HIDDEN_SIZE, N_PTR_HEADS, proj_dim=256).to(DEVICE)
    dec = get_decoder_layers(bb)
    hk = dec[POINTER_LAYERS[0]].self_attn.register_forward_pre_hook(_pos_emb_pre_hook, with_kwargs=True)
    rbanks = make_random_qk_banks(dec, seed=999) if mode == "random_qk" else None

    def fwd_one(img, instruction, details=False):
        prompt = f"Locate the UI element: {instruction}, report the bbox coordinates in JSON format."
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
        inputs = processor(text=[processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)], images=[img], return_tensors="pt").to(DEVICE)
        g = inputs.image_grid_thw[0].cpu().tolist()
        Hg, Wg = g[1] // SPATIAL_MERGE, g[2] // SPATIAL_MERGE
        out = bb(**inputs, output_hidden_states=True, use_cache=False)
        img_mask = (inputs.input_ids[0] == IMAGE_TOKEN_ID)
        after_img = int(torch.where(img_mask)[0][-1].item()) + 1
        scale = 1.0 / math.sqrt(HEAD_DIM)
        cos, sin = _captured_pos_emb["cos_sin"]
        scores = []
        for l_idx in POINTER_LAYERS:
            layer = dec[l_idx]
            h_in = out.hidden_states[l_idx]
            qn_in = layer.input_layernorm(h_in[:, -1:, :])
            kn_in = layer.input_layernorm(h_in[:, img_mask, :])
            if mode == "random_qk":
                rq, rk = rbanks[l_idx]
                q = F.linear(qn_in[0], rq).view(NUM_HEADS, HEAD_DIM).float()
                k = F.linear(kn_in[0], rk).view(-1, NUM_KV_HEADS, HEAD_DIM).float().repeat_interleave(KV_REPEAT, dim=1)
            elif mode == "post_mrope":
                q_raw = layer.self_attn.q_proj(qn_in).view(1, 1, NUM_HEADS, HEAD_DIM).transpose(1, 2)
                k_raw = layer.self_attn.k_proj(kn_in).view(1, -1, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
                qr, _ = apply_rotary_pos_emb(q_raw, q_raw[:, :NUM_KV_HEADS], cos[..., -1:, :], sin[..., -1:, :])
                _, kr = apply_rotary_pos_emb(k_raw.repeat_interleave(KV_REPEAT, dim=1), k_raw, cos[..., img_mask, :], sin[..., img_mask, :])
                q = qr[0, :, 0, :].float()
                k = kr[0].transpose(0, 1).repeat_interleave(KV_REPEAT, dim=1).float()
            else:
                q = layer.self_attn.q_proj(qn_in[0]).view(NUM_HEADS, HEAD_DIM).float()
                k = layer.self_attn.k_proj(kn_in[0]).view(-1, NUM_KV_HEADS, HEAD_DIM).float().repeat_interleave(KV_REPEAT, dim=1)
            scores.append(torch.einsum("hd,nhd->hn", q, k) * scale)
        am = torch.cat(scores, dim=0)
        hl = out.hidden_states[-1][0]
        hv = hl[img_mask].float()
        hq = (0.5 * hl[-1] + 0.5 * hl[after_img:].mean(dim=0)).float()
        if details:
            lg, gw, plg, rlg = hd(am, hv, hq, Hg, Wg, return_details=True)
            return lg, Hg, Wg, gw, plg, rlg
        return hd(am, hv, hq, Hg, Wg), Hg, Wg

    l_params = [p for p in bb.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": l_params, "lr": 8e-5, "weight_decay": 0.01},
        {"params": hd.parameters(), "lr": 8e-4, "weight_decay": 0.01},
    ])
    t_steps = math.ceil(len(train_data) / 4)
    w_steps = max(10, int(0.08 * t_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / w_steps if s < w_steps else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - w_steps) / max(1, t_steps - w_steps)))
    )

    best_wv, best_st = -1.0, None
    bb.train(); hd.train(); opt.zero_grad()
    t0_tr = time.time()
    order = list(range(len(train_data)))
    random.shuffle(order)

    for step_i, i in enumerate(order):
        s = train_data[i]
        if random.random() < 0.20:
            j = (i + random.randint(1, len(train_data) - 1)) % len(train_data)
            lg, Hg, Wg = fwd_one(s["image"], train_data[j]["instruction"])
            loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([lg.shape[0] - 1], device=DEVICE))
        else:
            lg, Hg, Wg = fwd_one(s["image"], s["instruction"])
            st = build_gaussian_soft_target(s["bbox_norm"], Hg, Wg).to(DEVICE)
            tf = torch.cat([st, torch.zeros(1, device=DEVICE)])
            loss_kl = -(tf * F.log_softmax(lg, dim=-1)).sum()
            p_abs = F.softmax(lg, dim=-1)[-1]
            loss = loss_kl + 0.25 * (p_abs ** 2)
        (loss / 4.0).backward()
        if (step_i + 1) % 4 == 0 or (step_i + 1) == len(order):
            torch.nn.utils.clip_grad_norm_(list(hd.parameters()) + l_params, 1.0)
            opt.step(); sched.step(); opt.zero_grad()

        if (step_i + 1) % 400 == 0 or (step_i + 1) == len(order):
            bb.eval(); hd.eval()
            wh = 0
            with torch.no_grad():
                for ws in wave_val_150:
                    wlg, wH, wW = fwd_one(ws["image"], ws["instruction"])
                    wpx, wpy, _, _, _ = soft_argmax_3x3(F.softmax(wlg, dim=-1)[:-1], wH, wW)
                    x1, y1, x2, y2 = ws["bbox_norm"]
                    wh += int(x1 <= wpx <= x2 and y1 <= wpy <= y2)
            va = round(100.0 * wh / len(wave_val_150), 2)
            if va >= best_wv:
                best_wv = va
                best_st = {
                    "lora": {k: v.detach().cpu().clone() for k, v in bb.state_dict().items() if "lora_" in k},
                    "head": {k: v.detach().cpu().clone() for k, v in hd.state_dict().items()},
                }
            print(f"  [{key}] Step {step_i+1}/1200 | WaveUI-Val={va:.2f}% (Best={best_wv:.2f}%) | {(time.time()-t0_tr)/60:.1f} min", flush=True)
            bb.train(); hd.train()

    tr_min = round((time.time() - t0_tr) / 60.0, 1)
    bb.load_state_dict(best_st["lora"], strict=False)
    hd.load_state_dict(best_st["head"], strict=True)
    bb.eval(); hd.eval()

    sha = None
    if save_ckpt_path:
        torch.save(best_st, save_ckpt_path)
        sha = hashlib.sha256(open(save_ckpt_path, "rb").read()).hexdigest()

    wc, wh_l = [], []
    with torch.no_grad():
        for ws in wave_val_150:
            wlg, wH, wW = fwd_one(ws["image"], ws["instruction"])
            wpx, wpy, wc3, _, _ = soft_argmax_3x3(F.softmax(wlg, dim=-1)[:-1], wH, wW)
            x1, y1, x2, y2 = ws["bbox_norm"]
            wc.append(wc3); wh_l.append(int(x1 <= wpx <= x2 and y1 <= wpy <= y2))
    paw, pbw = fit_platt(wc, wh_l)

    disc_h, sp_h, ptr_h, res_h, cv85_h = [], [], [], [], []
    lw_sum = np.zeros(len(POINTER_LAYERS), dtype=np.float64)
    with torch.no_grad():
        for s in ss_all:
            lg, Hg, Wg, gw, plg, rlg = fwd_one(s["image"], s["instruction"], details=True)
            pr = F.softmax(lg, dim=-1)
            p_abs = float(pr[-1].item())
            px, py, c3, dx, dy = soft_argmax_3x3(pr[:-1], Hg, Wg)
            ppx, ppy, _, _, _ = soft_argmax_3x3(F.softmax(plg, dim=-1), Hg, Wg)
            rpx, rpy, _, _, _ = soft_argmax_3x3(F.softmax(rlg, dim=-1), Hg, Wg)
            x1, y1, x2, y2 = s["bbox_norm"]
            h_sp = int(x1 <= px <= x2 and y1 <= py <= y2)
            disc_h.append(int(x1 <= dx <= x2 and y1 <= dy <= y2))
            sp_h.append(h_sp)
            ptr_h.append(int(x1 <= ppx <= x2 and y1 <= ppy <= y2))
            res_h.append(int(x1 <= rpx <= x2 and y1 <= rpy <= y2))
            lw_sum += gw.cpu().numpy().reshape(len(POINTER_LAYERS), NUM_HEADS).sum(axis=1)

            c_hat = apply_platt(c3, paw, pbw)
            if mode != "random_qk" and c_hat < 0.85 and p_abs < 0.5:
                W, H = s["image"].size
                cw, ch = max(64, W // 2), max(64, H // 2)
                cx0 = int(max(0, min(W - cw, round(px * W - cw / 2))))
                cy0 = int(max(0, min(H - ch, round(py * H - ch / 2))))
                cimg = s["image"].crop((cx0, cy0, cx0 + cw, cy0 + ch))
                lg2, Hg2, Wg2 = fwd_one(cimg, s["instruction"])
                pr2 = F.softmax(lg2, dim=-1)
                cpx, cpy, c3_2, _, _ = soft_argmax_3x3(pr2[:-1], Hg2, Wg2)
                if c3_2 >= c3 and float(pr2[-1].item()) < 0.5:
                    gx, gy = (cx0 + cpx * cw) / float(W), (cy0 + cpy * ch) / float(H)
                    cv85_h.append(int(x1 <= gx <= x2 and y1 <= gy <= y2))
                else:
                    cv85_h.append(h_sp)
            else:
                cv85_h.append(h_sp)

    lw_mean = (lw_sum / len(ss_all)).tolist()
    peak_idx = int(np.argmax(lw_mean))
    peak_layer = POINTER_LAYERS[peak_idx]
    results["runs"][key] = {
        "mode": mode,
        "seed": seed,
        "train_minutes": tr_min,
        "ckpt_sha256": sha,
        "waveui_val_best_sp": best_wv,
        "platt_waveui": {"a": round(paw, 4), "b": round(pbw, 4)},
        "full1272_discrete": round(100.0 * np.mean(disc_h), 2),
        "full1272_ptr_only": round(100.0 * np.mean(ptr_h), 2),
        "full1272_res_only": round(100.0 * np.mean(res_h), 2),
        "full1272_sp": round(100.0 * np.mean(sp_h), 2),
        "full1272_sp_ci95": bootstrap_ci(sp_h),
        "full1272_text_sp": round(100.0 * np.mean([sp_h[i] for i, s in enumerate(ss_all) if s["data_type"] == "text"]), 2),
        "full1272_icon_sp": round(100.0 * np.mean([sp_h[i] for i, s in enumerate(ss_all) if s["data_type"] == "icon"]), 2),
        "full1272_cv85": round(100.0 * np.mean(cv85_h), 2),
        "full1272_cv85_ci95": bootstrap_ci(cv85_h),
        "heldout1192_sp": round(100.0 * np.mean([sp_h[i] for i in idx_1192]), 2),
        "heldout1192_cv85": round(100.0 * np.mean([cv85_h[i] for i in idx_1192]), 2),
        "layer_weights_24_to_35": [round(float(x), 4) for x in lw_mean],
        "peak_layer": peak_layer,
        "peak_layer_depth_pct": round(100.0 * (peak_layer + 1) / NUM_LAYERS, 1),
        "peak_layer_mass": round(float(lw_mean[peak_idx]), 4),
    }
    save_progress()
    print(f"  [{key} DONE] Full-1272 SP={results['runs'][key]['full1272_sp']:.2f}% | CV85={results['runs'][key]['full1272_cv85']:.2f}% | Ptr={results['runs'][key]['full1272_ptr_only']:.2f}% | Peak=L{peak_layer} ({results['runs'][key]['peak_layer_mass']*100:.1f}%)", flush=True)

    hk.remove()
    base_model = bb.unload()
    del bb, hd, best_st
    torch.cuda.empty_cache(); gc.collect()

if BATCH_ARG in ("all", "batch1", "pre_rope_seed108"):
    run_exp("pre_rope_seed108", "pre_rope", 108, save_ckpt_path=ZEROEXP_CKPT_OUT)
if BATCH_ARG in ("all", "batch1", "post_mrope_trained_seed108"):
    run_exp("post_mrope_trained_seed108", "post_mrope", 108)
if BATCH_ARG in ("all", "batch2", "random_qk_trained_seed108"):
    run_exp("random_qk_trained_seed108", "random_qk", 108)
if BATCH_ARG in ("all", "batch2", "pre_rope_seed2027"):
    run_exp("pre_rope_seed2027", "pre_rope", 2027)
if BATCH_ARG in ("all", "batch3", "pre_rope_seed3407"):
    run_exp("pre_rope_seed3407", "pre_rope", 3407)

if all(k in results["runs"] for k in ["pre_rope_seed108", "pre_rope_seed2027", "pre_rope_seed3407"]):
    s_runs = [results["runs"][k] for k in ["pre_rope_seed108", "pre_rope_seed2027", "pre_rope_seed3407"]]
    sp_v = [r["full1272_sp"] for r in s_runs]
    cv_v = [r["full1272_cv85"] for r in s_runs]
    l27_v = [r["layer_weights_24_to_35"][3] for r in s_runs]
    results["multi_seed_3x_summary"] = {
        "seeds": [108, 2027, 3407],
        "full1272_sp_mean_std": [round(float(np.mean(sp_v)), 2), round(float(np.std(sp_v, ddof=1)), 2)],
        "full1272_cv85_mean_std": [round(float(np.mean(cv_v)), 2), round(float(np.std(cv_v, ddof=1)), 2)],
        "layer27_mass_mean_std": [round(float(np.mean(l27_v)), 4), round(float(np.std(l27_v, ddof=1)), 4)],
    }
    save_progress()

print(f"\n[Stage 1C ({BATCH_ARG}) COMPLETE]", flush=True)
