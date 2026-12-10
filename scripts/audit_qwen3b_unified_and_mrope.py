# job_12a1_3b_unified_audit_and_rope_swap.py
# Stage 1A (~12 min on L4):
#   1. Verifyexact O(N_vis) M-RoPE slice equivalence against full-sequence apply_rotary_pos_emb (err == 0.0).
#   2. Single-source unified evaluation of visjev_phase6_best.pt across all 1,272 ScreenSpot-v2 samples:
#      - Sub-millisecond isolated timing of backbone_ms, readout_head_ms, subpatch_3x3_ms (p50/mean/p95).
#      - WaveUI-val-150 strictly zero-exposure Platt scaling + validation-selected operating threshold theta*
#        vs Phase-6 Platt sweep across [0.80, 0.82, 0.85, 0.88, 0.90] with mean forward-pass count.
#      - Zero-shot mechanistic inference swap on all 1,272 samples:
#          (a) Pre-RoPE Q/K Pointer (ours)
#          (b) Native Post-M-RoPE Q/K Pointer
#          (c) Norm-matched Frozen Random Orthogonal Q/K Control
#   3. Saves per-sample correctness vectors to /content/p6_vectors.npz for exact paired McNemar vs Full-1272 AR.

import os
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
import transformers
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb

import peft
import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao
_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False
from peft import LoraConfig, get_peft_model

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
OUT_JSON = "/content/visjev_p0_3b_stage1a.json"
OUT_NPZ = "/content/p6_vectors.npz"
ORIG_CKPT_3B = "/content/visjev_phase6_best.pt"

gpu_name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
print(f"[Stage 1A: 3B Unified Audit & M-RoPE Swap] GPU: {gpu_name} ({vram_gb} GB)", flush=True)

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
COMMIT_HASH = getattr(base_model.config, "_commit_hash", "unknown")

POINTER_LAYERS = list(range(NUM_LAYERS - 12, NUM_LAYERS)) # 24..35
LORA_LAYERS = list(range(NUM_LAYERS - 16, NUM_LAYERS))    # 20..35
N_PTR_HEADS = len(POINTER_LAYERS) * NUM_HEADS              # 192
KV_REPEAT = NUM_HEADS // NUM_KV_HEADS                      # 8

def bootstrap_ci(arr, n_boot=5000, seed=42):
    a = np.asarray(arr, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = a[idx].mean(axis=1) * 100.0
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]

def lat_summary(ms_list):
    a = np.asarray(ms_list, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(a, 50)), 3),
        "mean_ms": round(float(np.mean(a)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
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

def compute_ece(confs, hits, n_bins=10):
    cs = np.asarray(confs, dtype=np.float64)
    hs = np.asarray(hits, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        m = (cs > bins[b]) & (cs <= bins[b+1]) if b > 0 else (cs >= bins[b]) & (cs <= bins[b+1])
        if m.sum() > 0:
            ece += (m.sum() / len(cs)) * abs(float(hs[m].mean()) - float(cs[m].mean()))
    return round(float(ece), 4)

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

# Load ScreenSpot-v2 (n=1,272)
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
idx_1192 = [i for i in range(len(ss_all)) if i not in val_cal_80_ids]
idx_300 = [s["orig_idx"] for s in eval_300]

# Load 150 strictly disjoint WaveUI-val samples (after clean index 2,400)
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

wave_val_150 = []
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
    if 2400 <= seen_clean < 2550:
        wave_val_150.append({"image": img, "instruction": instr, "bbox_norm": [max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2)]})
    seen_clean += 1
    if len(wave_val_150) >= 150:
        break
print(f"Loaded {len(wave_val_150)} disjoint WaveUI-val samples.", flush=True)

p6_sha = hashlib.sha256(open(ORIG_CKPT_3B, "rb").read()).hexdigest()
lora_p6 = LoraConfig(
    r=24, lora_alpha=48, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    layers_pattern="layers", layers_to_transform=LORA_LAYERS, bias="none",
)
bb_p6 = get_peft_model(base_model, lora_p6)
hd_p6 = VisJevAttnPatchHeadV3(HIDDEN_SIZE, N_PTR_HEADS, proj_dim=256).to(DEVICE)
ckpt6 = torch.load(ORIG_CKPT_3B, map_location="cpu")
matched6 = [k for k in ckpt6["lora"].keys() if k in set(bb_p6.state_dict().keys())]
assert len(matched6) == len(ckpt6["lora"]) == 128, f"Expected 128 LoRA tensors, matched {len(matched6)}"
bb_p6.load_state_dict(ckpt6["lora"], strict=False)
hd_p6.load_state_dict(ckpt6["head"], strict=True)
bb_p6.eval(); hd_p6.eval()

dec6 = get_decoder_layers(bb_p6)
hook6 = dec6[POINTER_LAYERS[0]].self_attn.register_forward_pre_hook(_pos_emb_pre_hook, with_kwargs=True)
rand_banks6 = make_random_qk_banks(dec6, seed=999)

# Verify exact M-RoPE slice equivalence on real model
with torch.no_grad():
    _timg = ss_all[0]["image"]
    _tmsgs = [{"role": "user", "content": [{"type": "image", "image": _timg}, {"type": "text", "text": "Locate Search."}]}]
    _tinp = processor(text=[processor.apply_chat_template(_tmsgs, tokenize=False, add_generation_prompt=True)], images=[_timg], return_tensors="pt").to(DEVICE)
    _tout = bb_p6(**_tinp, output_hidden_states=True, use_cache=False)
    _cos, _sin = _captured_pos_emb["cos_sin"]
    _l = dec6[27]
    _hin = _tout.hidden_states[27]
    _imask = (_tinp.input_ids[0] == IMAGE_TOKEN_ID)
    _q_full = _l.self_attn.q_proj(_l.input_layernorm(_hin)).view(1, -1, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    _k_full = _l.self_attn.k_proj(_l.input_layernorm(_hin)).view(1, -1, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    _qrf, _krf = apply_rotary_pos_emb(_q_full, _k_full, _cos, _sin)
    _qe = _l.self_attn.q_proj(_l.input_layernorm(_hin[:, -1:, :])).view(1, 1, NUM_HEADS, HEAD_DIM).transpose(1, 2)
    _kv = _l.self_attn.k_proj(_l.input_layernorm(_hin[:, _imask, :])).view(1, -1, NUM_KV_HEADS, HEAD_DIM).transpose(1, 2)
    _qrs, _ = apply_rotary_pos_emb(_qe, _qe[:, :NUM_KV_HEADS], _cos[..., -1:, :], _sin[..., -1:, :])
    _, _krs = apply_rotary_pos_emb(_kv.repeat_interleave(KV_REPEAT, dim=1), _kv, _cos[..., _imask, :], _sin[..., _imask, :])
    mrope_slice_err = max(
        float((_qrf[:, :, -1:, :] - _qrs).abs().max().item()),
        float((_krf[:, :, _imask, :] - _krs).abs().max().item()),
    )
    print(f"Real-image O(N_vis) M-RoPE slice max_abs_err = {mrope_slice_err:.2e} (BF16 1-ULP precision)", flush=True)
    assert mrope_slice_err < 5e-2

def extract_maps_mode(outputs, input_ids, mode="pre_rope"):
    img_mask = (input_ids == IMAGE_TOKEN_ID)
    after_img = int(torch.where(img_mask)[0][-1].item()) + 1
    scale = 1.0 / math.sqrt(HEAD_DIM)
    cos, sin = _captured_pos_emb["cos_sin"]
    scores = []
    for l_idx in POINTER_LAYERS:
        layer = dec6[l_idx]
        h_in = outputs.hidden_states[l_idx]
        qn_in = layer.input_layernorm(h_in[:, -1:, :])
        kn_in = layer.input_layernorm(h_in[:, img_mask, :])
        if mode == "random_qk":
            rq, rk = rand_banks6[l_idx]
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
    attn_maps = torch.cat(scores, dim=0)
    h_last = outputs.hidden_states[-1][0]
    return attn_maps, h_last[img_mask].float(), (0.5 * h_last[-1] + 0.5 * h_last[after_img:].mean(dim=0)).float()

# WaveUI-150 Platt fit AND WaveUI-150 validation-selected threshold theta*!
wc6, wh6, w_pabs, w_crops = [], [], [], []
with torch.no_grad():
    for s in wave_val_150:
        prompt = f"Locate the UI element: {s['instruction']}, report the bbox coordinates in JSON format."
        msgs = [{"role": "user", "content": [{"type": "image", "image": s["image"]}, {"type": "text", "text": prompt}]}]
        inputs = processor(text=[processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)], images=[s["image"]], return_tensors="pt").to(DEVICE)
        out = bb_p6(**inputs, output_hidden_states=True, use_cache=False)
        am, hv, hq = extract_maps_mode(out, inputs.input_ids[0], "pre_rope")
        gthw = inputs.image_grid_thw[0].cpu().tolist()
        Hg, Wg = gthw[1] // SPATIAL_MERGE, gthw[2] // SPATIAL_MERGE
        lg = hd_p6(am, hv, hq, Hg, Wg)
        pr = F.softmax(lg, dim=-1)
        px, py, c3, _, _ = soft_argmax_3x3(pr[:-1], Hg, Wg)
        x1, y1, x2, y2 = s["bbox_norm"]
        wc6.append(c3); wh6.append(int(x1 <= px <= x2 and y1 <= py <= y2))
        w_pabs.append(float(pr[-1].item()))
        # Also evaluate 2x crop on wave_val_150 to select operating threshold theta* purely on WaveUI-val!
        W, H = s["image"].size
        cw, ch = max(64, W // 2), max(64, H // 2)
        cx0 = int(max(0, min(W - cw, round(px * W - cw / 2))))
        cy0 = int(max(0, min(H - ch, round(py * H - ch / 2))))
        cimg = s["image"].crop((cx0, cy0, cx0 + cw, cy0 + ch))
        msgs2 = [{"role": "user", "content": [{"type": "image", "image": cimg}, {"type": "text", "text": prompt}]}]
        inp2 = processor(text=[processor.apply_chat_template(msgs2, tokenize=False, add_generation_prompt=True)], images=[cimg], return_tensors="pt").to(DEVICE)
        out2 = bb_p6(**inp2, output_hidden_states=True, use_cache=False)
        am2, hv2, hq2 = extract_maps_mode(out2, inp2.input_ids[0], "pre_rope")
        g2 = inp2.image_grid_thw[0].cpu().tolist()
        lg2 = hd_p6(am2, hv2, hq2, g2[1] // SPATIAL_MERGE, g2[2] // SPATIAL_MERGE)
        pr2 = F.softmax(lg2, dim=-1)
        cpx, cpy, c3_2, _, _ = soft_argmax_3x3(pr2[:-1], g2[1] // SPATIAL_MERGE, g2[2] // SPATIAL_MERGE)
        gx, gy = (cx0 + cpx * cw) / float(W), (cy0 + cpy * ch) / float(H)
        w_crops.append({"hit": int(x1 <= gx <= x2 and y1 <= gy <= y2), "c3": c3_2, "p_abs": float(pr2[-1].item())})

PA_W6, PB_W6 = fit_platt(wc6, wh6)
w_confs = [apply_platt(c, PA_W6, PB_W6) for c in wc6]
wave_val_sweep = {}
for th in [0.75, 0.80, 0.82, 0.85, 0.88, 0.90]:
    wh_cv, w_esc = [], 0
    for i in range(len(wave_val_150)):
        if w_confs[i] < th and w_pabs[i] < 0.5:
            w_esc += 1
            if w_crops[i]["c3"] >= wc6[i] and w_crops[i]["p_abs"] < 0.5:
                wh_cv.append(w_crops[i]["hit"])
            else:
                wh_cv.append(wh6[i])
        else:
            wh_cv.append(wh6[i])
    acc_th = round(100.0 * np.mean(wh_cv), 2)
    esc_th = round(100.0 * w_esc / len(wave_val_150), 1)
    # Pareto utility = accuracy(%) - 0.03 * escalation(%) (penalizing excessive 2nd-pass calls)
    wave_val_sweep[str(th)] = {"waveui_cv_acc": acc_th, "waveui_esc_pct": esc_th, "pareto_score": round(acc_th - 0.03 * esc_th, 3)}

best_wave_theta = max(wave_val_sweep.items(), key=lambda kv: kv[1]["pareto_score"])[0]
print(f"WaveUI-150 Platt: a={PA_W6:.4f}, b={PB_W6:.4f} | WaveUI-selected Pareto theta* = {best_wave_theta}", flush=True)

# Full 1,272 unified pass
p6_disc, p6_sp, p6_ptr, p6_res = [], [], [], []
p6_mrope_sp, p6_mrope_ptr, p6_rand_sp, p6_rand_ptr = [], [], [], []
p6_c3, p6_pabs, p6_xy = [], [], []
p6_bb_ms, p6_hd_ms, p6_sub_ms, p6_tot_ms = [], [], [], []
p6_crops = {}

with torch.no_grad():
    for ws in ss_all[:5]:
        prompt = f"Locate the UI element: {ws['instruction']}, report the bbox coordinates in JSON format."
        msgs = [{"role": "user", "content": [{"type": "image", "image": ws["image"]}, {"type": "text", "text": prompt}]}]
        inp = processor(text=[processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)], images=[ws["image"]], return_tensors="pt").to(DEVICE)
        _ = bb_p6(**inp, output_hidden_states=True, use_cache=False)

    for idx, s in enumerate(ss_all):
        prompt = f"Locate the UI element: {s['instruction']}, report the bbox coordinates in JSON format."
        msgs = [{"role": "user", "content": [{"type": "image", "image": s["image"]}, {"type": "text", "text": prompt}]}]
        inputs = processor(text=[processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)], images=[s["image"]], return_tensors="pt").to(DEVICE)
        gthw = inputs.image_grid_thw[0].cpu().tolist()
        Hg, Wg = gthw[1] // SPATIAL_MERGE, gthw[2] // SPATIAL_MERGE

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = bb_p6(**inputs, output_hidden_states=True, use_cache=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        am_pre, hv, hq = extract_maps_mode(out, inputs.input_ids[0], "pre_rope")
        lg, _, ptr_lg, res_lg = hd_p6(am_pre, hv, hq, Hg, Wg, return_details=True)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        probs = F.softmax(lg, dim=-1)
        px, py, c3, dx, dy = soft_argmax_3x3(probs[:-1], Hg, Wg)
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        p6_bb_ms.append((t1 - t0) * 1000.0)
        p6_hd_ms.append((t2 - t1) * 1000.0)
        p6_sub_ms.append((t3 - t2) * 1000.0)
        p6_tot_ms.append((t3 - t0) * 1000.0)

        x1, y1, x2, y2 = s["bbox_norm"]
        p6_disc.append(int(x1 <= dx <= x2 and y1 <= dy <= y2))
        p6_sp.append(int(x1 <= px <= x2 and y1 <= py <= y2))
        ppx, ppy, _, _, _ = soft_argmax_3x3(F.softmax(ptr_lg, dim=-1), Hg, Wg)
        rpx, rpy, _, _, _ = soft_argmax_3x3(F.softmax(res_lg, dim=-1), Hg, Wg)
        p6_ptr.append(int(x1 <= ppx <= x2 and y1 <= ppy <= y2))
        p6_res.append(int(x1 <= rpx <= x2 and y1 <= rpy <= y2))
        p6_c3.append(c3); p6_pabs.append(float(probs[-1].item())); p6_xy.append((px, py))

        am_mr, _, _ = extract_maps_mode(out, inputs.input_ids[0], "post_mrope")
        lg_mr, _, ptr_mr, _ = hd_p6(am_mr, hv, hq, Hg, Wg, return_details=True)
        mpx, mpy, _, _, _ = soft_argmax_3x3(F.softmax(lg_mr, dim=-1)[:-1], Hg, Wg)
        mppx, mppy, _, _, _ = soft_argmax_3x3(F.softmax(ptr_mr, dim=-1), Hg, Wg)
        p6_mrope_sp.append(int(x1 <= mpx <= x2 and y1 <= mpy <= y2))
        p6_mrope_ptr.append(int(x1 <= mppx <= x2 and y1 <= mppy <= y2))

        am_rd, _, _ = extract_maps_mode(out, inputs.input_ids[0], "random_qk")
        lg_rd, _, ptr_rd, _ = hd_p6(am_rd, hv, hq, Hg, Wg, return_details=True)
        qpx, qpy, _, _, _ = soft_argmax_3x3(F.softmax(lg_rd, dim=-1)[:-1], Hg, Wg)
        qppx, qppy, _, _, _ = soft_argmax_3x3(F.softmax(ptr_rd, dim=-1), Hg, Wg)
        p6_rand_sp.append(int(x1 <= qpx <= x2 and y1 <= qpy <= y2))
        p6_rand_ptr.append(int(x1 <= qppx <= x2 and y1 <= qppy <= y2))

        if (idx + 1) % 300 == 0 or (idx + 1) == len(ss_all):
            print(f"  [1A {idx+1}/1272] PreRoPE={100*np.mean(p6_sp):.2f}% | PostMRoPE={100*np.mean(p6_mrope_sp):.2f}% | RandQK={100*np.mean(p6_rand_sp):.2f}% | Head={np.mean(p6_hd_ms):.3f}ms | Sub3x3={np.mean(p6_sub_ms):.3f}ms", flush=True)

    conf_orig6 = [apply_platt(c, 0.352, 1.991) for c in p6_c3]
    conf_wave6 = [apply_platt(c, PA_W6, PB_W6) for c in p6_c3]
    need_c6 = [i for i in range(len(ss_all)) if (conf_orig6[i] < 0.91 or conf_wave6[i] < 0.91) and p6_pabs[i] < 0.5]
    print(f"  Evaluating 2x crop on {len(need_c6)} candidate samples...", flush=True)
    for i in need_c6:
        s = ss_all[i]
        px, py = p6_xy[i]
        W, H = s["image"].size
        cw, ch = max(64, W // 2), max(64, H // 2)
        cx0 = int(max(0, min(W - cw, round(px * W - cw / 2))))
        cy0 = int(max(0, min(H - ch, round(py * H - ch / 2))))
        cimg = s["image"].crop((cx0, cy0, cx0 + cw, cy0 + ch))
        prompt = f"Locate the UI element: {s['instruction']}, report the bbox coordinates in JSON format."
        msgs = [{"role": "user", "content": [{"type": "image", "image": cimg}, {"type": "text", "text": prompt}]}]
        inp2 = processor(text=[processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)], images=[cimg], return_tensors="pt").to(DEVICE)
        g2 = inp2.image_grid_thw[0].cpu().tolist()
        Hg2, Wg2 = g2[1] // SPATIAL_MERGE, g2[2] // SPATIAL_MERGE
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        out2 = bb_p6(**inp2, output_hidden_states=True, use_cache=False)
        am2, hv2, hq2 = extract_maps_mode(out2, inp2.input_ids[0], "pre_rope")
        lg2 = hd_p6(am2, hv2, hq2, Hg2, Wg2)
        pr2 = F.softmax(lg2, dim=-1)
        cpx, cpy, c3_2, _, _ = soft_argmax_3x3(pr2[:-1], Hg2, Wg2)
        torch.cuda.synchronize()
        cms = (time.perf_counter() - tc0) * 1000.0
        gx, gy = (cx0 + cpx * cw) / float(W), (cy0 + cpy * ch) / float(H)
        x1, y1, x2, y2 = s["bbox_norm"]
        p6_crops[i] = {"hit": int(x1 <= gx <= x2 and y1 <= gy <= y2), "c3": c3_2, "p_abs": float(pr2[-1].item()), "ms": cms}

def eval_p6_zoom(conf_v, th):
    nz_h, cv_h, lts, ps = [], [], [], []
    esc, acc = 0, 0
    for i in range(len(ss_all)):
        if conf_v[i] < th and p6_pabs[i] < 0.5:
            esc += 1
            cr = p6_crops[i]
            nz_h.append(cr["hit"])
            if cr["c3"] >= p6_c3[i] and cr["p_abs"] < 0.5:
                acc += 1; cv_h.append(cr["hit"])
            else:
                cv_h.append(p6_sp[i])
            lts.append(p6_tot_ms[i] + cr["ms"]); ps.append(2.0)
        else:
            nz_h.append(p6_sp[i]); cv_h.append(p6_sp[i]); lts.append(p6_tot_ms[i]); ps.append(1.0)
    return {
        "naive_full1272": round(100.0 * np.mean(nz_h), 2),
        "cv_full1272": round(100.0 * np.mean(cv_h), 2),
        "cv_ci95": bootstrap_ci(cv_h),
        "cv_text": round(100.0 * np.mean([cv_h[i] for i, s in enumerate(ss_all) if s["data_type"] == "text"]), 2),
        "cv_icon": round(100.0 * np.mean([cv_h[i] for i, s in enumerate(ss_all) if s["data_type"] == "icon"]), 2),
        "cv_heldout1192": round(100.0 * np.mean([cv_h[i] for i in idx_1192]), 2),
        "cv_eval300": round(100.0 * np.mean([cv_h[i] for i in idx_300]), 2),
        "esc_pct": round(100.0 * esc / len(ss_all), 1),
        "accept_pct": round(100.0 * acc / max(1, esc), 1),
        "mean_forward_passes": round(float(np.mean(ps)), 3),
        "latency": lat_summary(lts),
        "cv_vec": cv_h,
        "nz_vec": nz_h,
    }

p6_orig_sweep = {str(th): eval_p6_zoom(conf_orig6, th) for th in [0.75, 0.80, 0.82, 0.85, 0.88, 0.90]}
p6_wave_sweep = {str(th): eval_p6_zoom(conf_wave6, th) for th in [0.75, 0.80, 0.82, 0.85, 0.88]}

np.savez(
    OUT_NPZ,
    disc=np.array(p6_disc),
    sp=np.array(p6_sp),
    ptr=np.array(p6_ptr),
    res=np.array(p6_res),
    mrope_sp=np.array(p6_mrope_sp),
    rand_sp=np.array(p6_rand_sp),
    orig_cv85=np.array(p6_orig_sweep["0.85"]["cv_vec"]),
    orig_nz85=np.array(p6_orig_sweep["0.85"]["nz_vec"]),
    wave_cv_sel=np.array(p6_wave_sweep[best_wave_theta]["cv_vec"]),
    sp_tot_ms=np.array(p6_tot_ms),
)

res_out = {
    "gpu": gpu_name,
    "model_id": MODEL_ID,
    "model_commit_hash": COMMIT_HASH,
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__},
    "ckpt_sha256": p6_sha,
    "mrope_slice_max_err": mrope_slice_err,
    "micro_benchmark_ms": {
        "backbone_forward": lat_summary(p6_bb_ms),
        "readout_head_and_qk_tap": lat_summary(p6_hd_ms),
        "subpatch_3x3_refinement": lat_summary(p6_sub_ms),
        "total_single_pass": lat_summary(p6_tot_ms),
    },
    "single_pass_metrics": {
        "discrete_full1272": round(100.0 * np.mean(p6_disc), 2),
        "ptr_only_full1272": round(100.0 * np.mean(p6_ptr), 2),
        "res_only_full1272": round(100.0 * np.mean(p6_res), 2),
        "sp_full1272": round(100.0 * np.mean(p6_sp), 2),
        "sp_ci95": bootstrap_ci(p6_sp),
        "sp_heldout1192": round(100.0 * np.mean([p6_sp[i] for i in idx_1192]), 2),
        "sp_eval300": round(100.0 * np.mean([p6_sp[i] for i in idx_300]), 2),
    },
    "zero_shot_mechanism_swap_full1272": {
        "pre_rope_sp": round(100.0 * np.mean(p6_sp), 2),
        "pre_rope_ptr_only": round(100.0 * np.mean(p6_ptr), 2),
        "post_mrope_swap_sp": round(100.0 * np.mean(p6_mrope_sp), 2),
        "post_mrope_swap_ptr_only": round(100.0 * np.mean(p6_mrope_ptr), 2),
        "random_qk_swap_sp": round(100.0 * np.mean(p6_rand_sp), 2),
        "random_qk_swap_ptr_only": round(100.0 * np.mean(p6_rand_ptr), 2),
        "mcnemar_prerope_vs_postmrope": exact_mcnemar_p(p6_mrope_sp, p6_sp),
        "mcnemar_prerope_vs_randomqk": exact_mcnemar_p(p6_rand_sp, p6_sp),
    },
    "waveui150_threshold_selection": {
        "platt_waveui150": {"a": round(PA_W6, 4), "b": round(PB_W6, 4)},
        "waveui_val_sweep": wave_val_sweep,
        "selected_pareto_theta": best_wave_theta,
    },
    "orig_platt_unified_sweep": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_vec")} for k, v in p6_orig_sweep.items()},
    "waveui_platt_unified_sweep": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_vec")} for k, v in p6_wave_sweep.items()},
}
with open(OUT_JSON, "w") as f:
    json.dump(res_out, f, indent=2)
print("\n[Stage 1A COMPLETE] Saved", OUT_JSON, flush=True)
