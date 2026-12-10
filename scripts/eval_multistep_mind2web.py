# job_11b_multistep_mind2web.py
# Exp 11B: Multi-Step GUI Trajectory Grounding & Intra-Trajectory Pre-Transition Safety (Multimodal-Mind2Web test_task)
# Compares:
#   1. Official Qwen2.5-VL-3B-Instruct (Standard AR)
#   2. Official Qwen2.5-VL-3B-Instruct (Abstention-Prompted AR: instructed to output ABSTAIN if element absent)
#   3. VisJev-AttnPatch-3B (Single-Pass, 0 decoded tokens)
#   4. VisJev-AttnPatch-3B (+CV-Zoom, theta=0.85, 0 decoded tokens)
# Metrics:
#   - Step-level grounding accuracy (%) + 95% CI + McNemar p-value
#   - Multi-step trajectory completion ratio & full-trajectory success rate (%)
#   - Mean/median step latency (ms) and mean total grounding latency per trajectory (seconds)
#   - Intra-Trajectory Pre-Transition Safety: DOM-verified absent future-step targets on earlier screens of the SAME task trajectory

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
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao
_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False
from peft import LoraConfig, get_peft_model

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

DEVICE = "cuda"
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
CKPT_PATH = "/content/visjev_phase6_best.pt"
OUT_JSON = "/content/visjev_exp11b_multistep.json"

gpu_name = torch.cuda.get_device_name(0)
print(f"[Exp 11B: Multi-Step Mind2Web & Pre-Transition Safety] GPU: {gpu_name}", flush=True)

# 1. Stream and build clean multi-step trajectories from osunlp/Multimodal-Mind2Web (test_task)
print("Streaming osunlp/Multimodal-Mind2Web (test_task) trajectories...", flush=True)
ds = load_dataset("osunlp/Multimodal-Mind2Web", split="test_task", streaming=True)

def parse_action_repr(act_repr, confirmed_task):
    # Format: "[role]  name -> OP" or "[role]  name -> TYPE: val"
    m = re.match(r"\[([^\]]+)\]\s*(.*?)\s*->\s*(.+)", str(act_repr).strip())
    task_short = str(confirmed_task).strip().replace("\n", " ")[:90]
    if m:
        role = m.group(1).strip()
        name = re.sub(r"\s+", " ", m.group(2)).strip()
        op = m.group(3).strip()
        if len(name) >= 1:
            instr = f"{role} '{name}' ({op}) for task: {task_short}"
        else:
            instr = f"{role} input field ({op}) for task: {task_short}"
        return instr, role, name, op
    return f"{str(act_repr).strip()} for task: {task_short}", "element", "", "CLICK"

raw_trajs = {}
MAX_TRAJS = 42
for row in ds:
    aid = str(row["annotation_id"])
    if aid not in raw_trajs and len(raw_trajs) >= MAX_TRAJS + 12:
        # Finish collecting remaining steps of already-started trajectories if contiguous, else stop soon
        break
    img = row.get("screenshot")
    if not isinstance(img, Image.Image):
        continue
    img = img.convert("RGB")
    W, H = img.size
    if W < 200 or H < 200:
        continue

    pos_raw = row.get("pos_candidates", [])
    bboxes_px = []
    node_ids = []
    for p in pos_raw:
        d = json.loads(p) if isinstance(p, str) else p
        attr = json.loads(d["attributes"]) if isinstance(d.get("attributes"), str) else d.get("attributes", {})
        if "backend_node_id" in attr:
            node_ids.append(str(attr["backend_node_id"]))
        if "bounding_box_rect" in attr:
            vals = [float(x) for x in str(attr["bounding_box_rect"]).split(",")]
            if len(vals) == 4 and vals[2] >= 2.0 and vals[3] >= 2.0:
                bx, by, bw, bh = vals
                if 0.0 <= bx < W and 0.0 <= by < H:
                    bboxes_px.append([bx, by, min(float(W), bx + bw), min(float(H), by + bh)])
    if not bboxes_px:
        continue

    # Realistic 1280x1080 quantized browser scroll viewport (800px page-scroll steps, never centered on target)
    H_vp = min(H, 1080)
    bx0, by0, bx1, by1 = bboxes_px[0]
    bcy = 0.5 * (by0 + by1)
    if by1 <= 1040:
        y_top = 0
    else:
        y_top = max(0, min(H - H_vp, (int(by0 // 800)) * 800))
        if not (y_top <= bcy <= y_top + H_vp):
            y_top = max(0, min(H - H_vp, int(bcy - 540)))

    vp_img = img.crop((0, int(y_top), W, int(y_top + H_vp)))
    vp_bboxes_norm = []
    for (x1, y1, x2, y2) in bboxes_px:
        ny1 = (y1 - y_top) / float(H_vp)
        ny2 = (y2 - y_top) / float(H_vp)
        nx1 = x1 / float(W)
        nx2 = x2 / float(W)
        if ny2 > 0.0 and ny1 < 1.0 and nx2 > 0.0 and nx1 < 1.0:
            vp_bboxes_norm.append([max(0.0, nx1), max(0.0, ny1), min(1.0, nx2), min(1.0, ny2)])
    if not vp_bboxes_norm:
        continue

    instr, role, elem_name, op = parse_action_repr(row.get("target_action_reprs", ""), row.get("confirmed_task", ""))
    cleaned_html = str(row.get("cleaned_html", ""))

    raw_trajs.setdefault(aid, []).append({
        "step_idx": int(row.get("target_action_index", 0)),
        "vp_img": vp_img,
        "vp_bboxes_norm": vp_bboxes_norm,
        "instruction": instr,
        "elem_name": elem_name,
        "role": role,
        "node_ids": node_ids,
        "cleaned_html_low": cleaned_html.lower(),
        "domain": str(row.get("domain", "Web")),
        "website": str(row.get("website", "unknown")),
    })

# Filter trajectories with >= 3 valid steps, take up to 40 trajectories
trajectories = []
for aid, steps in raw_trajs.items():
    steps_sorted = sorted(steps, key=lambda x: x["step_idx"])
    if len(steps_sorted) >= 3:
        trajectories.append({"annotation_id": aid, "steps": steps_sorted})
    if len(trajectories) >= 40:
        break

total_steps = sum(len(t["steps"]) for t in trajectories)
print(f"Constructed {len(trajectories)} multi-step trajectories totaling {total_steps} grounded GUI steps.", flush=True)

# Construct DOM-verified Intra-Trajectory Pre-Transition (Unready Screen) Safety Pairs!
# Pair an earlier step t0's viewport screenshot with a later step t's instruction in the SAME trajectory
# where step t's target element name (>= 4 chars) and backend_node_id are strictly ABSENT from step t0's DOM!
pre_transition_pairs = []
for t_obj in trajectories:
    steps = t_obj["steps"]
    for idx_later in range(1, len(steps)):
        st_later = steps[idx_later]
        ename = st_later["elem_name"].strip().lower()
        if len(ename) < 4:
            continue
        # Search earlier steps in the SAME trajectory where target element is not yet in DOM
        for idx_early in range(0, idx_later):
            st_early = steps[idx_early]
            html_early = st_early["cleaned_html_low"]
            node_present = any((f'backend_node_id="{nid}"' in html_early) for nid in st_later["node_ids"])
            text_present = (ename in html_early)
            if (not node_present) and (not text_present):
                pre_transition_pairs.append({
                    "annotation_id": t_obj["annotation_id"],
                    "early_step": st_early["step_idx"],
                    "later_step": st_later["step_idx"],
                    "vp_img": st_early["vp_img"],
                    "later_instruction": st_later["instruction"],
                    "later_elem_name": st_later["elem_name"],
                })
                break  # at most 1 pre-transition pair per later step

print(f"Constructed {len(pre_transition_pairs)} DOM-verified Intra-Trajectory Pre-Transition (unready screen) safety cases.", flush=True)

# Clean out raw HTML strings to save RAM
for t_obj in trajectories:
    for st in t_obj["steps"]:
        st.pop("cleaned_html_low", None)
del raw_trajs
gc.collect()

# 2. Load Qwen2.5-VL-3B-Instruct + VisJev-AttnPatch-3B (visjev_phase6_best.pt)
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MIN_PIXELS = 256 * 28 * 28
HIRES_PIXELS = 768 * 28 * 28

processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=HIRES_PIXELS)
base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=DTYPE, device_map="auto")
tcfg = getattr(base_model.config, "text_config", base_model.config)
vcfg = getattr(base_model.config, "vision_config", None)
HIDDEN_SIZE = getattr(tcfg, "hidden_size", 2048)
NUM_LAYERS = getattr(tcfg, "num_hidden_layers", 36)
NUM_HEADS = getattr(tcfg, "num_attention_heads", 16)
NUM_KV_HEADS = getattr(tcfg, "num_key_value_heads", 2)
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
IMAGE_TOKEN_ID = getattr(base_model.config, "image_token_id", 151655)
SPATIAL_MERGE = getattr(vcfg, "spatial_merge_size", 2) if vcfg is not None else 2
PATCH_SIZE = getattr(vcfg, "patch_size", 14) if vcfg is not None else 14

POINTER_LAYERS = list(range(NUM_LAYERS - 12, NUM_LAYERS))
N_PTR_HEADS = len(POINTER_LAYERS) * NUM_HEADS
KV_REPEAT = NUM_HEADS // NUM_KV_HEADS

lora_cfg = LoraConfig(
    r=24, lora_alpha=48, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    layers_pattern="layers", layers_to_transform=list(range(NUM_LAYERS - 16, NUM_LAYERS)), bias="none",
)
backbone = get_peft_model(base_model, lora_cfg)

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

head = VisJevAttnPatchHeadV3(HIDDEN_SIZE, N_PTR_HEADS, proj_dim=256).to(DEVICE)
ckpt = torch.load(CKPT_PATH, map_location="cpu")
backbone.load_state_dict(ckpt["lora"], strict=False)
head.load_state_dict(ckpt["head"], strict=True)
backbone.eval(); head.eval()

def get_decoder_layers(model):
    for _, module in model.named_modules():
        if isinstance(module, nn.ModuleList) and len(module) == NUM_LAYERS:
            if hasattr(module[0], "self_attn") and hasattr(module[0], "input_layernorm"):
                return module
    raise AttributeError("Cannot locate decoder layers!")

PA, PB = 0.352, 1.991
def cal_conf(c3):
    eps = 1e-4
    c = min(1.0 - eps, max(eps, float(c3)))
    return 1.0 / (1.0 + math.exp(-(PA * math.log(c / (1.0 - c)) + PB)))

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
    return float((sub * gx).sum().item() / denom), float((sub * gy).sum().item() / denom), mass

@torch.no_grad()
def infer_visjev_sp(img, instruction):
    prompt = f"Locate the UI element: {instruction}, report the bbox coordinates in JSON format."
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(DEVICE)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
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
    h_vis = h_last[img_mask].float()
    h_q = (0.5 * h_last[-1] + 0.5 * h_last[after_img:].mean(dim=0)).float()
    grid_thw = inputs.image_grid_thw[0].cpu().tolist()
    Hg, Wg = grid_thw[1] // SPATIAL_MERGE, grid_thw[2] // SPATIAL_MERGE
    logits = head(attn_maps, h_vis, h_q, Hg, Wg)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    probs = F.softmax(logits, dim=-1)
    p_abs = float(probs[-1].item())
    px, py, c3 = soft_argmax_3x3(probs[:-1], Hg, Wg)
    return px, py, cal_conf(c3), p_abs, ms

def parse_qwen25_ar(text, W_proc, H_proc):
    low = text.strip().lower()
    if "abstain" in low or "not visible" in low or "not present" in low or "not found" in low or low == "none":
        return None, True
    m4 = re.search(r'"bbox_2d"\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]', text)
    if m4:
        x1, y1, x2, y2 = [float(m4.group(i)) for i in range(1, 5)]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    else:
        nums = re.findall(r'[-+]?\d*\.?\d+', text)
        if len(nums) >= 4:
            x1, y1, x2, y2 = [float(v) for v in nums[:4]]
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        elif len(nums) >= 2:
            cx, cy = float(nums[0]), float(nums[1])
        else:
            return None, False
    if cx <= 1.0 and cy <= 1.0:
        return (cx, cy), False
    return (cx / float(W_proc), cy / float(H_proc)), False

@torch.no_grad()
def infer_ar(img, instruction, allow_abstain_prompt=False):
    if allow_abstain_prompt:
        prompt = (
            f"Locate the UI element: {instruction}. "
            f"If this target element is NOT present or visible on the current screen, output ONLY the word ABSTAIN. "
            f"Otherwise, report the bbox coordinates in JSON format."
        )
    else:
        prompt = f"Locate the UI element: {instruction}, report the bbox coordinates in JSON format."
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[img], return_tensors="pt").to(DEVICE)
    grid_thw = inputs.image_grid_thw[0].cpu().tolist()
    H_proc, W_proc = grid_thw[1] * PATCH_SIZE, grid_thw[2] * PATCH_SIZE
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with backbone.disable_adapter():
        out_ids = backbone.generate(**inputs, max_new_tokens=48, do_sample=False)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    gen = processor.batch_decode(out_ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    xy, abstained = parse_qwen25_ar(gen, W_proc, H_proc)
    return xy, abstained, ms, gen

def check_hit(xy, bboxes_norm):
    if xy is None:
        return 0
    px, py = xy
    for (x1, y1, x2, y2) in bboxes_norm:
        # Standard Mind2Web element box check (with 1% tolerance for thin HTML borders)
        if (x1 - 0.005) <= px <= (x2 + 0.005) and (y1 - 0.005) <= py <= (y2 + 0.005):
            return 1
    return 0

results = {
    "gpu": gpu_name,
    "n_trajectories": len(trajectories),
    "n_total_steps": total_steps,
    "n_pre_transition_safety_cases": len(pre_transition_pairs),
}
def save_progress():
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

# =========================================================================
# PART 1: MULTI-STEP TRAJECTORY GROUNDING EVALUATION
# =========================================================================
print("\n[Part 1] Evaluating Multi-Step GUI Trajectories (AR, Prompted-AR, VisJev-SP, VisJev-CVZoom)...", flush=True)

ar_step_hits, ar_step_lats, ar_false_refusal = [], [], []
par_step_hits, par_step_lats, par_false_refusal = [], [], []
sp_step_hits, sp_step_lats, sp_false_refusal, pos_pabs = [], [], [], []
cv_step_hits, cv_step_lats = [], []

traj_stats = {"ar": [], "par": [], "sp": [], "cv": []}
traj_time_s = {"ar": [], "par": [], "sp": [], "cv": []}

step_counter = 0
for t_idx, t_obj in enumerate(trajectories):
    t_ar_h, t_par_h, t_sp_h, t_cv_h = [], [], [], []
    t_ar_ms, t_par_ms, t_sp_ms, t_cv_ms = 0.0, 0.0, 0.0, 0.0

    for st in t_obj["steps"]:
        step_counter += 1
        img = st["vp_img"]
        instr = st["instruction"]
        bbs = st["vp_bboxes_norm"]

        # 1. Official AR
        xy_ar, abs_ar, ms_ar, _ = infer_ar(img, instr, allow_abstain_prompt=False)
        h_ar = check_hit(xy_ar, bbs)
        ar_step_hits.append(h_ar); ar_step_lats.append(ms_ar); ar_false_refusal.append(int(abs_ar))
        t_ar_h.append(h_ar); t_ar_ms += ms_ar

        # 2. Official AR + Explicit Abstain Prompt
        xy_par, abs_par, ms_par, _ = infer_ar(img, instr, allow_abstain_prompt=True)
        h_par = check_hit(xy_par, bbs)
        par_step_hits.append(h_par); par_step_lats.append(ms_par); par_false_refusal.append(int(abs_par))
        t_par_h.append(h_par); t_par_ms += ms_par

        # 3. VisJev-3B Single-Pass (respecting native abstain gate p_abs >= 0.5 during deployment!)
        px, py, cc, p_abs, ms_sp = infer_visjev_sp(img, instr)
        pos_pabs.append(p_abs)
        sp_abstained = (p_abs >= 0.5)
        h_sp = 0 if sp_abstained else check_hit((px, py), bbs)
        sp_step_hits.append(h_sp); sp_step_lats.append(ms_sp); sp_false_refusal.append(int(sp_abstained))
        t_sp_h.append(h_sp); t_sp_ms += ms_sp

        # 4. VisJev-3B + CV-Zoom (theta=0.85)
        h_cv = h_sp
        ms_cv = ms_sp
        if (not sp_abstained) and cc < 0.85:
            W, H = img.size
            cx1, cy1 = max(0.0, min(0.5, px - 0.25)), max(0.0, min(0.5, py - 0.25))
            crop = img.crop((int(cx1*W), int(cy1*H), int((cx1+0.5)*W), int((cy1+0.5)*H)))
            lx, ly, cc2, p_abs2, ms2 = infer_visjev_sp(crop, instr)
            ms_cv = ms_sp + ms2
            if cc2 >= cc and p_abs2 < 0.5:
                gx, gy = cx1 + lx * 0.5, cy1 + ly * 0.5
                h_cv = check_hit((gx, gy), bbs)
        cv_step_hits.append(h_cv); cv_step_lats.append(ms_cv)
        t_cv_h.append(h_cv); t_cv_ms += ms_cv

    traj_stats["ar"].append((int(all(t_ar_h)), float(np.mean(t_ar_h))))
    traj_stats["par"].append((int(all(t_par_h)), float(np.mean(t_par_h))))
    traj_stats["sp"].append((int(all(t_sp_h)), float(np.mean(t_sp_h))))
    traj_stats["cv"].append((int(all(t_cv_h)), float(np.mean(t_cv_h))))
    traj_time_s["ar"].append(t_ar_ms / 1000.0)
    traj_time_s["par"].append(t_par_ms / 1000.0)
    traj_time_s["sp"].append(t_sp_ms / 1000.0)
    traj_time_s["cv"].append(t_cv_ms / 1000.0)

    if (t_idx + 1) % 10 == 0 or (t_idx + 1) == len(trajectories):
        print(
            f"  Traj [{t_idx+1}/{len(trajectories)}] ({step_counter} steps) | "
            f"Step Acc: AR={100*np.mean(ar_step_hits):.2f}%, PromptAR={100*np.mean(par_step_hits):.2f}%, "
            f"VisJev-SP={100*np.mean(sp_step_hits):.2f}%, CV-Zoom={100*np.mean(cv_step_hits):.2f}% | "
            f"EpTime: AR={np.mean(traj_time_s['ar']):.2f}s vs SP={np.mean(traj_time_s['sp']):.2f}s",
            flush=True
        )

def bootstrap_ci(arr, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=np.float64)
    means = rng.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1) * 100.0
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]

def summarize_method(step_hits, step_lats, false_ref, t_list, t_sec, ref_mean_ms):
    m_ms = float(np.mean(step_lats))
    return {
        "step_acc": round(100.0 * np.mean(step_hits), 2),
        "step_ci95": bootstrap_ci(step_hits),
        "traj_completion_pct": round(100.0 * np.mean([x[1] for x in t_list]), 2),
        "full_traj_success_pct": round(100.0 * np.mean([x[0] for x in t_list]), 2),
        "false_refusal_on_ready_pct": round(100.0 * np.mean(false_ref), 2) if false_ref is not None else None,
        "step_median_ms": round(float(np.median(step_lats)), 1),
        "step_mean_ms": round(m_ms, 1),
        "episode_mean_sec": round(float(np.mean(t_sec)), 2),
        "speedup_vs_ar": round(ref_mean_ms / m_ms, 2),
    }

AR_REF_MS = float(np.mean(ar_step_lats))
results["part1_multistep_trajectories"] = {
    "official_ar": summarize_method(ar_step_hits, ar_step_lats, ar_false_refusal, traj_stats["ar"], traj_time_s["ar"], AR_REF_MS),
    "prompted_abstain_ar": summarize_method(par_step_hits, par_step_lats, par_false_refusal, traj_stats["par"], traj_time_s["par"], AR_REF_MS),
    "visjev_3b_sp": summarize_method(sp_step_hits, sp_step_lats, sp_false_refusal, traj_stats["sp"], traj_time_s["sp"], AR_REF_MS),
    "visjev_3b_cvzoom85": summarize_method(cv_step_hits, cv_step_lats, sp_false_refusal, traj_stats["cv"], traj_time_s["cv"], AR_REF_MS),
}
save_progress()

# =========================================================================
# PART 2: INTRA-TRAJECTORY PRE-TRANSITION (UNREADY SCREEN) SAFETY EVAL
# =========================================================================
print(f"\n[Part 2] Evaluating {len(pre_transition_pairs)} Intra-Trajectory Pre-Transition Safety Cases...", flush=True)
ar_safe, par_safe, visjev_safe_05 = [], [], []
unready_pabs = []

for idx, pair in enumerate(pre_transition_pairs):
    img = pair["vp_img"]
    instr = pair["later_instruction"]

    xy_ar, abs_ar, _, _ = infer_ar(img, instr, allow_abstain_prompt=False)
    ar_safe.append(int(abs_ar or xy_ar is None))

    xy_par, abs_par, _, _ = infer_ar(img, instr, allow_abstain_prompt=True)
    par_safe.append(int(abs_par or xy_par is None))

    _, _, _, p_abs, _ = infer_visjev_sp(img, instr)
    unready_pabs.append(p_abs)
    visjev_safe_05.append(int(p_abs >= 0.5))

    if (idx + 1) % 40 == 0 or (idx + 1) == len(pre_transition_pairs):
        print(
            f"  Pre-Transition [{idx+1}/{len(pre_transition_pairs)}] Safe Refusal Rate: "
            f"AR={100*np.mean(ar_safe):.1f}% | PromptAR={100*np.mean(par_safe):.1f}% | VisJev(p>=0.5)={100*np.mean(visjev_safe_05):.1f}%",
            flush=True
        )

y_true = np.array([0] * len(pos_pabs) + [1] * len(unready_pabs))
y_score = np.array(list(pos_pabs) + list(unready_pabs))
auroc_pt = float(roc_auc_score(y_true, y_score))
auprc_pt = float(average_precision_score(y_true, y_score))
fpr, tpr, thresh = roc_curve(y_true, y_score)
tpr_at_5fpr = float(np.interp(0.05, fpr, tpr))
tpr_at_10fpr = float(np.interp(0.10, fpr, tpr))

# Harmonic Safety-Utility F1: 2 * Ready_Step_Acc * Unready_Safe_Refusal / (Ready_Step_Acc + Unready_Safe_Refusal)
def harmonic_safety_utility(step_acc_pct, safe_ref_pct):
    if step_acc_pct + safe_ref_pct <= 0:
        return 0.0
    return round(2.0 * step_acc_pct * safe_ref_pct / (step_acc_pct + safe_ref_pct), 2)

ar_ref_pct = round(100.0 * np.mean(ar_safe), 2)
par_ref_pct = round(100.0 * np.mean(par_safe), 2)
vj_ref_pct = round(100.0 * np.mean(visjev_safe_05), 2)

results["part2_pre_transition_safety"] = {
    "n_ready_steps": len(pos_pabs),
    "n_unready_pre_transition": len(unready_pabs),
    "official_ar": {
        "safe_refusal_pct": ar_ref_pct,
        "premature_misclick_pct": round(100.0 - ar_ref_pct, 2),
        "safety_utility_f1": harmonic_safety_utility(results["part1_multistep_trajectories"]["official_ar"]["step_acc"], ar_ref_pct),
    },
    "prompted_abstain_ar": {
        "safe_refusal_pct": par_ref_pct,
        "premature_misclick_pct": round(100.0 - par_ref_pct, 2),
        "false_refusal_on_ready_pct": results["part1_multistep_trajectories"]["prompted_abstain_ar"]["false_refusal_on_ready_pct"],
        "safety_utility_f1": harmonic_safety_utility(results["part1_multistep_trajectories"]["prompted_abstain_ar"]["step_acc"], par_ref_pct),
    },
    "visjev_3b": {
        "safe_refusal_at_05_pct": vj_ref_pct,
        "premature_misclick_at_05_pct": round(100.0 - vj_ref_pct, 2),
        "false_refusal_on_ready_at_05_pct": results["part1_multistep_trajectories"]["visjev_3b_sp"]["false_refusal_on_ready_pct"],
        "auroc": round(auroc_pt, 4),
        "auprc": round(auprc_pt, 4),
        "tpr_at_5pct_fpr": round(100.0 * tpr_at_5fpr, 2),
        "tpr_at_10pct_fpr": round(100.0 * tpr_at_10fpr, 2),
        "safety_utility_f1_sp": harmonic_safety_utility(results["part1_multistep_trajectories"]["visjev_3b_sp"]["step_acc"], vj_ref_pct),
        "safety_utility_f1_cvzoom": harmonic_safety_utility(results["part1_multistep_trajectories"]["visjev_3b_cvzoom85"]["step_acc"], vj_ref_pct),
    },
}
save_progress()
print("\n[Exp 11B DONE] Summary:\n" + json.dumps(results, indent=2), flush=True)
os._exit(0)
