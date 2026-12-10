"""
VisJev-AttnPatch Standalone Inference Module
Single-Pass (0 Decoded Tokens) DOM-Free GUI Grounding + Calibrated Abstention
+ Confidence-Verified Local Zoom (CV-Zoom) + 2x2 Tiled 4K Routing.
Automatically detects and supports Qwen2.5-VL-3B, Qwen2.5-VL-7B, and InternVL3-2B checkpoints.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, InternVLForConditionalGeneration

import peft.import_utils as _peft_iu
import peft.tuners.lora.torchao as _peft_tao
_peft_iu.is_torchao_available = lambda: False
_peft_tao.is_torchao_available = lambda: False
from peft import LoraConfig, get_peft_model


class VisJevAttnPatchHeadV3(nn.Module):
    def __init__(self, hidden_size: int, n_ptr_heads: int, proj_dim: int = 256):
        super().__init__()
        self.head_router = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Linear(256, n_ptr_heads),
        )
        self.head_prior = nn.Parameter(torch.zeros(n_ptr_heads))
        self.attn_temp = nn.Parameter(torch.tensor(1.5))
        self.q_res = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, proj_dim))
        self.v_res = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, proj_dim))
        self.pos_mlp = nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, proj_dim))
        self.res_scale = nn.Parameter(torch.tensor(0.5))
        self.abstain_head = nn.Sequential(
            nn.Linear(hidden_size * 2 + 2, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )

    def forward(self, attn_maps, h_vis, h_q, H_grid: int, W_grid: int):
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


class VisJevGrounder:
    def __init__(
        self,
        checkpoint_path: str,
        model_id: Optional[str] = None,
        lora_r: Optional[int] = None,
        max_pixels: int = 768 * 28 * 28,
        platt_a: Optional[float] = None,
        platt_b: Optional[float] = None,
        device: str = "cuda",
    ):
        self.device = device
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        sidecar_path = Path(checkpoint_path).with_suffix(".json")
        self.metadata = json.loads(sidecar_path.read_text()) if sidecar_path.exists() else {}

        # Auto-infer backbone family (InternVL3-2B vs Qwen2.5-VL-3B vs Qwen2.5-VL-7B) from checkpoint tensors
        inferred_hidden = int(ckpt["head"]["head_router.0.weight"].shape[0])
        self.is_internvl = (inferred_hidden == 1536) or (model_id is not None and "internvl" in model_id.lower())
        is_7b = inferred_hidden >= 3000

        if model_id is None:
            if self.is_internvl:
                model_id = "OpenGVLab/InternVL3-2B-hf"
            elif is_7b:
                model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
            else:
                model_id = "Qwen/Qwen2.5-VL-3B-Instruct"

        lora_keys = list(ckpt["lora"].keys())
        if lora_r is None:
            first_a = next(v for k, v in ckpt["lora"].items() if "lora_A" in k)
            lora_r = int(first_a.shape[0])

        layer_ids = sorted({int(m.group(1)) for k in lora_keys for m in [re.search(r"layers\.(\d+)\.", k)] if m})

        if platt_a is None:
            platt_a = self.metadata.get("platt_a")
        if platt_b is None:
            platt_b = self.metadata.get("platt_b")
        if platt_a is None or platt_b is None:
            raise ValueError(
                "Platt parameters are required: pass platt_a/platt_b or provide "
                f"a checkpoint sidecar JSON at {sidecar_path}."
            )
        self.platt_a = platt_a
        self.platt_b = platt_b
        self.protocol = self.metadata.get("protocol", "unspecified")
        self.default_zoom_theta = self.metadata.get("zoom_theta", 0.85)

        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        if self.is_internvl:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.processor.image_processor.crop_to_patches = True
            self.processor.image_processor.min_patches = 4
            self.processor.image_processor.max_patches = 4
            backbone = InternVLForConditionalGeneration.from_pretrained(model_id, dtype=dtype, device_map="auto")
            text_cfg = backbone.config.text_config
            self.hidden_size = text_cfg.hidden_size
            self.num_layers = text_cfg.num_hidden_layers
            self.num_heads = text_cfg.num_attention_heads
            self.num_kv_heads = text_cfg.num_key_value_heads
            self.head_dim = self.hidden_size // self.num_heads
            self.image_token_id = backbone.config.image_token_id
            self.spatial_merge = 1
            layer_pat = "|".join(str(x) for x in (layer_ids or list(range(self.num_layers - 16, self.num_layers))))
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_r * 2,
                lora_dropout=0.05,
                target_modules=rf".*language_model\.layers\.({layer_pat})\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$",
                bias="none",
            )
        else:
            self.processor = AutoProcessor.from_pretrained(model_id, min_pixels=256 * 28 * 28, max_pixels=max_pixels)
            backbone = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, dtype=dtype, device_map="auto")
            text_cfg = getattr(backbone.config, "text_config", backbone.config)
            vision_cfg = getattr(backbone.config, "vision_config", None)
            self.hidden_size = getattr(text_cfg, "hidden_size", inferred_hidden)
            self.num_layers = getattr(text_cfg, "num_hidden_layers", 28 if is_7b else 36)
            self.num_heads = getattr(text_cfg, "num_attention_heads", 28 if is_7b else 16)
            self.num_kv_heads = getattr(text_cfg, "num_key_value_heads", 4 if is_7b else 2)
            self.head_dim = self.hidden_size // self.num_heads
            self.image_token_id = getattr(backbone.config, "image_token_id", 151655)
            self.spatial_merge = getattr(vision_cfg, "spatial_merge_size", 2) if vision_cfg is not None else 2
            if not layer_ids:
                n_lora = 12 if is_7b else 16
                layer_ids = list(range(self.num_layers - n_lora, self.num_layers))
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_r * 2,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                layers_pattern="layers",
                layers_to_transform=layer_ids,
                bias="none",
            )

        self.backbone = get_peft_model(backbone, lora_cfg)
        self.pointer_layers = list(range(self.num_layers - 12, self.num_layers))
        self.kv_repeat = self.num_heads // self.num_kv_heads
        self.head = VisJevAttnPatchHeadV3(self.hidden_size, len(self.pointer_layers) * self.num_heads).to(device)

        self.backbone.load_state_dict(ckpt["lora"], strict=False)
        self.head.load_state_dict(ckpt["head"], strict=True)
        self.backbone.eval()
        self.head.eval()

    def _get_decoder_layers(self):
        for _, module in self.backbone.named_modules():
            if isinstance(module, nn.ModuleList) and len(module) == self.num_layers:
                if hasattr(module[0], "self_attn") and hasattr(module[0], "input_layernorm"):
                    return module
        raise AttributeError("Cannot locate decoder layers in backbone.")

    def _calibrate(self, c3: float) -> float:
        eps = 1e-4
        c = min(1.0 - eps, max(eps, c3))
        return 1.0 / (1.0 + math.exp(-(self.platt_a * math.log(c / (1.0 - c)) + self.platt_b)))

    @staticmethod
    def _subpatch_soft_argmax(patch_probs: torch.Tensor, H_grid: int, W_grid: int):
        pred_idx = int(patch_probs.argmax().item())
        pr, pc = pred_idx // W_grid, pred_idx % W_grid
        grid_p = patch_probs.view(H_grid, W_grid)
        r0, r1 = max(0, pr - 1), min(H_grid, pr + 2)
        c0, c1 = max(0, pc - 1), min(W_grid, pc + 2)
        sub = grid_p[r0:r1, c0:c1]
        w_sum = float(sub.sum().item())
        rs = torch.arange(r0, r1, device=patch_probs.device, dtype=torch.float32)
        cs = torch.arange(c0, c1, device=patch_probs.device, dtype=torch.float32)
        gy, gx = torch.meshgrid(rs, cs, indexing="ij")
        cx = float(((gx + 0.5) * sub).sum().item() / max(w_sum, 1e-8)) / W_grid
        cy = float(((gy + 0.5) * sub).sum().item() / max(w_sum, 1e-8)) / H_grid
        return (cx, cy), w_sum

    @torch.no_grad()
    def _single_pass(self, img: Image.Image, instruction: str):
        prompt = f"Locate the UI element: {instruction}, report the bbox coordinates in JSON format."
        proc_img = img.resize((896, 896), Image.BICUBIC) if self.is_internvl else img
        messages = [{"role": "user", "content": [{"type": "image", "image": proc_img}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[proc_img], return_tensors="pt").to(self.device)

        outputs = self.backbone(**inputs, output_hidden_states=True, use_cache=False)
        layers = self._get_decoder_layers()
        input_ids = inputs.input_ids[0]
        img_mask = input_ids == self.image_token_id
        img_idx = torch.where(img_mask)[0]
        after_img = int(img_idx[-1].item()) + 1
        scale = 1.0 / math.sqrt(self.head_dim)
        scores = []

        if self.is_internvl:
            local_idx = img_idx[:1024]
            for l_idx in self.pointer_layers:
                layer = layers[l_idx]
                h_in = outputs.hidden_states[l_idx][0]
                q = layer.self_attn.q_proj(layer.input_layernorm(h_in[-1:])).view(self.num_heads, self.head_dim).float()
                k = layer.self_attn.k_proj(layer.input_layernorm(h_in[local_idx])).view(1024, self.num_kv_heads, self.head_dim).float()
                k = k.repeat_interleave(self.kv_repeat, dim=1)
                sc = torch.einsum("hd,nhd->hn", q, k) * scale
                scores.append(sc.view(self.num_heads, 2, 2, 16, 16).permute(0, 1, 3, 2, 4).reshape(self.num_heads, 1024))
            attn_maps = torch.cat(scores, dim=0)
            h_last = outputs.hidden_states[-1][0]
            h_vis = h_last[local_idx].float().view(2, 2, 16, 16, self.hidden_size).permute(0, 2, 1, 3, 4).reshape(1024, self.hidden_size)
            Hg, Wg = 32, 32
        else:
            for l_idx in self.pointer_layers:
                layer = layers[l_idx]
                h_in = outputs.hidden_states[l_idx][0]
                q = layer.self_attn.q_proj(layer.input_layernorm(h_in[-1:])).view(self.num_heads, self.head_dim).float()
                k = layer.self_attn.k_proj(layer.input_layernorm(h_in[img_mask])).view(-1, self.num_kv_heads, self.head_dim).float()
                k = k.repeat_interleave(self.kv_repeat, dim=1)
                scores.append(torch.einsum("hd,nhd->hn", q, k) * scale)
            attn_maps = torch.cat(scores, dim=0)
            h_last = outputs.hidden_states[-1][0]
            h_vis = h_last[img_mask].float()
            grid_thw = inputs.image_grid_thw[0].cpu().tolist()
            Hg, Wg = grid_thw[1] // self.spatial_merge, grid_thw[2] // self.spatial_merge

        h_q = (0.5 * h_last[-1] + 0.5 * h_last[after_img:].mean(dim=0)).float()
        logits = self.head(attn_maps, h_vis, h_q, Hg, Wg)
        return logits, Hg, Wg

    @torch.no_grad()
    def predict(
        self,
        img: Image.Image,
        instruction: str,
        zoom_thresh: Optional[float] = None,
        abstain_thresh: float = 0.50,
        verify_zoom: bool = True,
        tiled_4k: bool = False,
        tile_overlap: float = 0.08,
        zoom_thresh_4k: float = 0.90,
        verify_4k_zoom: bool = False,
    ):
        """
        Single-pass grounding with optional Confidence-Verified Local Zoom (CV-Zoom)
        and 2x2 Tiled QK-Pointer Routing for ultra-high-resolution (4K) screens.
        """
        if zoom_thresh is None:
            zoom_thresh = self.default_zoom_theta
        img = img.convert("RGB")
        W, H = img.size
        t0 = time.perf_counter()

        if tiled_4k or (W * H >= 2_500_000):
            d = max(0.0, min(0.25, tile_overlap))
            tiles = [
                (0.0, 0.0, 0.5 + d, 0.5 + d),
                (0.5 - d, 0.0, 1.0, 0.5 + d),
                (0.0, 0.5 - d, 0.5 + d, 1.0),
                (0.5 - d, 0.5 - d, 1.0, 1.0),
            ]
            best_margin = -1e9
            best_xy = (0.5, 0.5)
            best_p_abs = 1.0
            best_conf = 0.0
            for (tx1, ty1, tx2, ty2) in tiles:
                t_img = img.crop((int(tx1 * W), int(ty1 * H), int(tx2 * W), int(ty2 * H)))
                lgt, Hgt, Wgt = self._single_pass(t_img, instruction)
                margin = float(lgt[:-1].max().item() - lgt[-1].item())
                if margin > best_margin:
                    best_margin = margin
                    pt = F.softmax(lgt, dim=-1)
                    best_p_abs = float(pt[-1].item())
                    (lx, ly), c3_t = self._subpatch_soft_argmax(pt[:-1], Hgt, Wgt)
                    best_conf = self._calibrate(c3_t)
                    best_xy = (tx1 + lx * (tx2 - tx1), ty1 + ly * (ty2 - ty1))

            x, y = best_xy
            conf = best_conf
            zoomed_4k = False
            zoom_accepted_4k = False
            if best_conf < zoom_thresh_4k:
                zoomed_4k = True
                cx1 = max(0.0, min(0.75, best_xy[0] - 0.125))
                cy1 = max(0.0, min(0.75, best_xy[1] - 0.125))
                crop4x = img.crop((int(cx1 * W), int(cy1 * H), int((cx1 + 0.25) * W), int((cy1 + 0.25) * H)))
                lg4, Hg4, Wg4 = self._single_pass(crop4x, instruction)
                p4 = F.softmax(lg4, dim=-1)
                (lx4, ly4), c3_4 = self._subpatch_soft_argmax(p4[:-1], Hg4, Wg4)
                conf4 = self._calibrate(c3_4)
                p_abs4 = float(p4[-1].item())
                if (not verify_4k_zoom) or (conf4 >= conf and p_abs4 < abstain_thresh):
                    x, y = cx1 + lx4 * 0.25, cy1 + ly4 * 0.25
                    conf = conf4
                    zoom_accepted_4k = True

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "x_norm": round(x, 4),
                "y_norm": round(y, 4),
                "x_px": int(round(x * W)),
                "y_px": int(round(y * H)),
                "confidence": round(conf, 4),
                "abstain_prob": round(best_p_abs, 4),
                "abstain": best_p_abs >= abstain_thresh,
                "cv_zoom_triggered": zoomed_4k,
                "zoom_accepted": zoom_accepted_4k,
                "tiled_4k_used": True,
                "protocol": self.protocol,
                "latency_ms": elapsed_ms,
            }

        logits, Hg, Wg = self._single_pass(img, instruction)
        probs = F.softmax(logits, dim=-1)
        p_abstain = float(probs[-1].item())
        (x, y), c3 = self._subpatch_soft_argmax(probs[:-1], Hg, Wg)
        conf = self._calibrate(c3)
        zoomed = False
        zoom_accepted = False

        if p_abstain < abstain_thresh and conf < zoom_thresh:
            zoomed = True
            cx1, cy1 = max(0.0, min(0.5, x - 0.25)), max(0.0, min(0.5, y - 0.25))
            crop = img.crop((int(cx1 * W), int(cy1 * H), int((cx1 + 0.5) * W), int((cy1 + 0.5) * H)))
            lg2, Hg2, Wg2 = self._single_pass(crop, instruction)
            probs2 = F.softmax(lg2, dim=-1)
            p_abs2 = float(probs2[-1].item())
            (lx, ly), c3_2 = self._subpatch_soft_argmax(probs2[:-1], Hg2, Wg2)
            conf2 = self._calibrate(c3_2)
            if (not verify_zoom) or (conf2 >= conf and p_abs2 < abstain_thresh):
                x, y = cx1 + lx * 0.5, cy1 + ly * 0.5
                conf = conf2
                zoom_accepted = True

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "x_norm": round(x, 4),
            "y_norm": round(y, 4),
            "x_px": int(round(x * W)),
            "y_px": int(round(y * H)),
            "confidence": round(conf, 4),
            "abstain_prob": round(p_abstain, 4),
            "abstain": p_abstain >= abstain_thresh,
            "cv_zoom_triggered": zoomed,
            "zoom_accepted": zoom_accepted,
            "tiled_4k_used": False,
            "protocol": self.protocol,
            "latency_ms": elapsed_ms,
        }


def main():
    parser = argparse.ArgumentParser(description="VisJev-AttnPatch Single-Pass GUI Grounding Inference (Qwen2.5-VL 3B/7B & InternVL3-2B)")
    parser.add_argument("--checkpoint", required=True, help="Path to VisJev-AttnPatch .pt checkpoint")
    parser.add_argument("--model_id", default=None, help="Optional HF model ID (auto-detected from checkpoint)")
    parser.add_argument("--image", required=True, help="Path to GUI screenshot")
    parser.add_argument("--instruction", required=True, help="UI element instruction")
    parser.add_argument("--zoom_thresh", type=float, default=None, help="Confidence threshold for 2x CV-Zoom; defaults to checkpoint metadata")
    parser.add_argument("--tiled_4k", action="store_true", help="Enable 2x2 tiled QK-pointer routing + 4x local zoom")
    parser.add_argument("--tile_overlap", type=float, default=0.08, help="Quadrant half-overlap delta in [0, 0.25]")
    parser.add_argument("--verify_4k_zoom", action="store_true", help="Require confidence and abstention checks before accepting a 4K crop")
    args = parser.parse_args()

    model = VisJevGrounder(args.checkpoint, model_id=args.model_id)
    img = Image.open(args.image)
    result = model.predict(
        img,
        args.instruction,
        zoom_thresh=args.zoom_thresh,
        tiled_4k=args.tiled_4k,
        tile_overlap=args.tile_overlap,
        verify_4k_zoom=args.verify_4k_zoom,
    )
    print(result)


if __name__ == "__main__":
    main()
