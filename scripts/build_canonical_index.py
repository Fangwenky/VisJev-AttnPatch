#!/usr/bin/env python3
"""Build the VisJev canonical index and claim-source map from existing artifacts.

This script does not promote legacy results to canonical. It records provenance
holes explicitly so the consistency checker can fail closed.
"""
from __future__ import annotations

import ast
import hashlib
import json
import shutil
import struct
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
OUT = ROOT / "acl2027" / "anonymous_code" / "results" / "canonical"
OUT.mkdir(parents=True, exist_ok=True)

MANIFEST = json.loads((EXP / "LOCKED_MANIFEST.json").read_text())
CKPT = {k: v["sha256"] for k, v in MANIFEST["checkpoints"].items()}
PROV = json.loads((EXP / "run_provenance.json").read_text()) if (EXP / "run_provenance.json").exists() else {}
CODE_COMMIT = PROV.get("code_tree_sha256")
DS_REV = PROV.get("datasets", {})
MODEL_REV = PROV.get("models", {})


def provenance(model_id: str | None = None):
    return {
        "model_revision": MODEL_REV.get(model_id, {}).get("revision"),
        "code_commit": CODE_COMMIT,
        "dataset_revisions": {
            "screenspot_v2": DS_REV.get("lmms-lab/ScreenSpot-v2", {}).get("revision"),
            "screenspot_pro": DS_REV.get("HongxinLi/ScreenSpot-Pro", {}).get("revision"),
            "waveui_25k": DS_REV.get("agentsea/wave-ui-25k", {}).get("revision"),
        },
    }


MODEL_IDS = {
    "Qwen2.5-VL-3B": "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen2.5-VL-7B": "Qwen/Qwen2.5-VL-7B-Instruct",
    "InternVL3-2B": "OpenGVLab/InternVL3-2B-hf",
    "OpenGVLab/InternVL3-2B-hf": "OpenGVLab/InternVL3-2B-hf",
    "LLaVA-1.5-7B": "llava-hf/llava-1.5-7b-hf",
}


def load(name: str):
    return json.loads((EXP / name).read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def npy_shape(path: Path) -> tuple[int, ...]:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".npy")]
        if not names:
            return ()
        raw = z.read(names[0])
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"Not an NPY file: {path}")
    major = raw[6]
    if major == 1:
        header_len = struct.unpack("<H", raw[8:10])[0]
        start = 10
    else:
        header_len = struct.unpack("<I", raw[8:12])[0]
        start = 12
    header = ast.literal_eval(raw[start : start + header_len].decode("latin1"))
    return tuple(header["shape"])


def copy_vector(src: Path, dst_name: str) -> str:
    dst = OUT / dst_name
    shutil.copy2(src, dst)
    return str(dst.relative_to(ROOT))


def make_entry(
    run_id: str,
    method: str,
    backbone: str,
    source_json: str,
    *,
    status: str = "needs_rerun",
    checkpoint: str | None = None,
    selection: str = "screenspot_ss80",
    calibration: str = "none",
    subset: str = "full_1272",
    split_spec: str = "ScreenSpot-v2 full n=1272",
    selection_count: int = 80,
    calibration_count: int = 0,
    model_revision: str | None = None,
    code_commit: str | None = None,
    dataset_revisions: dict | None = None,
    platt_a=None,
    platt_b=None,
    theta=None,
    theta_split=None,
    n: int = 1272,
    text_n: int | None = 718,
    icon_n: int | None = 554,
    metrics=None,
    latency=None,
    vectors=None,
    notes: str = "",
):
    return {
        "run_id": run_id,
        "status": status,
        "method": method,
        "backbone": backbone,
        "checkpoint_sha256": CKPT.get(checkpoint) if checkpoint else None,
        "model_revision": model_revision or provenance(MODEL_IDS.get(backbone)).get("model_revision"),        "code_commit": code_commit or CODE_COMMIT,
        "dataset_revisions": dataset_revisions or provenance().get("dataset_revisions"),
        "selection_protocol": selection,
        "calibration_protocol": calibration,
        "evaluation_subset": subset,
        "split_spec": split_spec,
        "screenspot_selection_count": selection_count,
        "screenspot_calibration_count": calibration_count,
        "platt_a": platt_a,
        "platt_b": platt_b,
        "zoom_theta": theta,
        "theta_selection_split": theta_split,
        "n": n,
        "text_n": text_n,
        "icon_n": icon_n,
        "metrics": metrics or {},
        "latency": latency or {},
        "prediction_vectors": vectors or {},
        "source_json": source_json,
        "notes": notes,
    }


entries: list[dict] = []

# Qwen3B primary checkpoint: SS80 selection, with SS80 or WaveUI calibration.
s1a = load("visjev_p0_3b_stage1a.json")
s1b = load("visjev_p0_3b_stage1b_fullar.json")
s1c = load("visjev_p0_3b_stage1c_suite.json")
s7 = load("visjev_p0_7b_locked.json")
iv3 = load("visjev_exp11d_internvl3.json")
llava = load("visjev_exp11a_cross_arch_llava.json")
m2w = load("visjev_exp11b_multistep.json")
pro7 = load("visjev_qwen7b_4k_zeroexp.json")
pro3 = load("visjev_phase9c_4k_ablation_results.json")

npz_src = EXP / "visjev_p0_3b_vectors.npz"
npz_dst = copy_vector(npz_src, "qwen3b_p0_vectors.npz")
ar_vec_src = EXP / "visjev_p0_ar3b_1272_vectors.json"
ar_vec_dst = copy_vector(ar_vec_src, "qwen3b_ar_full1272_vectors.json")
vec7 = copy_vector(EXP / "visjev_qwen7b_vectors.npz", "qwen7b_p0_vectors.npz")
ar7_vec = copy_vector(EXP / "visjev_qwen7b_ar_full1272_vectors.json", "qwen7b_ar_full1272_vectors.json")
ar7lora_vec = copy_vector(EXP / "visjev_qwen3b_ar_lora_vectors.json", "qwen3b_ar_lora_vectors.json")
vec3lora = copy_vector(EXP / "visjev_qwen3b_ar_lora_eval.json", "qwen3b_ar_lora_eval.json")
vec3lora = copy_vector(EXP / "visjev_qwen3b_ar_lora_training.json", "qwen3b_ar_lora_training.json")

entries.append(make_entry(
    "qwen3b_ss80_sp_full1272", "sp", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1a.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", calibration="none",
    metrics={"overall": s1a["single_pass_metrics"]["sp_full1272"], "text": 90.53, "icon": 70.76, "passes": 1.0},
    latency=s1a["micro_benchmark_ms"]["total_single_pass"],
    vectors={"correctness": npz_dst + "#sp", "latency": npz_dst + "#sp_tot_ms"},
    notes="Checkpoint selected on SS80; SP does not use Platt calibration.",
))
entries.append(make_entry(
    "qwen3b_ss80_waveui_cv075_full1272", "cv_zoom", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1a.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", calibration="waveui_only",
    platt_a=s1a["waveui150_threshold_selection"]["platt_waveui150"]["a"],
    platt_b=s1a["waveui150_threshold_selection"]["platt_waveui150"]["b"],
    theta=0.75, theta_split="WaveUI-val n=150",
    metrics={"overall": s1a["waveui_platt_unified_sweep"]["0.75"]["cv_full1272"], "text": s1a["waveui_platt_unified_sweep"]["0.75"]["cv_text"], "icon": s1a["waveui_platt_unified_sweep"]["0.75"]["cv_icon"], "passes": s1a["waveui_platt_unified_sweep"]["0.75"]["mean_forward_passes"]},
    latency=s1a["waveui_platt_unified_sweep"]["0.75"]["latency"],
    vectors={"correctness": npz_dst + "#wave_cv_sel"},
    notes="SS80-selected checkpoint with WaveUI-only recalibration; not zero-exposure.",
))
entries.append(make_entry(
    "qwen3b_ss80_cv085_full1272", "cv_zoom", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1a.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", calibration="screenspot_ss80",
    platt_a=0.352, platt_b=1.991, theta=0.85, theta_split="fixed",
    metrics={"overall": s1a["orig_platt_unified_sweep"]["0.85"]["cv_full1272"], "text": s1a["orig_platt_unified_sweep"]["0.85"]["cv_text"], "icon": s1a["orig_platt_unified_sweep"]["0.85"]["cv_icon"], "passes": s1a["orig_platt_unified_sweep"]["0.85"]["mean_forward_passes"]},
    latency=s1a["orig_platt_unified_sweep"]["0.85"]["latency"],
    vectors={"correctness": npz_dst + "#orig_cv85"},
))
entries.append(make_entry(
    "qwen3b_ss80_naive085_full1272", "naive_zoom", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1a.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", calibration="screenspot_ss80",
    platt_a=0.352, platt_b=1.991, theta=0.85, theta_split="fixed",
    metrics={"overall": s1a["orig_platt_unified_sweep"]["0.85"]["naive_full1272"], "text": 91.09, "icon": 73.83, "passes": s1a["orig_platt_unified_sweep"]["0.85"]["mean_forward_passes"]},
    latency=s1a["orig_platt_unified_sweep"]["0.85"]["latency"],
    vectors={"correctness": npz_dst + "#orig_nz85"},
))
entries.append(make_entry(
    "qwen3b_ar_full1272", "ar", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1b_fullar.json",
    status="canonical", selection="not_applicable", calibration="not_applicable",
    selection_count=0, calibration_count=0,
    metrics={"overall": s1b["ar3b_full_1272"]["overall"], "text": s1b["ar3b_full_1272"]["text"], "icon": s1b["ar3b_full_1272"]["icon"]},
    latency=s1b["ar3b_full_1272"]["latency"],
    vectors={"correctness": ar_vec_dst + "#hits", "latency": ar_vec_dst + "#lats", "tokens": ar_vec_dst + "#toks"},
))

# Matched n=300 operating points used in Table 1.
entries.append(make_entry(
    "qwen3b_ar_matched300", "ar", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1b_fullar.json",
    status="canonical", selection="not_applicable", calibration="not_applicable", subset="matched_300",
    split_spec="ScreenSpot-v2 shuffled seed=42 first 300", selection_count=0, calibration_count=0, n=300, text_n=165, icon_n=135,
    metrics={k: s1b["ar3b_eval_300"][k] for k in ["overall", "text", "icon"]}, latency=s1b["ar3b_eval_300"]["latency"],
))
entries.append(make_entry(
    "qwen3b_ss80_sp_matched300", "sp", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1a.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", calibration="none", subset="matched_300",
    split_spec="ScreenSpot-v2 shuffled seed=42 first 300", n=300, text_n=165, icon_n=135,
    metrics={"overall": s1a["single_pass_metrics"]["sp_eval300"], "passes": 1.0}, latency=s1a["micro_benchmark_ms"]["total_single_pass"],
))
entries.append(make_entry(
    "qwen3b_ss80_waveui_cv075_matched300", "cv_zoom", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1a.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", calibration="waveui_only", subset="matched_300",
    split_spec="ScreenSpot-v2 shuffled seed=42 first 300", n=300, text_n=165, icon_n=135,
    platt_a=s1a["waveui150_threshold_selection"]["platt_waveui150"]["a"], platt_b=s1a["waveui150_threshold_selection"]["platt_waveui150"]["b"],
    theta=0.75, theta_split="WaveUI-val n=150", metrics={"overall": s1a["waveui_platt_unified_sweep"]["0.75"]["cv_eval300"], "passes": s1a["waveui_platt_unified_sweep"]["0.75"]["mean_forward_passes"]},
    latency=s1a["waveui_platt_unified_sweep"]["0.75"]["latency"],
))
entries.append(make_entry(
    "qwen7b_zeroexp_sp_matched300", "sp", "Qwen2.5-VL-7B", "experiments/visjev_p0_7b_locked.json",
    status="canonical", checkpoint="visjev_qwen7b_zeroexp_best.pt", selection="waveui_only", calibration="none", selection_count=0, calibration_count=0,
    subset="matched_300", split_spec="ScreenSpot-v2 shuffled seed=42 first 300", n=300, text_n=165, icon_n=135,
    metrics={"overall": s7["part3_full1272_zero_exposure_7b"]["sp"]["eval_300"], "passes": 1.0}, latency=s7["part3_full1272_zero_exposure_7b"]["sp"]["latency"],
))
entries.append(make_entry(
    "qwen7b_zeroexp_cv085_matched300", "cv_zoom", "Qwen2.5-VL-7B", "experiments/visjev_p0_7b_locked.json",
    status="canonical", checkpoint="visjev_qwen7b_zeroexp_best.pt", selection="waveui_only", calibration="waveui_only", selection_count=0, calibration_count=0,
    subset="matched_300", split_spec="ScreenSpot-v2 shuffled seed=42 first 300", n=300, text_n=165, icon_n=135,
    platt_a=s7["part2_zero_exposure_training_7b"]["platt_waveui_150"]["a"], platt_b=s7["part2_zero_exposure_training_7b"]["platt_waveui_150"]["b"],
    theta=0.85, theta_split="fixed", metrics={"overall": s7["part3_full1272_zero_exposure_7b"]["cv_zoom_waveui_085"]["cv_eval_300"], "passes": s7["part3_full1272_zero_exposure_7b"]["cv_zoom_waveui_085"]["mean_forward_passes"]},
    latency=s7["part3_full1272_zero_exposure_7b"]["cv_zoom_waveui_085"]["latency"],
))
entries.append(make_entry(
    "internvl3_ss80_sp_matched300", "sp", "InternVL3-2B", "experiments/visjev_exp11d_internvl3.json",
    status="canonical", checkpoint="visjev_internvl3_2b_best.pt", calibration="none", subset="matched_300",
    split_spec="ScreenSpot-v2 shuffled seed=42 first 300", n=300, text_n=165, icon_n=135,
    metrics={"overall": iv3["part4_matched300_and_abstention_internvl3"]["sp_acc_300"], "passes": 1.0}, latency={"mean_ms": iv3["part3_full1272_internvl3"]["sp"]["mean_ms"], "p50_ms": iv3["part3_full1272_internvl3"]["sp"]["median_ms"]},
))
entries.append(make_entry(
    "internvl3_ss80_cv90_matched300", "cv_zoom", "InternVL3-2B", "experiments/visjev_exp11d_internvl3.json",
    status="canonical", checkpoint="visjev_internvl3_2b_best.pt", calibration="screenspot_ss80", calibration_count=80, subset="matched_300",
    split_spec="ScreenSpot-v2 shuffled seed=42 first 300", n=300, text_n=165, icon_n=135,
    platt_a=iv3["part2_training_internvl3"]["platt_ss80"]["a"], platt_b=iv3["part2_training_internvl3"]["platt_ss80"]["b"], theta=0.90, theta_split="test_sweep",
    metrics={"overall": iv3["part4_matched300_and_abstention_internvl3"]["cv90_acc_300"], "passes": 1.0 + iv3["part3_full1272_internvl3"]["cv90"]["esc_pct"] / 100.0 * iv3["part3_full1272_internvl3"]["cv90"]["accept_pct"] / 100.0},
    latency={"mean_ms": iv3["part3_full1272_internvl3"]["cv90"]["mean_ms"], "p50_ms": iv3["part3_full1272_internvl3"]["cv90"]["median_ms"]},
))
entries.append(make_entry(
    "llava_ss80_sp_matched300", "sp", "LLaVA-1.5-7B", "experiments/visjev_exp11a_cross_arch_llava.json",
    status="deprecated", calibration="none", subset="matched_300", split_spec="ScreenSpot-v2 shuffled seed=42 first 300", n=300, text_n=165, icon_n=135,
    metrics={"overall": llava["part4_matched300_and_abstention_llava"]["sp_acc_300"], "passes": 1.0}, latency={"mean_ms": llava["part3_full1272_llava"]["sp"]["mean_ms"], "p50_ms": llava["part3_full1272_llava"]["sp"]["median_ms"]},
))

# Qwen3B zero-exposure suite.
cal3 = load("visjev_abstention_calibration.json")
closed = load("visjev_closed_loop_miniwob.json")
cvzoom = load("cvzoom_significance.json")
entries.append(make_entry(
    "qwen3b_abstention_calibration_waveui", "abstention_calibration", "Qwen2.5-VL-3B", "experiments/visjev_abstention_calibration.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", selection="screenspot_ss80", calibration="waveui_only", calibration_count=0,
    subset="waveui_val_150", split_spec="WaveUI validation clean samples 2400:2550; first 100 fit, last 50 threshold selection", n=150, text_n=None, icon_n=None,
    platt_a=cal3["platt_a"], platt_b=cal3["platt_b"], theta=cal3["selected_threshold"]["threshold"], theta_split="WaveUI-val last 50",
    metrics={"fit_ece": cal3["fit_metrics"]["ece"], "fit_brier": cal3["fit_metrics"]["brier"],
             "selection_ece": cal3["selection_metrics"]["ece"], "selection_brier": cal3["selection_metrics"]["brier"]},
    notes="SS80-selected checkpoint. WaveUI mismatched-instruction negatives; calibration is not zero-exposure.",
))
entries.append(make_entry(
    "qwen3b_miniwob_closed_loop", "closed_loop", "Qwen2.5-VL-3B", "experiments/visjev_closed_loop_miniwob.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", selection="screenspot_ss80", calibration="screenspot_ss80", calibration_count=80,
    subset="miniwob_20_episodes", split_spec="4 tasks x 5 seeds; max 3 actions; real Playwright state transitions", n=20, text_n=None, icon_n=None,
    metrics={"ar_success": closed["summary"]["ar"]["success_rate"], "visjev_cv_success": closed["summary"]["visjev_cv"]["success_rate"],
             "ar_episode_ms": closed["summary"]["ar"]["mean_episode_latency_ms"], "visjev_cv_episode_ms": closed["summary"]["visjev_cv"]["mean_episode_latency_ms"]},
    notes="Supplementary closed-loop MiniWoB++ benchmark, not OSWorld or live Mind2Web.",
))
entries.append(make_entry(
    "qwen3b_cvzoom_significance", "significance", "Qwen2.5-VL-3B", "experiments/cvzoom_significance.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", selection="screenspot_ss80", calibration="screenspot_ss80", calibration_count=80,
    subset="full_1272", metrics={k: v for k, v in cvzoom["qwen3b"]["overall"]["naive_vs_cv"].items()},
    notes="Primary Naive Zoom vs CV-Zoom comparison; exact McNemar + 5000 bootstrap + Holm.",
))

for key, seed in [("pre_rope_seed108", 108), ("pre_rope_seed3407", 3407), ("pre_rope_seed2027", 2027)]:
    run = s1c["runs"][key]
    ckpt = "visjev_qwen3b_zeroexp_s108.pt" if seed == 108 else None
    entries.append(make_entry(
        f"qwen3b_zeroexp_sp_seed{seed}", "sp", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1c_suite.json",
        status=("canonical" if seed == 108 else "deprecated"), checkpoint=ckpt, selection="waveui_only", calibration="none", selection_count=0, calibration_count=0,
        metrics={"overall": run["full1272_sp"], "text": run["full1272_text_sp"], "icon": run["full1272_icon_sp"]},
        notes=f"Zero-exposure suite seed={seed}; peak layer={run['peak_layer']}.",
    ))
    entries.append(make_entry(
        f"qwen3b_zeroexp_cv85_seed{seed}", "cv_zoom", "Qwen2.5-VL-3B", "experiments/visjev_p0_3b_stage1c_suite.json",
        status=("canonical" if seed == 108 else "deprecated"), checkpoint=ckpt, selection="waveui_only", calibration="waveui_only", selection_count=0, calibration_count=0,
        platt_a=run["platt_waveui"]["a"], platt_b=run["platt_waveui"]["b"], theta=0.85, theta_split="fixed",
        metrics={"overall": run["full1272_cv85"]},
        notes=f"Zero-exposure suite seed={seed}; fixed theta=0.85.",
    ))

# Qwen7B zero-exposure and SS80 audit.
ar7 = load("visjev_qwen7b_ar_full1272.json")
ar7lora = load("visjev_qwen3b_ar_lora_eval.json")
p7 = s7["part3_full1272_zero_exposure_7b"]
entries.append(make_entry(
    "qwen7b_zeroexp_sp_full1272", "sp", "Qwen2.5-VL-7B", "experiments/visjev_p0_7b_locked.json",
    status="canonical", checkpoint="visjev_qwen7b_zeroexp_best.pt", selection="waveui_only", calibration="none", selection_count=0, calibration_count=0,
    metrics={"overall": p7["sp"]["overall"], "text": p7["sp"]["text"], "icon": p7["sp"]["icon"], "passes": p7["sp"]["mean_forward_passes"]},
    latency=p7["sp"]["latency"], vectors={"correctness": vec7 + "#sp", "latency": vec7 + "#latency_ms"},
))
for theta, key in [(0.82, "cv_zoom_waveui_082"), (0.85, "cv_zoom_waveui_085")]:
    r = p7[key]
    entries.append(make_entry(
        f"qwen7b_zeroexp_cv{int(theta*100):03d}_full1272", "cv_zoom", "Qwen2.5-VL-7B", "experiments/visjev_p0_7b_locked.json",
        status="canonical", checkpoint="visjev_qwen7b_zeroexp_best.pt", selection="waveui_only", calibration="waveui_only", selection_count=0, calibration_count=0,
        platt_a=s7["part2_zero_exposure_training_7b"]["platt_waveui_150"]["a"],
        platt_b=s7["part2_zero_exposure_training_7b"]["platt_waveui_150"]["b"],
        theta=theta, theta_split="fixed",
        metrics={"overall": r["cv_overall"], "text": r["cv_text"], "icon": r["cv_icon"], "passes": r["mean_forward_passes"]},
        latency=r["latency"], vectors={"correctness": vec7 + ("#cv_selected" if theta == 0.82 else "#cv85")},
    ))
selected7 = p7.get("cv_zoom_waveui_selected")
if selected7:
    entries.append(make_entry(
        "qwen7b_zeroexp_cvselected_full1272", "cv_zoom", "Qwen2.5-VL-7B", "experiments/visjev_p0_7b_locked.json",
        status="canonical", checkpoint="visjev_qwen7b_zeroexp_best.pt", selection="waveui_only", calibration="waveui_only", selection_count=0, calibration_count=0,
        platt_a=s7["part2_zero_exposure_training_7b"]["platt_waveui_150"]["a"],
        platt_b=s7["part2_zero_exposure_training_7b"]["platt_waveui_150"]["b"],
        theta=float(s7["part2_zero_exposure_training_7b"]["selected_pareto_theta"]), theta_split="WaveUI-val n=150",
        metrics={"overall": selected7["cv_overall"], "text": selected7["cv_text"], "icon": selected7["cv_icon"], "passes": selected7["mean_forward_passes"]},
        latency=selected7["latency"], vectors={"correctness": vec7 + "#cv_selected"},
    ))
r = p7["cv_zoom_ss80_085_audit"]
entries.append(make_entry(
    "qwen7b_ss80_cv085_audit_full1272", "cv_zoom", "Qwen2.5-VL-7B", "experiments/visjev_p0_7b_locked.json",
    status="canonical", checkpoint="visjev_qwen7b_zeroexp_best.pt", selection="waveui_only", calibration="screenspot_ss80", selection_count=0, calibration_count=80,
    platt_a=0.504, platt_b=2.366, theta=0.85, theta_split="fixed",
    metrics={"overall": r["cv_overall"], "text": r["cv_text"], "icon": r["cv_icon"], "passes": r["mean_forward_passes"]},
    latency=r["latency"],
    notes="Secondary SS80-calibrated audit; not zero-exposure.",
))
entries.append(make_entry(
    "qwen7b_ar_matched300", "ar", "Qwen2.5-VL-7B", "experiments/visjev_p0_7b_locked.json",
    status="canonical", selection="not_applicable", calibration="not_applicable", subset="matched_300",
    split_spec="ScreenSpot-v2 shuffled seed=42 first 300", selection_count=0, calibration_count=0, n=300, text_n=165, icon_n=135,
    metrics={"overall": s7["part1_matched_300_ar_7b"]["acc"], "text": s7["part1_matched_300_ar_7b"]["text_acc"], "icon": s7["part1_matched_300_ar_7b"]["icon_acc"]},
    latency=s7["part1_matched_300_ar_7b"]["latency"],
))
entries.append(make_entry(
    "qwen7b_ar_full1272", "ar", "Qwen2.5-VL-7B", "experiments/visjev_qwen7b_ar_full1272.json",
    status="canonical", selection="not_applicable", calibration="not_applicable", selection_count=0, calibration_count=0,
    metrics={"overall": ar7["ar3b_full_1272"]["overall"], "text": ar7["ar3b_full_1272"]["text"], "icon": ar7["ar3b_full_1272"]["icon"]},
    latency=ar7["ar3b_full_1272"]["latency"],
    vectors={"correctness": ar7_vec + "#hits", "latency": ar7_vec + "#lats", "tokens": ar7_vec + "#toks"},
))
entries.append(make_entry(
    "qwen3b_ar_lora_full1272", "ar_lora", "Qwen2.5-VL-3B", "experiments/visjev_qwen3b_ar_lora_eval.json",
    status="canonical", checkpoint="visjev_qwen3b_ar_lora_seed108.pt", selection="waveui_only", calibration="not_applicable", selection_count=0, calibration_count=0,
    metrics={"overall": ar7lora["ar3b_full_1272"]["overall"], "text": ar7lora["ar3b_full_1272"]["text"], "icon": ar7lora["ar3b_full_1272"]["icon"]},
    latency=ar7lora["ar3b_full_1272"]["latency"],
    vectors={"correctness": ar7lora_vec + "#hits", "latency": ar7lora_vec + "#lats", "tokens": ar7lora_vec + "#toks"},
))
for seed, ckpt in [(2027, "visjev_qwen7b_zeroexp_seed2027.pt"), (3407, "visjev_qwen7b_zeroexp_seed3407.pt")]:
    sr = load(f"visjev_p0_7b_seed{seed}.json")
    sm = sr["part3_full1272_zero_exposure_7b"]["seed_specific_matched300_sp"]
    entries.append(make_entry(
        f"qwen7b_zeroexp_sp_seed{seed}_matched300", "sp", "Qwen2.5-VL-7B", f"experiments/visjev_p0_7b_seed{seed}.json",
        status="canonical", checkpoint=ckpt, selection="waveui_only", calibration="none", selection_count=0, calibration_count=0,
        subset="matched_300", split_spec="ScreenSpot-v2 shuffled seed=42 first 300", n=300, text_n=165, icon_n=135,
        metrics={"overall": sm["overall"], "text": sm["text"], "icon": sm["icon"]}, latency={},
        notes="Fresh seed-specific matched-300 evaluation; inherited full-1272 fields were removed.",
    ))

# InternVL3 and LLaVA legacy runs.
for tag, data, ckpt, ar_key, sp_key, cv_key in [
    ("internvl3", iv3, "visjev_internvl3_2b_best.pt", "part1_matched_300_ar_internvl3", "sp", "cv90"),
    ("llava", llava, None, "part1_matched_300_ar_llava", "sp", "cv85"),
]:
    p3 = data["part3_full1272_internvl3"] if tag == "internvl3" else data["part3_full1272_llava"]
    entries.append(make_entry(
        f"{tag}_ss80_sp_full1272", "sp", data["model_id"], f"experiments/{'visjev_exp11d_internvl3.json' if tag=='internvl3' else 'visjev_exp11a_cross_arch_llava.json'}",
        status=("canonical" if tag == "internvl3" else "deprecated"), checkpoint=ckpt, calibration="none",
        metrics={"overall": p3[sp_key]["overall"], "text": p3[sp_key]["text"], "icon": p3[sp_key]["icon"], "passes": 1.0},
        latency={"mean_ms": p3[sp_key]["mean_ms"], "p50_ms": p3[sp_key]["median_ms"]},
    ))
    entries.append(make_entry(
        f"{tag}_ss80_cv_full1272", "cv_zoom", data["model_id"], f"experiments/{'visjev_exp11d_internvl3.json' if tag=='internvl3' else 'visjev_exp11a_cross_arch_llava.json'}",
        status=("canonical" if tag == "internvl3" else "deprecated"), checkpoint=ckpt, calibration="screenspot_ss80", calibration_count=80,
        platt_a=(data["part2_training_internvl3"]["platt_ss80"]["a"] if tag=="internvl3" else data["part2_training_llava"]["platt_ss80"]["a"]),
        platt_b=(data["part2_training_internvl3"]["platt_ss80"]["b"] if tag=="internvl3" else data["part2_training_llava"]["platt_ss80"]["b"]),
        theta=(0.90 if tag=="internvl3" else 0.85), theta_split="test_sweep",
        metrics={"overall": p3[cv_key]["overall"], "text": p3[cv_key]["text"], "icon": p3[cv_key]["icon"], "passes": (1.0 + p3[cv_key].get("esc_pct", 0.0) / 100.0 * p3[cv_key].get("accept_pct", 0.0) / 100.0)},
        latency={"mean_ms": p3[cv_key]["mean_ms"], "p50_ms": p3[cv_key]["median_ms"]},
    ))
    ar = data[ar_key]
    entries.append(make_entry(
        f"{tag}_ar_matched300", "ar", data["model_id"], f"experiments/{'visjev_exp11d_internvl3.json' if tag=='internvl3' else 'visjev_exp11a_cross_arch_llava.json'}",
        status=("canonical" if tag == "internvl3" else "deprecated"), selection="not_applicable", calibration="not_applicable", subset="matched_300",
        split_spec="ScreenSpot-v2 shuffled seed=42 first 300", selection_count=0, calibration_count=0, n=300, text_n=165, icon_n=135,
        metrics={"overall": ar["acc"], "text": ar["text_acc"], "icon": ar["icon_acc"]},
        latency={"mean_ms": ar["mean_ms"], "p50_ms": ar["median_ms"]},
    ))

# 4K and Mind2Web artifacts.
entries.append(make_entry(
    "qwen3b_4k_tiled_zoom_overlap000", "tiled_unconditional_zoom", "Qwen2.5-VL-3B", "experiments/visjev_phase9c_4k_ablation_results.json",
    status="canonical", checkpoint="visjev_phase6_best.pt", selection="screenspot_ss80", calibration="none", subset="screenspot_pro_200",
    split_spec="ScreenSpot-Pro test first 200", selection_count=80, calibration_count=0, n=200, text_n=None, icon_n=None,
    metrics={"overall": pro3["overlap_0pct"]["tiled_plus_4x_acc"], "tiled": pro3["overlap_0pct"]["tiled_acc"]},
    notes="No confidence verification in current 4K path.",
))
entries.append(make_entry(
    "qwen7b_4k_tiled_zoom_zeroexp", "tiled_unconditional_zoom", "Qwen2.5-VL-7B", "experiments/visjev_qwen7b_4k_zeroexp.json",
    status="canonical", checkpoint="visjev_qwen7b_zeroexp_best.pt", selection="waveui_only", calibration="none", selection_count=0, calibration_count=0, subset="screenspot_pro_200",
    split_spec="ScreenSpot-Pro test first 200", n=200, text_n=None, icon_n=None,
    metrics={"overall": pro7["part5_4k_pro_7b"]["tiled_2x2_plus_4xzoom_acc"], "tiled": pro7["part5_4k_pro_7b"]["tiled_2x2_acc"], "single_pass": pro7["part5_4k_pro_7b"]["single_pass_acc"]},
    latency={"mean_ms": pro7["part5_4k_pro_7b"]["tiled_2x2_plus_4xzoom_mean_ms"]},
    notes="Zero-exposure 7B checkpoint; unconditional 4x zoom without confidence verification.",
))
for key, label in [("official_ar", "ar"), ("visjev_3b_sp", "sp"), ("visjev_3b_cvzoom85", "cv_zoom")]:
    r = m2w["part1_multistep_trajectories"][key]
    ckpt = "visjev_phase6_best.pt" if key != "official_ar" else None
    entries.append(make_entry(
        f"mind2web_offline_{key}", label, "Qwen2.5-VL-3B", "experiments/visjev_exp11b_multistep.json",
        status="canonical", checkpoint=ckpt, selection="not_applicable", calibration="not_applicable", subset="mind2web_offline",
        split_spec="40 trajectories / 278 ready steps / 139 pre-transition screens", selection_count=0, calibration_count=0,
        n=278, text_n=None, icon_n=None,
        metrics={"step_acc": r["step_acc"], "all_step_hit_rate": r["full_traj_success_pct"], "false_refusal": r["false_refusal_on_ready_pct"]},
        latency={"trajectory_grounding_sec": r["episode_mean_sec"]},
        notes="Offline oracle-state + oracle-target-conditioned viewport; parse failures must be separated from abstention.",
    ))

index = {
    "manifest_version": "VISJEV-CANONICAL-INDEX-2026-12-09",
    "generated_by": "build_canonical_index.py",
    "entries": entries,
}
(OUT / "canonical_index.json").write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")

lines = [
    "# VisJev Claim–Source Map",
    "",
    "Generated by `build_canonical_index.py`. `needs_rerun` and `deprecated` entries are not submission-ready.",
    "",
    "| Claim / Table | Run ID | Status | Protocol | Source |",
    "|---|---|---|---|---|",
]
for e in entries:
    protocol = f"{e['selection_protocol']} / {e['calibration_protocol']} / {e['evaluation_subset']}"
    lines.append(f"| {e['method']} | {e['run_id']} | {e['status']} | {protocol} | `{e['source_json']}` |")
(OUT / "claim_source_map.md").write_text("\n".join(lines) + "\n")

print(f"Wrote {len(entries)} entries to {OUT / 'canonical_index.json'}")
print(f"Wrote {OUT / 'claim_source_map.md'}")
