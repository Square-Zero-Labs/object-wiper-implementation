#!/usr/bin/env python3
"""
Fast local preflight checks for Hunyuan object-wiper settings.

This script does NOT run model inference. It validates:
1) Implementation configuration in modal_app.py.
2) Value-feature copy mechanics using synthetic tensors only.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import sys
from pathlib import Path

import torch


def _resolve_static_expr(node: ast.AST, bindings: dict[str, object]) -> object:
    if isinstance(node, ast.Name):
        if node.id not in bindings:
            raise RuntimeError(f"Unsupported unresolved name in modal_app.py AST: {node.id}")
        return bindings[node.id]
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "dict":
            if len(node.args) == 1 and not node.keywords:
                base = _resolve_static_expr(node.args[0], bindings)
                if not isinstance(base, dict):
                    raise RuntimeError("dict(...) AST helper expected a dict source")
                return dict(base)
            raise RuntimeError("Unsupported dict(...) call shape in modal_app.py AST")
    if isinstance(node, ast.Dict):
        return {
            _resolve_static_expr(key, bindings): _resolve_static_expr(value, bindings)
            for key, value in zip(node.keys, node.values)
        }
    if isinstance(node, ast.Tuple):
        return tuple(_resolve_static_expr(elt, bindings) for elt in node.elts)
    if isinstance(node, ast.List):
        return [_resolve_static_expr(elt, bindings) for elt in node.elts]
    return ast.literal_eval(node)


def _load_object_wiper_config(modal_app_path: Path) -> dict:
    tree = ast.parse(modal_app_path.read_text(encoding="utf-8"), filename=str(modal_app_path))
    bindings: dict[str, object] = {}
    relevant_names = {"OBJECT_WIPER_CONFIG"}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in relevant_names:
                    bindings[target.id] = _resolve_static_expr(node.value, bindings)
                    value = bindings[target.id]
                    if not isinstance(value, dict):
                        raise RuntimeError("OBJECT_WIPER_CONFIG did not resolve to a dict")
                    return value
        if isinstance(node, ast.AnnAssign):
            target = node.target
            if isinstance(target, ast.Name) and target.id in relevant_names and node.value is not None:
                bindings[target.id] = _resolve_static_expr(node.value, bindings)
                value = bindings[target.id]
                if not isinstance(value, dict):
                    raise RuntimeError("OBJECT_WIPER_CONFIG did not resolve to a dict")
                return value
    raise RuntimeError("Could not find OBJECT_WIPER_CONFIG in modal_app.py")


def _load_attention_module(attention_path: Path):
    spec = importlib.util.spec_from_file_location("ow_attenion_module", attention_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec for {attention_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _assert(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def _run_value_copy_mechanics_check(attn_mod) -> None:
    # Synthetic value tensors (B, S, H, D)
    batch = 1
    img_kv_len = 8
    heads = 2
    dim = 4

    torch.manual_seed(0)
    captured_v = torch.randn(batch, img_kv_len, heads, dim, dtype=torch.float32)
    feature_bank: dict[tuple[int, int], torch.Tensor] = {}

    # Capture on layer=40, step=10.
    capture_control = {
        "mode": "capture",
        "layer_ids": [40],
        "step_ids": [10],
        "step_tolerance": 0,
        "feature_bank": feature_bank,
    }
    attn_mod.set_object_wiper_layer_id(40)
    attn_mod.set_object_wiper_diffusion_step(10)
    _ = attn_mod._apply_object_wiper_value_feature_control(
        v_bsad=captured_v,
        img_kv_len=img_kv_len,
        control=capture_control,
    )
    _assert((40, 10) in feature_bank, "Capture failed: missing feature bank key (40, 10)")
    _assert(feature_bank[(40, 10)].dim() == 4, "Capture failed: expected per-head value tensor rank 4 [B,S,H,D]")
    _assert(
        int(feature_bank[(40, 10)].shape[2]) == heads,
        f"Capture failed: expected {heads} heads in stored value features",
    )

    # Apply with mirrored step mapping: step=14, total_steps=25 => slot_step=10.
    # First two tokens are edit-region (must not be overwritten by background copy).
    apply_input = torch.full_like(captured_v, -3.0)
    edit_mask = torch.zeros(img_kv_len, dtype=torch.bool)
    edit_mask[:2] = True
    apply_control = {
        "mode": "apply",
        "layer_ids": [40],
        "step_ids": [10],
        "step_tolerance": 0,
        "mirror_step_index": True,
        "total_steps": 25,
        "feature_bank": feature_bank,
        "token_masks": edit_mask,
        "blend": 1.0,
        "use_nearest_step": False,
    }
    attn_mod.set_object_wiper_layer_id(40)
    attn_mod.set_object_wiper_diffusion_step(14)
    applied = attn_mod._apply_object_wiper_value_feature_control(
        v_bsad=apply_input,
        img_kv_len=img_kv_len,
        control=apply_control,
    )

    ref = feature_bank[(40, 10)].to(dtype=applied.dtype, device=applied.device)
    if ref.dim() == 3:
        ref_heads = ref.unsqueeze(2).expand(-1, -1, heads, -1)
    else:
        ref_heads = ref

    # Keep/background tokens (index >=2) should copy from captured reference.
    _assert(
        torch.allclose(applied[:, 2:, :, :], ref_heads[:, 2:, :, :], atol=1e-6, rtol=1e-6),
        "Apply failed: keep/background tokens were not copied from feature bank",
    )
    # Edit tokens should remain untouched by background copy.
    _assert(
        torch.allclose(applied[:, :2, :, :], apply_input[:, :2, :, :], atol=1e-6, rtol=1e-6),
        "Apply failed: edit/foreground tokens were unexpectedly overwritten",
    )


def _run_source_logic_checks(root: Path) -> None:
    attention_src = (root / "hunyuan-video" / "hyvideo" / "modules" / "attenion.py").read_text(encoding="utf-8")
    editor_src = (root / "hunyuan-video" / "hyvideo" / "object_wiper_hunyuan.py").read_text(encoding="utf-8")

    _assert(
        "v_bsad[:, :img_kv_len, :, :].mean(dim=2)" not in attention_src,
        "Value-copy still averages heads during capture; expected per-head storage",
    )
    _assert(
        "step_restrict_token = core_token_mask.to(dtype=core_token_mask.dtype)" in editor_src,
        "Core restriction wiring missing: expected restrict_attention_to_core_mask to use core token mask",
    )
    _assert(
        "copyback_keep_mask_hard" in editor_src,
        "Copyback keep-mask hardening controls missing in editor implementation",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run no-inference preflight checks for Object Wiper.")
    parser.add_argument(
        "--root",
        default=".",
        help="Project root directory containing modal_app.py and hunyuan-video/.",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    modal_app_path = root / "modal_app.py"
    attention_path = root / "hunyuan-video" / "hyvideo" / "modules" / "attenion.py"

    config = _load_object_wiper_config(modal_app_path)
    _assert(bool(config.get("use_value_feature_copy")), "Object Wiper should enable value-feature copy")
    _assert(bool(config.get("use_direct_attention_scaling")), "Object Wiper should enable direct attention scaling")
    _assert(bool(config.get("use_associated_effect_mask")), "Object Wiper should enable associated-effect masking")
    _assert(int(config.get("value_copy_num_steps", -1)) == 15, "Object Wiper should use value_copy_num_steps=15")
    _assert(int(config.get("value_copy_num_layers", -1)) == 20, "Object Wiper should use value_copy_num_layers=20")
    _assert(float(config.get("value_copy_blend", -1.0)) == 1.0, "Object Wiper should use value_copy_blend=1.0")
    _assert(
        str(config.get("value_copy_mask_mode", "")).lower() == "per_step",
        "Object Wiper should use per_step value-copy token masks",
    )
    _assert(int(config.get("adaptive_mask_num_steps", -1)) == 15, "Object Wiper should use adaptive_mask_num_steps=15")
    _assert(
        not bool(config.get("adaptive_gate_to_proposal_envelope", False)),
        "Object Wiper should keep proposal-envelope adaptive gating disabled",
    )
    _assert(
        int(config.get("adaptive_proposal_dilate_tokens", -1)) == 1,
        "Object Wiper should use adaptive_proposal_dilate_tokens=1",
    )
    _assert(
        int(config.get("inversion_attention_scale_steps", -1)) == 10,
        "Object Wiper should use inversion_attention_scale_steps=10",
    )
    _assert(
        int(config.get("denoise_attention_scale_steps", -1)) == 10,
        "Object Wiper should use denoise_attention_scale_steps=10",
    )
    _assert(float(config.get("attention_scale_c", -1.0)) == 0.8, "Object Wiper should use attention_scale_c=0.8")
    _assert(float(config.get("attention_scale_b", -1.0)) == 1.2, "Object Wiper should use attention_scale_b=1.2")
    _assert(not bool(config.get("restrict_attention_to_core_mask")), "Object Wiper should not hard-restrict to the core mask")
    _assert(not bool(config.get("use_latent_copyback")), "Object Wiper should keep latent copyback disabled")
    _assert(not bool(config.get("copyback_keep_mask_hard")), "Object Wiper should keep hard copyback masking disabled")
    _assert(not bool(config.get("apply_final_source_blend")), "Object Wiper should keep final source blend disabled")

    attn_mod = _load_attention_module(attention_path)
    _run_value_copy_mechanics_check(attn_mod)
    _run_source_logic_checks(root)

    print("Object Wiper preflight OK")
    print(
        "value_copy:"
        f" enabled={bool(config.get('use_value_feature_copy'))}"
        f" steps={config.get('value_copy_num_steps')}"
        f" layers={config.get('value_copy_num_layers')}"
        f" blend={config.get('value_copy_blend')}"
        f" mask_mode={config.get('value_copy_mask_mode')}"
    )
    print(f"restrict_attention_to_core_mask={bool(config.get('restrict_attention_to_core_mask'))}")
    print(
        "copyback:"
        f" enabled={bool(config.get('use_latent_copyback'))}"
        f" hard_keep={bool(config.get('copyback_keep_mask_hard'))}"
        f" keep_thr={config.get('copyback_keep_mask_threshold')}"
        f" final_blend={bool(config.get('apply_final_source_blend'))}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as err:
        print(f"Preflight FAILED: {err}", file=sys.stderr)
        raise SystemExit(1)
