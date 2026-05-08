#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _get(d: dict, path: list[str], default=None):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _fmt_num(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def summarize(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    diag = data.get("diagnostics") or {}

    mask = diag.get("mask") or {}
    hy = diag.get("hunyuan") or {}
    q = diag.get("quality") or {}
    vc_cap = hy.get("value_copy_capture_stats") or {}
    vc_app = hy.get("value_copy_apply_stats") or {}
    ctrl = hy.get("controller_alignment") or {}
    ctrl_dv = ctrl.get("denoise_vs_value_copy_token_masks") or {}
    ctrl_sb = ctrl.get("step_target_vs_base_edit_latent_masks") or {}
    risk_flags = hy.get("risk_flags") or []
    collector = hy.get("attention_collector") or {}
    reinit = hy.get("reinit_noise_stats") or {}

    keep_sum = vc_app.get("apply_keep_tokens_sum", 0) or 0
    tok_sum = vc_app.get("apply_tokens_total_sum", 0) or 0
    keep_ratio = (float(keep_sum) / float(tok_sum)) if tok_sum else None

    print(f"\n== {path.name} ==")
    print(f"engine: {data.get('engine', 'n/a')}")
    print(
        "mask:"
        f" mean_area_ratio={_fmt_num(mask.get('mean_area_ratio'))}"
        f" mean_temporal_iou={_fmt_num(mask.get('mean_temporal_iou'))}"
        f" nonzero_frames={_fmt_num(mask.get('nonzero_frames'))}/{_fmt_num(mask.get('frame_count'))}"
    )
    print(
        "coverage:"
        f" core={_fmt_num(hy.get('core_latent_mask_coverage'))}"
        f" assoc={_fmt_num(hy.get('associated_latent_mask_coverage'))}"
        f" base_edit={_fmt_num(hy.get('base_edit_mask_coverage'))}"
        f" keep_pre/post={_fmt_num(hy.get('keep_mask_coverage_pre_hard'))}/{_fmt_num(hy.get('keep_mask_coverage'))}"
        f" final_edit={_fmt_num(hy.get('final_edit_mask_coverage'))}"
    )
    copyback_leak = hy.get("copyback_keep_mask_effective_leak") or {}
    copyback_steps = hy.get("copyback_step_stats") or {}
    print(
        "value-copy config:"
        f" enabled={_fmt_num(hy.get('use_value_feature_copy'))}"
        f" mask_mode={_fmt_num(hy.get('value_copy_mask_mode'))}"
        f" steps={_fmt_num(hy.get('value_copy_step_count'))}"
        f" layers={_fmt_num(hy.get('value_copy_layer_count'))}"
        f" bank_entries={_fmt_num(hy.get('value_feature_bank_entries'))}"
        f"/{_fmt_num(hy.get('value_feature_bank_expected_entries'))}"
        f" bank_cov={_fmt_num(hy.get('value_feature_bank_coverage'))}"
    )
    print(
        "value-copy runtime:"
        f" capture_store={_fmt_num(vc_cap.get('capture_store'))}"
        f" apply_ref_hit={_fmt_num(vc_app.get('apply_ref_hit'))}"
        f" apply_ref_miss={_fmt_num(vc_app.get('apply_ref_miss'))}"
        f" keep_token_ratio={_fmt_num(keep_ratio)}"
        f" effective_rate={_fmt_num(hy.get('value_copy_effective_rate'))}"
        f" adaptive_gain={_fmt_num(hy.get('adaptive_mask_gain'))}"
    )
    print(
        "copyback:"
        f" enabled={_fmt_num(hy.get('use_latent_copyback'))}"
        f" hard_keep={_fmt_num(hy.get('copyback_keep_mask_hard'))}"
        f" keep_thr={_fmt_num(hy.get('copyback_keep_mask_threshold'))}"
        f" inside_keep_mean={_fmt_num(copyback_leak.get('inside_keep_mean'))}"
        f" outside_edit_mean={_fmt_num(copyback_leak.get('outside_edit_mean'))}"
        f" mean_step_scale={_fmt_num(copyback_steps.get('mean_step_scale'))}"
        f" mean_delta_l1={_fmt_num(copyback_steps.get('mean_delta_l1'))}"
    )
    print(
        "collector:"
        f" calls={_fmt_num(collector.get('call_count'))}"
        f" updates={_fmt_num(collector.get('total_updates'))}"
        f" assoc_updates={_fmt_num(collector.get('assoc_updates'))}"
        f" steps={_fmt_num(collector.get('collected_step_count'))}"
        f" qtok={_fmt_num(collector.get('query_token_count'))}"
        f" txttok={_fmt_num(collector.get('text_query_token_count'))}"
    )
    if reinit:
        print(
            "reinit:"
            f" mask_cov={_fmt_num(reinit.get('mask_coverage'))}"
            f" global_mu/sigma={_fmt_num(reinit.get('global_latent_mean'))}/{_fmt_num(reinit.get('global_latent_std'))}"
            f" masked_mu/sigma={_fmt_num(reinit.get('masked_latent_mean'))}/{_fmt_num(reinit.get('masked_latent_std'))}"
            f" masked_matched_mu/sigma={_fmt_num(reinit.get('masked_matched_random_mean'))}/{_fmt_num(reinit.get('masked_matched_random_std'))}"
            f" masked_delta_mu/sigma={_fmt_num(reinit.get('masked_mean_abs_delta_latent_vs_matched'))}/{_fmt_num(reinit.get('masked_std_abs_delta_latent_vs_matched'))}"
            f" masked_vs_global_mu/sigma={_fmt_num(reinit.get('masked_vs_global_latent_mean_abs_delta'))}/{_fmt_num(reinit.get('masked_vs_global_latent_std_abs_delta'))}"
        )
    print(
        "controller:"
        f" denoise_vs_value_iou={_fmt_num(ctrl_dv.get('mean_iou'))}"
        f" denoise_vs_value_absdiff={_fmt_num(ctrl_dv.get('mean_abs_diff'))}"
        f" denoise_only={_fmt_num(ctrl_dv.get('mean_a_only'))}"
        f" value_only={_fmt_num(ctrl_dv.get('mean_b_only'))}"
        f" step_vs_base_iou={_fmt_num(ctrl_sb.get('mean_iou'))}"
        f" step_vs_base_absdiff={_fmt_num(ctrl_sb.get('mean_abs_diff'))}"
    )
    print(
        "quality:"
        f" paper_metric={_fmt_num(q.get('paper_metric_name'))}"
        f" paper_score={_fmt_num(q.get('paper_metric_score'))}"
        f" temporal={_fmt_num(q.get('paper_metric_temporal_consistency'))}"
        f" coherence={_fmt_num(q.get('paper_metric_foreground_background_coherence'))}"
        f" dissimilarity={_fmt_num(q.get('paper_metric_source_dissimilarity'))}"
        f" removal_score={_fmt_num(q.get('removal_quality_score'))}"
        f" outside_psnr={_fmt_num(q.get('outside_psnr'))}"
        f" outside_ssim={_fmt_num(q.get('outside_ssim'))}"
        f" inside_psnr={_fmt_num(q.get('inside_psnr'))}"
        f" inside_src_resemblance={_fmt_num(q.get('inside_source_resemblance', q.get('inside_source_ssim')))}"
        f" center_psnr={_fmt_num(q.get('inside_center_psnr'))}"
        f" center_src_resemblance={_fmt_num(q.get('inside_center_source_resemblance', q.get('inside_center_source_ssim')))}"
        f" edge_psnr={_fmt_num(q.get('inside_edge_psnr'))}"
        f" edge_src_resemblance={_fmt_num(q.get('inside_edge_source_resemblance', q.get('inside_edge_source_ssim')))}"
        f" seam={_fmt_num(q.get('boundary_seam_error'))}"
        f" block16={_fmt_num(q.get('inside_blockiness_16'))}"
        f" center_block16={_fmt_num(q.get('inside_center_blockiness_16'))}"
        f" center_luma_gap={_fmt_num(q.get('inside_center_luma_gap'))}"
        f" center_luma_abs_gap={_fmt_num(q.get('inside_center_luma_abs_gap'))}"
        f" center_rgb_abs_gap={_fmt_num(q.get('inside_center_rgb_abs_gap'))}"
        f" hf_ratio={_fmt_num(q.get('inside_hf_ratio'))}"
        f" center_hf_ratio={_fmt_num(q.get('inside_center_hf_ratio'))}"
        f" flicker_in/center/edge/out={_fmt_num(q.get('temporal_flicker_inside'))}/{_fmt_num(q.get('temporal_flicker_inside_center'))}/{_fmt_num(q.get('temporal_flicker_inside_edge'))}/{_fmt_num(q.get('temporal_flicker_outside'))}"
    )
    print(f"risk_flags: {', '.join(risk_flags) if risk_flags else 'none'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Object-Wiper run diagnostics from metadata JSON files.")
    parser.add_argument("metadata", nargs="+", help="One or more metadata JSON files under outputs/")
    args = parser.parse_args()

    for item in args.metadata:
        path = Path(item)
        if not path.exists():
            print(f"\n== {item} ==")
            print("missing file")
            continue
        summarize(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
