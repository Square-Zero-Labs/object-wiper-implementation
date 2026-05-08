from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from hyvideo.diffusion.schedulers import FlowMatchDiscreteScheduler
from hyvideo.modules.attenion import (
    clear_object_wiper_attention_control,
    clear_associated_effect_collector,
    clear_object_wiper_value_feature_control,
    set_object_wiper_attention_control,
    set_object_wiper_diffusion_step,
    set_object_wiper_value_feature_control,
    set_associated_effect_collector,
)
from hyvideo.object_wiper_attention import AssociatedEffectAttentionCollector


class HunyuanObjectWiperEditor:
    """
    Hunyuan-backed Object-WIPER step-1 implementation:
    1) RF inversion of source video latent to structured noise.
    2) Reinitialize masked latent tokens with Gaussian noise.
    3) RF denoising pass to reconstruct edited video.

    The editor uses the propagated object mask plus optional attention-derived
    associated-effect masks to guide latent editing and background preservation.
    """

    def __init__(
        self,
        *,
        hunyuan_sampler,
        rf_steps: int = 25,
        inversion_cfg: float = 1.0,
        denoise_cfg: float = 5.0,
        flow_shift: float = 7.0,
        attention_scale_steps: int = 8,
        attention_scale_min: float = 0.35,
        use_direct_attention_scaling: bool = True,
        inversion_attention_scale_steps: int = 10,
        denoise_attention_scale_steps: int = 10,
        attention_scale_c: float = 0.8,
        attention_scale_b: float = 1.2,
        attention_scale_exclude_text_queries: bool = False,
        associated_effect_dilate_latent: int = 0,
        associated_effect_collect_every: int = 12,
        associated_effect_max_calls: int = 192,
        associated_effect_max_heads: int = 4,
        associated_effect_query_tokens: int = 256,
        associated_effect_quantile: float = 0.999,
        associated_effect_min_extra_tokens: int = 2,
        associated_effect_max_extra_ratio: float = 0.003,
        associated_effect_locality_radius_tokens: int = 4,
        associated_effect_spatial_smooth_radius: int = 0,
        associated_effect_assoc_mode: str = "text_or_two_hop",
        associated_effect_final_threshold_scale: float = 1.0,
        explicit_object_query_terms: tuple[str, ...] = (),
        explicit_effect_query_terms: tuple[str, ...] = (),
        adaptive_mask_quantile: float = 0.97,
        adaptive_mask_threshold_scale: float = 1.0,
        adaptive_mask_min_extra_tokens: int = 24,
        adaptive_mask_max_extra_ratio: float = 0.02,
        adaptive_mask_locality_radius_tokens: int = 6,
        adaptive_mask_spatial_smooth_radius: int = 1,
        adaptive_post_connect_to_core: bool = False,
        adaptive_gate_to_proposal_envelope: bool = False,
        adaptive_proposal_dilate_tokens: int = 1,
        associated_effect_step_ids: tuple[int, ...] = (6, 7, 10),
        use_associated_effect_mask: bool = True,
        preserve_outside_core_mask: bool = True,
        restrict_attention_to_core_mask: bool = False,
        use_latent_copyback: bool = True,
        use_value_feature_copy: bool = True,
        value_copy_num_layers: int = 20,
        value_copy_num_steps: int = 15,
        value_copy_blend: float = 1.0,
        value_copy_blend_late_after_step: int = -1,
        value_copy_blend_late_value: float | None = None,
        value_copy_blend_late_local_after_step: int = -1,
        value_copy_blend_late_local_value: float | None = None,
        value_copy_blend_late_local_spatial_radius: int = 0,
        value_copy_blend_late_local_mode: str = "dilate",
        value_copy_mask_mode: str = "cumulative",
        value_copy_step_tolerance: int = 0,
        value_copy_store_device: str = "gpu",
        adaptive_mask_num_steps: int = 15,
        use_union_reinit_mask: bool = True,
        union_mask_early_step_ratio: float = 0.35,
        union_mask_min_early_steps: int = 4,
        copyback_use_per_step_edit_masks: bool = False,
        preserve_full_edit_region_on_restore: bool = False,
        value_copy_exclude_ae_only_after_step: int = -1,
        copyback_keep_mask_hard: bool = False,
        copyback_keep_mask_threshold: float = 0.95,
        reinit_random_noise_ratio: float = 1.0,
        core_reinit_ratio: float | None = None,
        ae_reinit_ratio: float | None = None,
        core_context_blend: float = 0.0,
        core_context_fill_iterations: int = 24,
        latent_mask_token_threshold: float = 0.25,
        latent_mask_feather_radius: int = 1,
        apply_final_source_blend: bool = False,
        final_edit_mask_strategy: str = "union_all_steps",
        final_edit_mask_late_steps: int = 3,
        final_blend_hard_mask: bool = False,
        final_blend_mask_threshold: float = 0.5,
        final_blend_feather_radius: int = 2,
        apply_final_pixel_source_composite: bool = False,
        final_pixel_composite_mask_source: str = "final_edit",
        final_pixel_composite_mode: str = "gaussian",
        final_pixel_composite_expand_radius: int = 0,
        final_pixel_composite_hard_mask: bool = False,
        final_pixel_composite_mask_threshold: float = 0.5,
        final_pixel_composite_feather_radius: int = 12,
        final_pixel_composite_rect_top_ratio: float = 0.0,
        final_pixel_temporal_collapse_enabled: bool = False,
        final_pixel_temporal_collapse_distance_radius: int = 0,
        final_pixel_temporal_collapse_ratio_threshold: float = 1.25,
        final_pixel_temporal_collapse_ratio_span: float = 0.5,
        final_pixel_temporal_collapse_abs_margin: float = 0.01,
        final_pixel_temporal_collapse_blur_radius: int = 0,
        final_pixel_temporal_collapse_hard_lock: bool = False,
        final_pixel_temporal_collapse_hard_threshold: float = 0.25,
        final_pixel_component_cleanup_enabled: bool = False,
        final_pixel_component_cleanup_anchor_expand_radius: int = 0,
        final_pixel_component_cleanup_max_distance: int = 0,
        final_pixel_component_cleanup_min_area: int = 0,
        inversion_sigma_mode: str = "complement",
    ):
        self.sampler = hunyuan_sampler
        self.pipeline = hunyuan_sampler.pipeline
        self.vae = hunyuan_sampler.vae
        self.args = hunyuan_sampler.args
        self.device = torch.device(hunyuan_sampler.device if torch.cuda.is_available() else "cpu")
        self.rf_steps = int(rf_steps)
        self.inversion_cfg = float(inversion_cfg)
        self.denoise_cfg = float(denoise_cfg)
        self.flow_shift = float(flow_shift)
        self.inversion_sigma_mode = str(inversion_sigma_mode)
        self.attention_scale_steps = max(0, int(attention_scale_steps))
        self.attention_scale_min = float(max(0.0, min(1.0, attention_scale_min)))
        self.use_direct_attention_scaling = bool(use_direct_attention_scaling)
        self.inversion_attention_scale_steps = max(0, int(inversion_attention_scale_steps))
        self.denoise_attention_scale_steps = max(0, int(denoise_attention_scale_steps))
        self.attention_scale_c = float(max(0.0, attention_scale_c))
        self.attention_scale_b = float(max(0.0, attention_scale_b))
        self.attention_scale_exclude_text_queries = bool(attention_scale_exclude_text_queries)
        self.associated_effect_dilate_latent = max(0, int(associated_effect_dilate_latent))
        self.associated_effect_collect_every = max(1, int(associated_effect_collect_every))
        self.associated_effect_max_calls = max(1, int(associated_effect_max_calls))
        self.associated_effect_max_heads = 0 if int(associated_effect_max_heads) <= 0 else int(associated_effect_max_heads)
        self.associated_effect_query_tokens = 0 if int(associated_effect_query_tokens) <= 0 else int(associated_effect_query_tokens)
        self.associated_effect_quantile = float(max(0.0, min(1.0, associated_effect_quantile)))
        self.associated_effect_min_extra_tokens = max(0, int(associated_effect_min_extra_tokens))
        self.associated_effect_max_extra_ratio = float(max(0.0, min(1.0, associated_effect_max_extra_ratio)))
        self.associated_effect_locality_radius_tokens = max(0, int(associated_effect_locality_radius_tokens))
        self.associated_effect_spatial_smooth_radius = max(0, int(associated_effect_spatial_smooth_radius))
        self.associated_effect_final_threshold_scale = float(max(0.0, associated_effect_final_threshold_scale))
        self.explicit_object_query_terms = self._normalize_query_terms(explicit_object_query_terms)
        self.explicit_effect_query_terms = self._normalize_query_terms(explicit_effect_query_terms)
        assoc_mode = str(associated_effect_assoc_mode or "text_or_two_hop").strip().lower()
        if assoc_mode not in {"text_or_two_hop", "direct_object_1hop", "text_or_two_hop_plus_1hop"}:
            raise ValueError(
                "associated_effect_assoc_mode must be 'text_or_two_hop', "
                f"'direct_object_1hop', or 'text_or_two_hop_plus_1hop'; got '{associated_effect_assoc_mode}'"
            )
        self.associated_effect_assoc_mode = assoc_mode
        self.adaptive_mask_quantile = float(max(0.0, min(1.0, adaptive_mask_quantile)))
        self.adaptive_mask_threshold_scale = float(max(0.0, adaptive_mask_threshold_scale))
        self.adaptive_mask_min_extra_tokens = max(0, int(adaptive_mask_min_extra_tokens))
        self.adaptive_mask_max_extra_ratio = float(max(0.0, min(1.0, adaptive_mask_max_extra_ratio)))
        self.adaptive_mask_locality_radius_tokens = max(0, int(adaptive_mask_locality_radius_tokens))
        self.adaptive_mask_spatial_smooth_radius = max(0, int(adaptive_mask_spatial_smooth_radius))
        self.adaptive_post_connect_to_core = bool(adaptive_post_connect_to_core)
        self.adaptive_gate_to_proposal_envelope = bool(adaptive_gate_to_proposal_envelope)
        self.adaptive_proposal_dilate_tokens = max(0, int(adaptive_proposal_dilate_tokens))
        self.associated_effect_step_ids = tuple(sorted({int(s) for s in associated_effect_step_ids if int(s) >= 0}))
        self.use_associated_effect_mask = bool(use_associated_effect_mask)
        self.preserve_outside_core_mask = bool(preserve_outside_core_mask)
        self.restrict_attention_to_core_mask = bool(restrict_attention_to_core_mask)
        self.use_latent_copyback = bool(use_latent_copyback)
        self.use_value_feature_copy = bool(use_value_feature_copy)
        self.value_copy_num_layers = max(0, int(value_copy_num_layers))
        self.value_copy_num_steps = max(0, int(value_copy_num_steps))
        self.value_copy_blend = float(max(0.0, min(1.0, value_copy_blend)))
        self.value_copy_blend_late_after_step = max(-1, int(value_copy_blend_late_after_step))
        self.value_copy_blend_late_value = (
            None
            if value_copy_blend_late_value is None
            else float(max(0.0, min(1.0, value_copy_blend_late_value)))
        )
        self.value_copy_blend_late_local_after_step = max(-1, int(value_copy_blend_late_local_after_step))
        self.value_copy_blend_late_local_value = (
            None
            if value_copy_blend_late_local_value is None
            else float(max(0.0, min(1.0, value_copy_blend_late_local_value)))
        )
        self.value_copy_blend_late_local_spatial_radius = max(0, int(value_copy_blend_late_local_spatial_radius))
        late_local_mode = str(value_copy_blend_late_local_mode or "dilate").strip().lower()
        if late_local_mode not in {"dilate", "interior_erode", "interior_gradient"}:
            raise ValueError(
                "value_copy_blend_late_local_mode must be 'dilate', 'interior_erode', or 'interior_gradient'; "
                f"got '{value_copy_blend_late_local_mode}'"
            )
        self.value_copy_blend_late_local_mode = late_local_mode
        value_copy_mode = str(value_copy_mask_mode or "cumulative").strip().lower()
        if value_copy_mode not in {"cumulative", "per_step"}:
            raise ValueError(
                f"value_copy_mask_mode must be 'cumulative' or 'per_step'; got '{value_copy_mask_mode}'"
            )
        self.value_copy_mask_mode = value_copy_mode
        self.value_copy_step_tolerance = max(0, int(value_copy_step_tolerance))
        store_device = str(value_copy_store_device or "gpu").strip().lower()
        if store_device not in {"gpu", "cpu"}:
            raise ValueError(
                f"value_copy_store_device must be 'gpu' or 'cpu'; got '{value_copy_store_device}'"
            )
        self.value_copy_store_device = store_device
        self.adaptive_mask_num_steps = max(1, int(adaptive_mask_num_steps))
        self.use_union_reinit_mask = bool(use_union_reinit_mask)
        self.union_mask_early_step_ratio = float(max(0.0, min(1.0, union_mask_early_step_ratio)))
        self.union_mask_min_early_steps = max(0, int(union_mask_min_early_steps))
        self.copyback_use_per_step_edit_masks = bool(copyback_use_per_step_edit_masks)
        self.preserve_full_edit_region_on_restore = bool(preserve_full_edit_region_on_restore)
        self.value_copy_exclude_ae_only_after_step = max(-1, int(value_copy_exclude_ae_only_after_step))
        self.copyback_keep_mask_hard = bool(copyback_keep_mask_hard)
        self.copyback_keep_mask_threshold = float(max(0.0, min(1.0, copyback_keep_mask_threshold)))
        self.reinit_random_noise_ratio = float(max(0.0, min(1.0, reinit_random_noise_ratio)))
        self.core_reinit_ratio = (
            None
            if core_reinit_ratio is None
            else float(max(0.0, min(1.0, float(core_reinit_ratio))))
        )
        self.ae_reinit_ratio = (
            None
            if ae_reinit_ratio is None
            else float(max(0.0, min(1.0, float(ae_reinit_ratio))))
        )
        self.core_context_blend = float(max(0.0, min(1.0, core_context_blend)))
        self.core_context_fill_iterations = max(1, int(core_context_fill_iterations))
        self.latent_mask_token_threshold = float(max(0.0, min(1.0, latent_mask_token_threshold)))
        self.latent_mask_feather_radius = max(0, int(latent_mask_feather_radius))
        self.apply_final_source_blend = bool(apply_final_source_blend)
        final_mask_strategy = str(final_edit_mask_strategy or "union_all_steps").strip().lower()
        if final_mask_strategy not in {"union_all_steps", "last_step_plus_ae", "late_step_union_plus_ae"}:
            raise ValueError(
                "final_edit_mask_strategy must be one of "
                f"'union_all_steps', 'last_step_plus_ae', or 'late_step_union_plus_ae'; got '{final_edit_mask_strategy}'"
            )
        self.final_edit_mask_strategy = final_mask_strategy
        self.final_edit_mask_late_steps = max(1, int(final_edit_mask_late_steps))
        self.final_blend_hard_mask = bool(final_blend_hard_mask)
        self.final_blend_mask_threshold = float(max(0.0, min(1.0, final_blend_mask_threshold)))
        self.final_blend_feather_radius = max(0, int(final_blend_feather_radius))
        self.apply_final_pixel_source_composite = bool(apply_final_pixel_source_composite)
        pixel_mask_source = str(final_pixel_composite_mask_source or "final_edit").strip().lower()
        if pixel_mask_source not in {"final_edit", "associated_pre_dilate", "associated_post_dilate", "core"}:
            raise ValueError(
                "final_pixel_composite_mask_source must be one of "
                f"'final_edit', 'associated_pre_dilate', 'associated_post_dilate', or 'core'; got '{final_pixel_composite_mask_source}'"
            )
        self.final_pixel_composite_mask_source = pixel_mask_source
        pixel_mode = str(final_pixel_composite_mode or "gaussian").strip().lower()
        if pixel_mode not in {"gaussian", "distance_band", "local_band_lock", "top_rect_source_lock"}:
            raise ValueError(
                "final_pixel_composite_mode must be one of "
                f"'gaussian', 'distance_band', 'local_band_lock', or 'top_rect_source_lock'; got '{final_pixel_composite_mode}'"
            )
        self.final_pixel_composite_mode = pixel_mode
        self.final_pixel_composite_expand_radius = max(0, int(final_pixel_composite_expand_radius))
        self.final_pixel_composite_hard_mask = bool(final_pixel_composite_hard_mask)
        self.final_pixel_composite_mask_threshold = float(max(0.0, min(1.0, final_pixel_composite_mask_threshold)))
        self.final_pixel_composite_feather_radius = max(0, int(final_pixel_composite_feather_radius))
        self.final_pixel_composite_rect_top_ratio = float(max(0.0, min(1.0, final_pixel_composite_rect_top_ratio)))
        self.final_pixel_temporal_collapse_enabled = bool(final_pixel_temporal_collapse_enabled)
        self.final_pixel_temporal_collapse_distance_radius = max(0, int(final_pixel_temporal_collapse_distance_radius))
        self.final_pixel_temporal_collapse_ratio_threshold = float(max(0.0, final_pixel_temporal_collapse_ratio_threshold))
        self.final_pixel_temporal_collapse_ratio_span = float(max(1e-6, final_pixel_temporal_collapse_ratio_span))
        self.final_pixel_temporal_collapse_abs_margin = float(max(0.0, final_pixel_temporal_collapse_abs_margin))
        self.final_pixel_temporal_collapse_blur_radius = max(0, int(final_pixel_temporal_collapse_blur_radius))
        self.final_pixel_temporal_collapse_hard_lock = bool(final_pixel_temporal_collapse_hard_lock)
        self.final_pixel_temporal_collapse_hard_threshold = float(
            max(0.0, min(1.0, final_pixel_temporal_collapse_hard_threshold))
        )
        self.final_pixel_component_cleanup_enabled = bool(final_pixel_component_cleanup_enabled)
        self.final_pixel_component_cleanup_anchor_expand_radius = max(
            0, int(final_pixel_component_cleanup_anchor_expand_radius)
        )
        self.final_pixel_component_cleanup_max_distance = max(0, int(final_pixel_component_cleanup_max_distance))
        self.final_pixel_component_cleanup_min_area = max(0, int(final_pixel_component_cleanup_min_area))
        self.last_diagnostics: dict[str, object] = {}

        self.vae.eval()
        if hasattr(self.vae, "enable_tiling"):
            self.vae.enable_tiling()

    def get_last_diagnostics(self) -> dict[str, object]:
        return dict(self.last_diagnostics)

    @staticmethod
    def _compact_diagnostics_for_production(diagnostics: dict[str, object]) -> dict[str, object]:
        heavy_suffixes = ("_exact", "_steps", "_schedule_values", "_runtime")
        heavy_keys = {
            "associated_effect_visual_diagnostics",
            "final_fused_foreground_token_mask",
            "diagnostic_exact_step_indices",
            "controller_conflict_token_schedule_values",
            "controller_value_only_token_schedule_values",
            "value_copy_apply_coverage_by_step",
            "value_copy_blend_schedule_values",
        }
        compact: dict[str, object] = {}
        for key, value in diagnostics.items():
            if key in heavy_keys or key.endswith(heavy_suffixes):
                continue
            compact[key] = value
        compact["diagnostics_detail"] = "production"
        return compact

    @staticmethod
    def _normalize_query_terms(terms: tuple[str, ...] | list[str] | None) -> list[str]:
        if not terms:
            return []
        out: list[str] = []
        seen: set[str] = set()
        for term in terms:
            normalized = re.sub(r"[^a-z0-9]+", "", str(term or "").strip().lower())
            if len(normalized) < 3 or normalized in seen:
                continue
            seen.add(normalized)
            out.append(normalized)
        return out

    def _mask_coverage(self, mask: torch.Tensor) -> float:
        if mask is None or mask.numel() == 0:
            return 0.0
        return float(mask.detach().float().mean().item())

    def _summarize_mask_schedule(self, masks: list[torch.Tensor]) -> dict[str, float]:
        if not masks:
            return {"count": 0, "first": 0.0, "mid": 0.0, "last": 0.0, "mean": 0.0}
        values = [self._mask_coverage(m) for m in masks]
        mid = len(values) // 2
        return {
            "count": int(len(values)),
            "first": float(values[0]),
            "mid": float(values[mid]),
            "last": float(values[-1]),
            "mean": float(sum(values) / len(values)),
        }

    def _mask_schedule_values(self, masks: list[torch.Tensor]) -> list[float]:
        return [float(self._mask_coverage(m)) for m in masks]

    def _summarize_scalar_values(self, values: list[float]) -> dict[str, float]:
        if not values:
            return {"count": 0, "first": 0.0, "mid": 0.0, "last": 0.0, "mean": 0.0, "max": 0.0}
        mid = len(values) // 2
        return {
            "count": int(len(values)),
            "first": float(values[0]),
            "mid": float(values[mid]),
            "last": float(values[-1]),
            "mean": float(sum(values) / len(values)),
            "max": float(max(values)),
        }

    def _normalize_stats_tree(self, value):
        if isinstance(value, dict):
            return {str(k): self._normalize_stats_tree(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._normalize_stats_tree(v) for v in value]
        if isinstance(value, tuple):
            return [self._normalize_stats_tree(v) for v in value]
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            return float(value)
        return value

    def _extract_flat_numeric_stats(self, stats: dict[str, object]) -> dict[str, int | float]:
        flat: dict[str, int | float] = {}
        for key, value in stats.items():
            if isinstance(value, bool):
                flat[str(key)] = int(value)
            elif isinstance(value, (int, np.integer)):
                flat[str(key)] = int(value)
            elif isinstance(value, (float, np.floating)):
                flat[str(key)] = float(value)
        return flat

    def _summarize_attention_runtime_stats(self, stats: dict[str, object]) -> dict[str, object]:
        per_step_calls = stats.get("per_step_calls", {})
        per_step_layers = stats.get("per_step_layer_calls", {})
        active_steps = sorted(int(k) for k in per_step_calls.keys()) if isinstance(per_step_calls, dict) else []
        unique_layers: set[int] = set()
        if isinstance(per_step_layers, dict):
            for layers in per_step_layers.values():
                if not isinstance(layers, dict):
                    continue
                unique_layers.update(int(layer_id) for layer_id in layers.keys())
        shared_img_tokens = float(stats.get("shared_img_tokens_sum", 0.0) or 0.0)
        img_query_tokens = float(stats.get("effective_img_query_tokens_sum", 0.0) or 0.0)
        q_tokens_total = float(stats.get("q_tokens_total_sum", 0.0) or 0.0)
        return {
            "sdpa_calls": int(stats.get("sdpa_calls", 0) or 0),
            "active_state_resolved": int(stats.get("active_state_resolved", 0) or 0),
            "active_step_count": int(len(active_steps)),
            "active_steps": active_steps,
            "unique_layer_count": int(len(unique_layers)),
            "object_token_coverage_mean": (
                float(stats.get("object_tokens_sum", 0.0) or 0.0) / shared_img_tokens
                if shared_img_tokens > 0.0
                else 0.0
            ),
            "background_query_fraction_mean": (
                float(stats.get("img_background_query_tokens_sum", 0.0) or 0.0) / img_query_tokens
                if img_query_tokens > 0.0
                else 0.0
            ),
            "object_query_fraction_mean": (
                float(stats.get("img_object_query_tokens_sum", 0.0) or 0.0) / img_query_tokens
                if img_query_tokens > 0.0
                else 0.0
            ),
            "text_query_fraction_mean": (
                float(stats.get("text_query_tokens_sum", 0.0) or 0.0) / q_tokens_total
                if q_tokens_total > 0.0
                else 0.0
            ),
            "force_torch_calls": int(stats.get("force_torch_calls", 0) or 0),
            "flash_qk_scaling_calls": int(stats.get("flash_qk_scaling_calls", 0) or 0),
            "fallback_qk_scaling_calls": int(stats.get("fallback_qk_scaling_calls", 0) or 0),
            "skip_inactive_layer": int(stats.get("skip_inactive_layer", 0) or 0),
            "skip_inactive_step": int(stats.get("skip_inactive_step", 0) or 0),
            "skip_invalid_img_lengths": int(stats.get("skip_invalid_img_lengths", 0) or 0),
            "skip_empty_object_mask": int(stats.get("skip_empty_object_mask", 0) or 0),
        }

    def _summarize_value_copy_runtime_stats(self, stats: dict[str, object], *, mode: str) -> dict[str, object]:
        per_step_calls_key = f"per_step_{mode}_calls"
        per_step_layers_key = f"per_step_layer_{mode}_calls"
        per_step_calls = stats.get(per_step_calls_key, {})
        per_step_layers = stats.get(per_step_layers_key, {})
        active_steps = sorted(int(k) for k in per_step_calls.keys()) if isinstance(per_step_calls, dict) else []
        unique_layers: set[int] = set()
        if isinstance(per_step_layers, dict):
            for layers in per_step_layers.values():
                if not isinstance(layers, dict):
                    continue
                unique_layers.update(int(layer_id) for layer_id in layers.keys())
        summary: dict[str, object] = {
            "calls": int(stats.get(f"{mode}_calls", 0) or 0),
            "active_step_count": int(len(active_steps)),
            "active_steps": active_steps,
            "unique_layer_count": int(len(unique_layers)),
            "step_slot_miss": int(stats.get(f"{mode}_step_slot_miss", 0) or 0),
        }
        if mode == "capture":
            summary["store"] = int(stats.get("capture_store", 0) or 0)
            summary["store_gpu"] = int(stats.get("capture_store_gpu", 0) or 0)
        if mode == "apply":
            apply_ref_hit = int(stats.get("apply_ref_hit", 0) or 0)
            apply_ref_miss = int(stats.get("apply_ref_miss", 0) or 0)
            keep_tokens = float(stats.get("apply_keep_tokens_sum", 0.0) or 0.0)
            keep_total = float(stats.get("apply_tokens_total_sum", 0.0) or 0.0)
            blend_count = float(stats.get("apply_blend_count", 0.0) or 0.0)
            summary.update(
                {
                    "ref_hit": apply_ref_hit,
                    "ref_miss": apply_ref_miss,
                    "ref_hit_rate": (
                        float(apply_ref_hit) / float(apply_ref_hit + apply_ref_miss)
                        if (apply_ref_hit + apply_ref_miss) > 0
                        else 0.0
                    ),
                    "ref_device_hit": int(stats.get("apply_ref_device_hit", 0) or 0),
                    "ref_device_transfer": int(stats.get("apply_ref_device_transfer", 0) or 0),
                    "keep_token_coverage_mean": keep_tokens / keep_total if keep_total > 0.0 else 0.0,
                    "blend_mean": (
                        float(stats.get("apply_blend_sum", 0.0) or 0.0) / blend_count
                        if blend_count > 0.0
                        else 0.0
                    ),
                }
            )
        return summary

    def _summarize_token_mask_step_sequence(
        self,
        masks: list[torch.Tensor],
        *,
        token_shape: torch.Size,
        include_exact: bool = False,
        exact_step_indices: set[int] | None = None,
    ) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for step_idx, mask in enumerate(masks):
            item = {
                "step_index": int(step_idx),
                "mask": AssociatedEffectAttentionCollector._summarize_binary_mask(
                    mask,
                    token_shape=token_shape,
                    grid_size=12,
                ),
            }
            if include_exact and (exact_step_indices is None or int(step_idx) in exact_step_indices):
                item["mask_exact"] = AssociatedEffectAttentionCollector._summarize_exact_binary_mask(
                    mask,
                    token_shape=token_shape,
                )
            out.append(item)
        return out

    def _summarize_latent_mask_step_sequence(
        self,
        masks: list[torch.Tensor],
        *,
        include_exact: bool = False,
        exact_step_indices: set[int] | None = None,
    ) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for step_idx, mask in enumerate(masks):
            spatial_shape = mask.shape[-3:]
            item = {
                "step_index": int(step_idx),
                "mask": AssociatedEffectAttentionCollector._summarize_binary_mask(
                    mask,
                    token_shape=spatial_shape,
                    grid_size=12,
                ),
            }
            if include_exact and (exact_step_indices is None or int(step_idx) in exact_step_indices):
                item["mask_exact"] = AssociatedEffectAttentionCollector._summarize_exact_binary_mask(
                    mask,
                    token_shape=spatial_shape,
                )
            out.append(item)
        return out

    def _diagnostic_exact_step_indices(self, *, total_steps: int, active_steps: int | None = None) -> set[int]:
        if total_steps <= 0:
            return set()
        picks = {
            0,
            max(0, int(total_steps) // 2),
            max(0, int(total_steps) - 1),
        }
        if active_steps is not None and int(active_steps) > 0:
            picks.add(max(0, min(int(total_steps) - 1, int(active_steps) - 1)))
        return {int(idx) for idx in picks}

    def _summarize_mask_pair_schedule(
        self,
        a_masks: list[torch.Tensor],
        b_masks: list[torch.Tensor],
    ) -> dict[str, float]:
        if not a_masks or not b_masks:
            return {
                "count": 0,
                "mean_iou": 0.0,
                "min_iou": 0.0,
                "mean_abs_diff": 0.0,
                "mean_coverage_delta": 0.0,
                "mean_a_only": 0.0,
                "mean_b_only": 0.0,
                "max_a_only": 0.0,
                "max_b_only": 0.0,
            }
        count = min(len(a_masks), len(b_masks))
        if count <= 0:
            return {
                "count": 0,
                "mean_iou": 0.0,
                "min_iou": 0.0,
                "mean_abs_diff": 0.0,
                "mean_coverage_delta": 0.0,
                "mean_a_only": 0.0,
                "mean_b_only": 0.0,
                "max_a_only": 0.0,
                "max_b_only": 0.0,
            }
        ious: list[float] = []
        abs_diffs: list[float] = []
        cov_deltas: list[float] = []
        a_only_vals: list[float] = []
        b_only_vals: list[float] = []
        for idx in range(count):
            a = a_masks[idx].detach().float()
            b = b_masks[idx].detach().float()
            a_bin = a >= 0.5
            b_bin = b >= 0.5
            union = int((a_bin | b_bin).sum().item())
            if union <= 0:
                iou = 1.0
            else:
                inter = int((a_bin & b_bin).sum().item())
                iou = float(inter) / float(union)
            ious.append(float(iou))
            abs_diffs.append(float((a - b).abs().mean().item()))
            cov_deltas.append(float(a.mean().item() - b.mean().item()))
            a_only_vals.append(float((a_bin & (~b_bin)).float().mean().item()))
            b_only_vals.append(float((b_bin & (~a_bin)).float().mean().item()))
        return {
            "count": int(count),
            "mean_iou": float(sum(ious) / len(ious)),
            "min_iou": float(min(ious)),
            "mean_abs_diff": float(sum(abs_diffs) / len(abs_diffs)),
            "mean_coverage_delta": float(sum(cov_deltas) / len(cov_deltas)),
            "mean_a_only": float(sum(a_only_vals) / len(a_only_vals)),
            "mean_b_only": float(sum(b_only_vals) / len(b_only_vals)),
            "max_a_only": float(max(a_only_vals)),
            "max_b_only": float(max(b_only_vals)),
        }

    def _connected_token_mask_touching_anchor(
        self,
        token_mask: torch.Tensor,
        *,
        anchor_mask: torch.Tensor,
    ) -> torch.Tensor:
        token_bool = token_mask.detach().to(dtype=torch.bool)
        anchor_bool = anchor_mask.detach().to(dtype=torch.bool)
        if token_bool.numel() == 0 or not bool(token_bool.any().item()):
            return token_bool.to(dtype=token_mask.dtype)

        token_np = token_bool.to(device="cpu").numpy().astype(np.uint8)
        anchor_np = anchor_bool.to(device="cpu").numpy().astype(np.uint8)
        component_count, labels, _, _ = cv2.connectedComponentsWithStats(token_np, connectivity=8)
        keep = np.zeros_like(token_np, dtype=np.uint8)
        for label in range(1, int(component_count)):
            component = labels == label
            if np.any(anchor_np[component] > 0):
                keep[component] = 1
        keep_t = torch.from_numpy(keep.astype(np.float32)).to(device=token_mask.device)
        return keep_t.to(dtype=token_mask.dtype)

    def _pair_directional_coverage_values(
        self,
        a_masks: list[torch.Tensor],
        b_masks: list[torch.Tensor],
    ) -> tuple[list[float], list[float]]:
        if not a_masks or not b_masks:
            return [], []
        count = min(len(a_masks), len(b_masks))
        if count <= 0:
            return [], []
        a_only_vals: list[float] = []
        b_only_vals: list[float] = []
        for idx in range(count):
            a_bin = a_masks[idx].detach().float() >= 0.5
            b_bin = b_masks[idx].detach().float() >= 0.5
            a_only_vals.append(float((a_bin & (~b_bin)).float().mean().item()))
            b_only_vals.append(float((b_bin & (~a_bin)).float().mean().item()))
        return a_only_vals, b_only_vals

    def _complement_mask_schedule(
        self,
        masks: list[torch.Tensor],
        *,
        dtype: torch.dtype,
    ) -> list[torch.Tensor]:
        return [
            (1.0 - m.detach().float()).clamp(0.0, 1.0).to(dtype=dtype, device=m.device)
            for m in masks
        ]

    def _build_value_copy_apply_coverage_values(
        self,
        *,
        preserve_masks: list[torch.Tensor],
        active_step_ids: list[int],
        total_steps: int,
        mirror_step_index: bool,
    ) -> list[float]:
        if not preserve_masks:
            return []
        active = {int(step_id) for step_id in active_step_ids}
        values: list[float] = []
        steps = max(1, int(total_steps))
        for step_idx in range(len(preserve_masks)):
            slot_step = int(step_idx)
            if mirror_step_index:
                slot_step = max(0, steps - 1 - int(step_idx))
            if slot_step in active:
                values.append(float(self._mask_coverage(preserve_masks[step_idx])))
            else:
                values.append(0.0)
        return values

    def _summarize_center_vs_seam_token_stability(
        self,
        masks: list[torch.Tensor],
    ) -> dict[str, float]:
        if len(masks) < 2:
            return {
                "count": 0,
                "center_coverage": 0.0,
                "seam_coverage": 0.0,
                "center_mean_flip": 0.0,
                "center_max_flip": 0.0,
                "seam_mean_flip": 0.0,
                "seam_max_flip": 0.0,
            }

        bin_masks = [(m.detach().float() >= 0.5) for m in masks]
        union_mask = bin_masks[0].clone().to(dtype=masks[0].dtype)
        for mask in bin_masks[1:]:
            union_mask = torch.maximum(union_mask, mask.to(dtype=union_mask.dtype))
        center_mask = self._erode_latent_mask(union_mask, spatial_radius=1, temporal_radius=0) >= 0.5
        seam_mask = (union_mask >= 0.5) & (~center_mask)
        center_cov = float(center_mask.float().mean().item())
        seam_cov = float(seam_mask.float().mean().item())
        center_den = max(1, int(center_mask.sum().item()))
        seam_den = max(1, int(seam_mask.sum().item()))

        center_flips: list[float] = []
        seam_flips: list[float] = []
        for prev_mask, next_mask in zip(bin_masks, bin_masks[1:]):
            flip = prev_mask ^ next_mask
            center_flips.append(float((flip & center_mask).float().sum().item()) / float(center_den))
            seam_flips.append(float((flip & seam_mask).float().sum().item()) / float(seam_den))
        return {
            "count": int(len(center_flips)),
            "center_coverage": center_cov,
            "seam_coverage": seam_cov,
            "center_mean_flip": float(sum(center_flips) / len(center_flips)),
            "center_max_flip": float(max(center_flips)),
            "seam_mean_flip": float(sum(seam_flips) / len(seam_flips)),
            "seam_max_flip": float(max(seam_flips)),
        }

    def _harden_latent_mask(self, mask: torch.Tensor, *, threshold: float) -> torch.Tensor:
        return (mask.detach().float() >= float(threshold)).to(dtype=mask.dtype, device=mask.device)

    def _summarize_keep_mask_leakage(
        self,
        *,
        keep_mask: torch.Tensor,
        core_mask: torch.Tensor,
    ) -> dict[str, float]:
        keep = keep_mask.detach().float()
        core = (core_mask.detach().float() > 0.5)
        outside = ~core
        edit = 1.0 - keep

        def _mean_where(values: torch.Tensor, where: torch.Tensor) -> float:
            if int(where.sum().item()) <= 0:
                return 0.0
            return float(values[where].mean().item())

        return {
            "inside_keep_mean": _mean_where(keep, core),
            "outside_keep_mean": _mean_where(keep, outside),
            "inside_edit_mean": _mean_where(edit, core),
            "outside_edit_mean": _mean_where(edit, outside),
            "inside_binary_keep_coverage": _mean_where((keep >= 0.5).float(), core),
            "outside_binary_edit_coverage": _mean_where((edit >= 0.5).float(), outside),
        }

    def _extract_prompt_query_terms(
        self,
        prompt: str,
        *,
        scene_context_prompt: str | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        text = (prompt or "").strip().lower()
        if not text:
            return set(), set(), set()

        # Prefer terms from an explicit removal clause when present.
        remove_match = re.search(r"\bremove(?:d)?\b(.*)", text)
        clause = remove_match.group(1) if remove_match else text
        clause = clause.split(";", 1)[0].strip()

        effect_terms = {
            "shadow",
            "shadows",
            "reflection",
            "reflections",
            "reflective",
            "mirror",
            "mirrors",
            "glare",
            "trail",
            "ghost",
            "ghosting",
            "silhouette",
            "silhouettes",
            "translucent",
            "transparent",
            "refraction",
            "splash",
            "splashes",
            "spray",
            "foam",
            "wake",
            "ripples",
            "ripple",
            "mist",
        }
        stop_words = {
            "a",
            "an",
            "the",
            "and",
            "or",
            "with",
            "without",
            "of",
            "on",
            "in",
            "at",
            "to",
            "for",
            "from",
            "into",
            "by",
            "as",
            "is",
            "are",
            "be",
            "being",
            "been",
            "her",
            "his",
            "their",
            "its",
            "this",
            "that",
            "these",
            "those",
        }
        scene_context_terms: set[str] = set()

        words = re.findall(r"[a-z0-9']+", clause)
        object_terms: set[str] = set()
        selected_effect_terms: set[str] = set()
        for word in words:
            if len(word) < 3:
                continue
            if word in effect_terms:
                selected_effect_terms.add(word)
                continue
            if word in stop_words:
                continue
            if word in scene_context_terms:
                continue
            object_terms.add(word)

        return object_terms, selected_effect_terms, scene_context_terms

    def _extract_denoise_and_query_prompts(
        self,
        *,
        source_prompt: str,
        target_prompt: str,
        inversion_prompt: str,
    ) -> tuple[str, str]:
        denoise_prompt = target_prompt or source_prompt or inversion_prompt
        query_prompt = target_prompt or denoise_prompt
        if target_prompt:
            stripped = re.sub(
                r"[\s,.;:-]*(?:and\s+)?(?:remove|without|erase|delete|eliminate)\b.*$",
                "",
                target_prompt,
                flags=re.IGNORECASE,
            ).strip(" .+,;:-")
            if stripped and stripped != target_prompt:
                denoise_prompt = stripped
            elif stripped == "":
                denoise_prompt = source_prompt or inversion_prompt
        return denoise_prompt, query_prompt

    def _build_text_query_masks(
        self,
        prompt: str,
        *,
        extract_prompt: str | None = None,
        scene_context_prompt: str | None = None,
        explicit_object_terms: list[str] | None = None,
        explicit_effect_terms: list[str] | None = None,
    ) -> dict[str, object]:
        empty = {
            "combined": None,
            "object": None,
            "effect": None,
            "object_terms": [],
            "effect_terms": [],
            "scene_context_terms": [],
            "valid_text_tokens": 0,
        }
        text_encoder = getattr(self.sampler, "text_encoder", None)
        if text_encoder is None:
            return empty
        try:
            tokens = text_encoder.text2tokens([prompt], data_type="video")
            input_ids = tokens["input_ids"][0].detach().cpu()
            attention_mask = tokens["attention_mask"][0].detach().cpu().to(dtype=torch.bool)

            crop_start = 0
            prompt_template_video = getattr(text_encoder, "prompt_template_video", None)
            if isinstance(prompt_template_video, dict):
                crop_start = int(prompt_template_video.get("crop_start", 0))
            if crop_start > 0 and crop_start < attention_mask.shape[0]:
                input_ids = input_ids[crop_start:]
                attention_mask = attention_mask[crop_start:]

            tokenizer = getattr(text_encoder, "tokenizer", None)
            special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
            valid_mask = attention_mask.clone()
            for token_id in special_ids:
                valid_mask &= input_ids != int(token_id)

            if int(valid_mask.sum().item()) == 0:
                valid_mask = attention_mask
            if int(valid_mask.sum().item()) == 0:
                return empty

            tokenizer = getattr(text_encoder, "tokenizer", None)
            if tokenizer is None or not hasattr(tokenizer, "convert_ids_to_tokens"):
                return empty

            token_ids = input_ids.detach().cpu().tolist()
            decoded = tokenizer.convert_ids_to_tokens(token_ids)
            if not isinstance(decoded, list) or len(decoded) != len(token_ids):
                return empty

            object_terms = set(explicit_object_terms or [])
            effect_terms = set(explicit_effect_terms or [])
            scene_context_terms: set[str] = set()
            if not object_terms and not effect_terms:
                object_terms, effect_terms, scene_context_terms = self._extract_prompt_query_terms(
                    extract_prompt or prompt,
                    scene_context_prompt=scene_context_prompt,
                )
            if not object_terms and not effect_terms:
                return {
                    **empty,
                    "scene_context_terms": sorted(scene_context_terms),
                    "valid_text_tokens": int(valid_mask.sum().item()),
                }

            object_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
            effect_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
            for idx, tok in enumerate(decoded):
                if not bool(valid_mask[idx]) or not isinstance(tok, str):
                    continue
                normalized = tok.lower().replace("▁", "").replace("Ġ", "")
                normalized = re.sub(r"[^a-z0-9]+", "", normalized)
                if len(normalized) < 3:
                    continue

                for term in object_terms:
                    if normalized == term or normalized.startswith(term) or term.startswith(normalized):
                        object_mask[idx] = True
                        break
                for term in effect_terms:
                    if normalized == term or normalized.startswith(term) or term.startswith(normalized):
                        effect_mask[idx] = True
                        break

            combined = object_mask | effect_mask
            if int(combined.sum().item()) == 0:
                return {
                    **empty,
                    "object_terms": sorted(object_terms),
                    "effect_terms": sorted(effect_terms),
                    "scene_context_terms": sorted(scene_context_terms),
                    "valid_text_tokens": int(valid_mask.sum().item()),
                }

            return {
                "combined": combined.to(dtype=torch.bool),
                "object": object_mask.to(dtype=torch.bool) if int(object_mask.sum().item()) > 0 else None,
                "effect": effect_mask.to(dtype=torch.bool) if int(effect_mask.sum().item()) > 0 else None,
                "object_terms": sorted(object_terms),
                "effect_terms": sorted(effect_terms),
                "scene_context_terms": sorted(scene_context_terms),
                "valid_text_tokens": int(valid_mask.sum().item()),
            }
        except Exception:
            # Best-effort text token selection. Fallback path uses object-token queries.
            return empty

    def _normalize_frame_count(
        self,
        frames_bgr: list[np.ndarray],
        masks: list[np.ndarray],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        frame_count = len(frames_bgr)
        if frame_count < 5:
            raise ValueError(f"Video needs at least 5 frames for RF edit loop, got {frame_count}.")
        target = ((frame_count - 1 + 3) // 4) * 4 + 1
        if target == frame_count:
            return frames_bgr, masks
        pad_count = target - frame_count
        return (
            frames_bgr + [frames_bgr[-1].copy() for _ in range(pad_count)],
            masks + [masks[-1].copy() for _ in range(pad_count)],
        )

    def _select_value_copy_layers(self) -> list[int]:
        if self.value_copy_num_layers <= 0:
            return []
        model = getattr(self.sampler, "model", None)
        if model is None:
            return []
        double_blocks = getattr(model, "double_blocks", [])
        single_blocks = getattr(model, "single_blocks", [])
        single_count = int(len(single_blocks))
        if single_count <= 0:
            return []
        take = min(self.value_copy_num_layers, single_count)
        base = int(len(double_blocks))
        start = max(0, single_count - take)
        return [int(base + idx) for idx in range(start, single_count)]

    def _select_value_copy_steps(self) -> list[int]:
        if self.value_copy_num_steps <= 0:
            return []
        steps = max(1, int(self.rf_steps))
        take = min(self.value_copy_num_steps, steps)
        start = max(0, steps - take)
        return list(range(start, steps))

    def _frames_to_video_tensor(self, frames_bgr: list[np.ndarray]) -> torch.Tensor:
        rgb_frames = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames_bgr]
        arr = np.stack(rgb_frames, axis=0).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)  # [1, 3, T, H, W]
        tensor = tensor.to(device=self.device, dtype=self.vae.dtype)
        return tensor * 2.0 - 1.0

    @staticmethod
    def _padding_to_multiple(height: int, width: int, *, multiple: int = 16) -> tuple[int, int]:
        if multiple <= 0:
            raise ValueError(f"multiple must be positive, got {multiple}")
        pad_bottom = (-int(height)) % int(multiple)
        pad_right = (-int(width)) % int(multiple)
        return pad_bottom, pad_right

    @staticmethod
    def _pad_frames_and_masks(
        frames_bgr: list[np.ndarray],
        masks: list[np.ndarray],
        *,
        pad_bottom: int,
        pad_right: int,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        if pad_bottom <= 0 and pad_right <= 0:
            return frames_bgr, masks

        padded_frames = [
            cv2.copyMakeBorder(frame, 0, pad_bottom, 0, pad_right, borderType=cv2.BORDER_REPLICATE)
            for frame in frames_bgr
        ]
        padded_masks = [
            cv2.copyMakeBorder(mask, 0, pad_bottom, 0, pad_right, borderType=cv2.BORDER_CONSTANT, value=0)
            for mask in masks
        ]
        return padded_frames, padded_masks

    @staticmethod
    def _crop_frames(frames_bgr: list[np.ndarray], *, height: int, width: int) -> list[np.ndarray]:
        cropped: list[np.ndarray] = []
        for frame in frames_bgr:
            cropped.append(frame[:height, :width].copy())
        return cropped

    def _build_latent_mask(self, masks: list[np.ndarray], latent_shape: tuple[int, int, int, int, int]) -> np.ndarray:
        _, _, latent_t, latent_h, latent_w = latent_shape
        frame_count = len(masks)
        time_indices = np.linspace(0, frame_count - 1, latent_t).round().astype(np.int32)
        latent_masks = []
        for idx in time_indices:
            source = masks[int(idx)].astype(np.float32)
            # Pipeline masks are uint8 {0,1}; debug/other sources can be {0,255}.
            # Normalize robustly so both representations map to [0,1] correctly.
            if float(source.max()) > 1.0:
                source = source / 255.0
            source = np.clip(source, 0.0, 1.0)
            resized = cv2.resize(source, (latent_w, latent_h), interpolation=cv2.INTER_AREA)
            latent_masks.append(np.clip(resized, 0.0, 1.0).astype(np.float32))
        stacked = np.stack(latent_masks, axis=0)  # [T, H, W]
        return stacked[None, None, ...]  # [1, 1, T, H, W]

    def _latent_mask_to_token_mask(self, latent_mask: torch.Tensor) -> torch.Tensor:
        # PatchEmbed uses patch size [1, 2, 2] for image/video tokens.
        token_mask_avg = F.avg_pool3d(
            latent_mask.float(),
            kernel_size=(1, 2, 2),
            stride=(1, 2, 2),
            padding=0,
        )
        # Guard against center holes from soft downsampling/thresholding:
        # if any latent voxel in a token-cell is edited, keep that token editable.
        token_mask_max = F.max_pool3d(
            latent_mask.float(),
            kernel_size=(1, 2, 2),
            stride=(1, 2, 2),
            padding=0,
        )
        token_mask = torch.maximum(
            (token_mask_avg > float(self.latent_mask_token_threshold)).to(dtype=latent_mask.dtype),
            (token_mask_max > 0.0).to(dtype=latent_mask.dtype),
        )
        return token_mask

    def _token_mask_to_latent_mask(self, token_mask: torch.Tensor, latent_shape: torch.Size) -> torch.Tensor:
        _, _, latent_t, latent_h, latent_w = latent_shape
        upsampled = F.interpolate(
            token_mask.float(),
            size=(latent_t, latent_h, latent_w),
            mode="trilinear",
            align_corners=False,
        )
        return upsampled.clamp(0.0, 1.0).to(dtype=token_mask.dtype)

    def _encode_video_latents(self, frames_bgr: list[np.ndarray]) -> torch.Tensor:
        video_tensor = self._frames_to_video_tensor(frames_bgr)
        posterior = self.vae.encode(video_tensor).latent_dist
        latents = posterior.mode()
        if hasattr(self.vae.config, "shift_factor") and self.vae.config.shift_factor:
            return (latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        return latents * self.vae.config.scaling_factor

    def _write_frames_h264_ffmpeg(
        self,
        *,
        output_video: Path,
        frames_bgr: list[np.ndarray],
        fps: float,
        width: int,
        height: int,
    ) -> bool:
        if not frames_bgr:
            return False
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.06f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            str(output_video),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            assert proc.stdin is not None
            for frame in frames_bgr:
                proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            _ = proc.stderr.read() if proc.stderr is not None else b""
            proc.wait()
        except Exception:
            proc.kill()
            proc.wait()
            return False
        return proc.returncode == 0 and output_video.exists()

    def _run_rf_pass(
        self,
        *,
        latents: torch.Tensor,
        prompt: str,
        video_length: int,
        height: int,
        width: int,
        reverse: bool,
        guidance_scale: float,
        copyback_reference_latents: torch.Tensor | None = None,
        copyback_reference_schedule: list[torch.Tensor] | None = None,
        copyback_keep_mask: torch.Tensor | None = None,
        copyback_per_step_edit_masks: list[torch.Tensor] | None = None,
        copyback_persistent_edit_mask: torch.Tensor | None = None,
        attention_collector: AssociatedEffectAttentionCollector | None = None,
        attention_scale_control: dict | None = None,
        value_feature_control: dict | None = None,
        copyback_stats: dict | None = None,
        capture_step_latents: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        scheduler = FlowMatchDiscreteScheduler(
            shift=self.flow_shift,
            reverse=reverse,
            solver="rf_solver",
            inversion_sigma_mode=self.inversion_sigma_mode,
        )
        self.pipeline.scheduler = scheduler

        freqs_cos, freqs_sin = self.sampler.get_rotary_pos_embed(video_length, height, width)
        n_tokens = freqs_cos.shape[0]

        prompt_text = (prompt or "clean static background scene").strip()
        negative_prompt = self.sampler.default_negative_prompt if guidance_scale > 1.0 else ""
        callback_on_step_end = None
        callback_tensor_inputs = ["latents"]
        captured_step_latents: list[torch.Tensor] | None = [] if capture_step_latents else None
        copyback_callback = None
        has_reference_schedule = bool(copyback_reference_schedule)
        if (
            reverse
            and (copyback_reference_latents is not None or has_reference_schedule)
            and copyback_keep_mask is not None
        ):
            ref = copyback_reference_latents
            ref_schedule = copyback_reference_schedule or []
            keep_mask = copyback_keep_mask
            edit_mask = 1.0 - keep_mask
            persistent_edit_mask = (
                copyback_persistent_edit_mask.to(device=latents.device, dtype=latents.dtype)
                if copyback_persistent_edit_mask is not None
                else edit_mask
            ).clamp(0.0, 1.0)
            persistent_keep_mask = (1.0 - persistent_edit_mask).clamp(0.0, 1.0)
            state = {"prev": latents}

            def _copyback_callback(_pipe, _step, _timestep, callback_kwargs):
                cur = callback_kwargs["latents"]
                prev = state["prev"]
                step_ref = ref
                if ref_schedule:
                    ref_idx = min(int(_step), len(ref_schedule) - 1)
                    step_ref = ref_schedule[ref_idx]
                if step_ref is None:
                    step_ref = ref

                step_restore_mask = persistent_keep_mask
                step_edit_mask = persistent_edit_mask
                passive_edit_mask = torch.zeros_like(step_edit_mask)
                if copyback_per_step_edit_masks:
                    idx = min(int(_step), len(copyback_per_step_edit_masks) - 1)
                    active_edit_mask = copyback_per_step_edit_masks[idx].to(device=latents.device, dtype=latents.dtype)
                    active_edit_mask = active_edit_mask.clamp(0.0, 1.0)
                    step_edit_mask = active_edit_mask
                    if self.preserve_full_edit_region_on_restore:
                        passive_edit_mask = (persistent_edit_mask - active_edit_mask).clamp(0.0, 1.0)
                    else:
                        step_restore_mask = (1.0 - active_edit_mask).clamp(0.0, 1.0)

                # Early-step denoise scaling proxy for attention scaling:
                # reduce masked-region update magnitude at the beginning, then
                # linearly ramp to full-strength updates.
                step_scale = 1.0
                if (
                    (not self.use_direct_attention_scaling)
                    and self.attention_scale_steps > 0
                    and _step < self.attention_scale_steps
                ):
                    frac = float(_step + 1) / float(self.attention_scale_steps)
                    step_scale = self.attention_scale_min + (1.0 - self.attention_scale_min) * frac
                scale_mask = (
                    step_restore_mask
                    + passive_edit_mask
                    + step_edit_mask * float(step_scale)
                ).clamp(0.0, 1.0)
                scaled = prev + (cur - prev) * scale_mask
                blended = scaled * (1.0 - step_restore_mask) + step_ref * step_restore_mask
                if copyback_stats is not None:
                    copyback_stats["steps"] = int(copyback_stats.get("steps", 0)) + 1
                    copyback_stats["step_scale_sum"] = float(copyback_stats.get("step_scale_sum", 0.0)) + float(step_scale)
                    copyback_stats["keep_coverage_sum"] = (
                        float(copyback_stats.get("keep_coverage_sum", 0.0))
                        + float(step_restore_mask.detach().float().mean().item())
                    )
                    copyback_stats["edit_coverage_sum"] = (
                        float(copyback_stats.get("edit_coverage_sum", 0.0))
                        + float((step_edit_mask + passive_edit_mask).detach().clamp(0.0, 1.0).float().mean().item())
                    )
                    copyback_stats["delta_l1_sum"] = (
                        float(copyback_stats.get("delta_l1_sum", 0.0))
                        + float((blended - prev).detach().abs().mean().item())
                    )
                state["prev"] = blended
                return {"latents": blended}

            copyback_callback = _copyback_callback

        if attention_collector is not None:
            set_associated_effect_collector(attention_collector)
        if attention_scale_control is not None:
            set_object_wiper_attention_control(attention_scale_control)
        if value_feature_control is not None:
            set_object_wiper_value_feature_control(value_feature_control)
        set_object_wiper_diffusion_step(0)
        if (
            copyback_callback is not None
            or attention_collector is not None
            or attention_scale_control is not None
            or value_feature_control is not None
            or captured_step_latents is not None
        ):
            def _combined_callback(_pipe, _step, _timestep, callback_kwargs):
                out = callback_kwargs
                if copyback_callback is not None:
                    out = copyback_callback(_pipe, _step, _timestep, out)
                set_object_wiper_diffusion_step(int(_step) + 1)
                if captured_step_latents is not None and "latents" in out:
                    captured_step_latents.append(out["latents"].detach().clone())
                return out

            callback_on_step_end = _combined_callback

        try:
            output = self.pipeline(
                prompt=[prompt_text],
                height=height,
                width=width,
                video_length=video_length,
                num_inference_steps=self.rf_steps,
                guidance_scale=float(guidance_scale),
                negative_prompt=[negative_prompt],
                num_videos_per_prompt=1,
                latents=latents,
                output_type="latent",
                freqs_cis=(freqs_cos, freqs_sin),
                n_tokens=n_tokens,
                embedded_guidance_scale=self.args.embedded_cfg_scale,
                data_type="video",
                vae_ver=self.args.vae,
                enable_tiling=True,
                callback_on_step_end=callback_on_step_end,
                callback_on_step_end_tensor_inputs=callback_tensor_inputs,
                return_dict=True,
            )
        finally:
            if attention_collector is not None:
                clear_associated_effect_collector()
            clear_object_wiper_attention_control()
            clear_object_wiper_value_feature_control()
            set_object_wiper_diffusion_step(0)
        return output.videos, captured_step_latents

    def _decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        if hasattr(self.vae.config, "shift_factor") and self.vae.config.shift_factor:
            decode_input = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
        else:
            decode_input = latents / self.vae.config.scaling_factor
        decode_input = decode_input.to(device=self.device, dtype=self.vae.dtype)
        decoded = self.vae.decode(decode_input, return_dict=False)[0]
        return (decoded / 2.0 + 0.5).clamp(0, 1)

    def _tensor_to_bgr_frames(self, decoded: torch.Tensor, expected_frames: int) -> list[np.ndarray]:
        # decoded: [1, 3, T, H, W]
        video = decoded[0].permute(1, 2, 3, 0).cpu().numpy()  # [T, H, W, 3]
        video = (video * 255.0).round().clip(0, 255).astype(np.uint8)
        rgb_frames = [video[i] for i in range(video.shape[0])]

        if len(rgb_frames) < expected_frames and len(rgb_frames) > 0:
            rgb_frames.extend([rgb_frames[-1].copy() for _ in range(expected_frames - len(rgb_frames))])
        elif len(rgb_frames) > expected_frames:
            rgb_frames = rgb_frames[:expected_frames]

        return [cv2.cvtColor(frame, cv2.COLOR_RGB2BGR) for frame in rgb_frames]

    def _build_context_seed_latents(
        self,
        *,
        latent_noise: torch.Tensor,
        known_mask: torch.Tensor,
        max_iterations: int,
    ) -> tuple[torch.Tensor, dict[str, float | int]]:
        values = latent_noise.float()
        known = known_mask.float().clamp(0.0, 1.0)
        filled = values * known
        eps = 1e-6
        iterations_used = 0

        for _ in range(max(1, int(max_iterations))):
            weighted_sum = F.avg_pool3d(
                filled * known,
                kernel_size=(1, 3, 3),
                stride=1,
                padding=(0, 1, 1),
            )
            weight_sum = F.avg_pool3d(
                known,
                kernel_size=(1, 3, 3),
                stride=1,
                padding=(0, 1, 1),
            )
            can_fill = (known < 0.5) & (weight_sum > eps)
            if int(can_fill.sum().item()) <= 0:
                break
            proposal = weighted_sum / weight_sum.clamp_min(eps)
            fill_mask = can_fill.expand_as(filled)
            filled = torch.where(fill_mask, proposal, filled)
            known = torch.where(can_fill, torch.ones_like(known), known)
            iterations_used += 1

        remaining_unknown = known < 0.5
        remaining_unknown_ratio = float(remaining_unknown.float().mean().item())
        if int(remaining_unknown.sum().item()) > 0:
            channel_mean = values.mean(dim=(0, 2, 3, 4), keepdim=True)
            filled = torch.where(remaining_unknown.expand_as(filled), channel_mean, filled)

        return filled.to(dtype=latent_noise.dtype), {
            "iterations_used": int(iterations_used),
            "remaining_unknown_ratio": remaining_unknown_ratio,
        }

    def _reinitialize_masked_latents(
        self,
        *,
        latent_noise: torch.Tensor,
        latent_mask: torch.Tensor,
        core_mask: torch.Tensor | None = None,
        associated_mask: torch.Tensor | None = None,
        seed: int,
        diagnostics: dict[str, object] | None = None,
    ) -> torch.Tensor:
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        random_noise = torch.randn(
            latent_noise.shape,
            dtype=latent_noise.dtype,
            device=latent_noise.device,
            generator=generator,
        )

        latent_f32 = latent_noise.float()
        random_f32 = random_noise.float()
        mask_f32 = latent_mask.float().clamp(0.0, 1.0)
        reduce_dims = (0, 2, 3, 4)
        eps = 1e-6

        channels = int(latent_f32.shape[1])
        reshaped_latent = latent_f32.view(1, channels, -1)
        mean = reshaped_latent.mean(dim=2, keepdim=True).view(1, channels, 1, 1, 1)
        std = reshaped_latent.std(dim=2, keepdim=True, unbiased=False).view(1, channels, 1, 1, 1)

        matched_random_noise = random_f32 * std + mean

        def _weighted_channel_stats(values: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            weight_sum = weights.sum(dim=reduce_dims, keepdim=True).clamp_min(eps)
            w_mean = (values * weights).sum(dim=reduce_dims, keepdim=True) / weight_sum
            w_var = ((values - w_mean) ** 2 * weights).sum(dim=reduce_dims, keepdim=True) / weight_sum
            return w_mean, torch.sqrt(w_var.clamp_min(0.0))

        if diagnostics is not None:
            masked_mean_latent_c, masked_std_latent_c = _weighted_channel_stats(latent_f32, mask_f32)
            masked_mean_matched_c, masked_std_matched_c = _weighted_channel_stats(matched_random_noise, mask_f32)
            masked_mean_raw_random_c, masked_std_raw_random_c = _weighted_channel_stats(random_f32, mask_f32)

            mean_delta_c = (masked_mean_matched_c - masked_mean_latent_c).abs()
            std_delta_c = (masked_std_matched_c - masked_std_latent_c).abs()

            global_latent_mean = float(latent_f32.mean().item())
            global_latent_std = float(latent_f32.std(unbiased=False).item())
            global_raw_random_mean = float(random_f32.mean().item())
            global_raw_random_std = float(random_f32.std(unbiased=False).item())
            global_matched_mean = float(matched_random_noise.mean().item())
            global_matched_std = float(matched_random_noise.std(unbiased=False).item())

            masked_latent_mean = float(masked_mean_latent_c.mean().item())
            masked_latent_std = float(masked_std_latent_c.mean().item())
            masked_raw_random_mean = float(masked_mean_raw_random_c.mean().item())
            masked_raw_random_std = float(masked_std_raw_random_c.mean().item())
            masked_matched_mean = float(masked_mean_matched_c.mean().item())
            masked_matched_std = float(masked_std_matched_c.mean().item())

            diagnostics["seed"] = int(seed)
            diagnostics["mask_coverage"] = float(mask_f32.mean().item())
            diagnostics["global_latent_mean"] = global_latent_mean
            diagnostics["global_latent_std"] = global_latent_std
            diagnostics["global_raw_random_mean"] = global_raw_random_mean
            diagnostics["global_raw_random_std"] = global_raw_random_std
            diagnostics["global_matched_random_mean"] = global_matched_mean
            diagnostics["global_matched_random_std"] = global_matched_std
            diagnostics["global_mean_abs_delta_latent_vs_matched"] = abs(global_latent_mean - global_matched_mean)
            diagnostics["global_std_abs_delta_latent_vs_matched"] = abs(global_latent_std - global_matched_std)
            diagnostics["masked_latent_mean"] = masked_latent_mean
            diagnostics["masked_latent_std"] = masked_latent_std
            diagnostics["masked_raw_random_mean"] = masked_raw_random_mean
            diagnostics["masked_raw_random_std"] = masked_raw_random_std
            diagnostics["masked_matched_random_mean"] = masked_matched_mean
            diagnostics["masked_matched_random_std"] = masked_matched_std
            diagnostics["masked_mean_abs_delta_latent_vs_matched"] = abs(masked_latent_mean - masked_matched_mean)
            diagnostics["masked_std_abs_delta_latent_vs_matched"] = abs(masked_latent_std - masked_matched_std)
            diagnostics["masked_vs_global_latent_mean_abs_delta"] = abs(masked_latent_mean - global_latent_mean)
            diagnostics["masked_vs_global_latent_std_abs_delta"] = abs(masked_latent_std - global_latent_std)
            diagnostics["channel_masked_mean_abs_delta_latent_vs_matched_mean"] = float(mean_delta_c.mean().item())
            diagnostics["channel_masked_mean_abs_delta_latent_vs_matched_max"] = float(mean_delta_c.max().item())
            diagnostics["channel_masked_std_abs_delta_latent_vs_matched_mean"] = float(std_delta_c.mean().item())
            diagnostics["channel_masked_std_abs_delta_latent_vs_matched_max"] = float(std_delta_c.max().item())

        matched_random_noise = matched_random_noise.to(dtype=latent_noise.dtype)
        latent_mask = latent_mask.float().clamp(0.0, 1.0).to(dtype=latent_noise.dtype)
        default_ratio = 1.0
        core_ratio = float(self.core_reinit_ratio) if self.core_reinit_ratio is not None else default_ratio
        ae_ratio = float(self.ae_reinit_ratio) if self.ae_reinit_ratio is not None else default_ratio
        use_split_reinit = False
        ratio_map = (latent_mask * default_ratio).to(dtype=latent_noise.dtype)
        core_region = None
        ae_only_region = None
        residual_region = None

        core_init_region = None
        if core_mask is not None:
            core_init_region = torch.minimum(core_mask.float().clamp(0.0, 1.0), latent_mask.float())

        target_noise = matched_random_noise
        context_seed_stats: dict[str, float | int] | None = None

        mixed_noise = latent_noise * (1.0 - ratio_map) + target_noise * ratio_map

        if diagnostics is not None:
            preserved_mask_f = (1.0 - latent_mask.float()).clamp(0.0, 1.0)
            edited_after_mean_c, edited_after_std_c = _weighted_channel_stats(mixed_noise.float(), mask_f32)
            preserved_after_mean_c, preserved_after_std_c = _weighted_channel_stats(mixed_noise.float(), preserved_mask_f)
            preserved_before_mean_c, preserved_before_std_c = _weighted_channel_stats(latent_f32, preserved_mask_f)
            diagnostics["edited_latent_variance_before"] = float((masked_std_latent_c ** 2).mean().item())
            diagnostics["edited_latent_variance_after"] = float((edited_after_std_c ** 2).mean().item())
            diagnostics["preserved_latent_variance_before"] = float((preserved_before_std_c ** 2).mean().item())
            diagnostics["preserved_latent_variance_after"] = float((preserved_after_std_c ** 2).mean().item())
            diagnostics["edited_latent_mean_after"] = float(edited_after_mean_c.mean().item())
            diagnostics["preserved_latent_mean_after"] = float(preserved_after_mean_c.mean().item())
            diagnostics["effective_reinit_ratio_masked_mean"] = float(
                ((ratio_map.float() * latent_mask.float()).sum().item())
                / max(eps, float(latent_mask.float().sum().item()))
            )
            diagnostics["effective_reinit_ratio_global_mean"] = float(ratio_map.float().mean().item())

        if diagnostics is not None:
            diagnostics["reinit_mode"] = "paper_repro_full_mask_gaussian"
            diagnostics["paper_repro_uniform_full_mask"] = True
            diagnostics["reinit_default_ratio"] = default_ratio
            diagnostics["core_reinit_ratio_effective"] = core_ratio
            diagnostics["ae_reinit_ratio_effective"] = ae_ratio
            diagnostics["core_context_blend"] = float(self.core_context_blend)
            diagnostics["core_context_fill_iterations"] = int(self.core_context_fill_iterations)
            diagnostics["core_context_seed_enabled"] = bool(context_seed_stats is not None)
            diagnostics["reinit_ratio_map_mean"] = float(ratio_map.float().mean().item())
            mask_sum = float(latent_mask.float().sum().item())
            if mask_sum > 1e-6:
                weighted = (ratio_map.float() * latent_mask.float()).sum().item() / mask_sum
                diagnostics["reinit_ratio_map_masked_mean"] = float(weighted)
            else:
                diagnostics["reinit_ratio_map_masked_mean"] = 0.0
            if core_init_region is not None:
                diagnostics["reinit_core_init_region_coverage"] = float(core_init_region.mean().item())
            if context_seed_stats is not None:
                diagnostics["core_context_fill_iterations_used"] = int(
                    context_seed_stats.get("iterations_used", 0)
                )
                diagnostics["core_context_fill_remaining_unknown_ratio"] = float(
                    context_seed_stats.get("remaining_unknown_ratio", 0.0)
                )
                diagnostics["core_context_known_region_mode"] = "outside_core_mask"
            if use_split_reinit and core_region is not None and ae_only_region is not None and residual_region is not None:
                diagnostics["reinit_core_region_coverage"] = float(core_region.mean().item())
                diagnostics["reinit_ae_only_region_coverage"] = float(ae_only_region.mean().item())
                diagnostics["reinit_residual_region_coverage"] = float(residual_region.mean().item())

        return mixed_noise

    def _dilate_latent_mask(
        self,
        latent_mask: torch.Tensor,
        *,
        spatial_radius: int,
        temporal_radius: int = 0,
    ) -> torch.Tensor:
        if spatial_radius <= 0 and temporal_radius <= 0:
            return latent_mask
        kernel = (2 * temporal_radius + 1, 2 * spatial_radius + 1, 2 * spatial_radius + 1)
        padding = (temporal_radius, spatial_radius, spatial_radius)
        dilated = F.max_pool3d(latent_mask.float(), kernel_size=kernel, stride=1, padding=padding)
        return (dilated > 0).to(dtype=latent_mask.dtype)

    def _erode_latent_mask(
        self,
        latent_mask: torch.Tensor,
        *,
        spatial_radius: int,
        temporal_radius: int = 0,
    ) -> torch.Tensor:
        if spatial_radius <= 0 and temporal_radius <= 0:
            return latent_mask
        inverted = 1.0 - latent_mask.float()
        kernel = (2 * temporal_radius + 1, 2 * spatial_radius + 1, 2 * spatial_radius + 1)
        padding = (temporal_radius, spatial_radius, spatial_radius)
        dilated_inverted = F.max_pool3d(inverted, kernel_size=kernel, stride=1, padding=padding)
        eroded = 1.0 - dilated_inverted
        return (eroded > 0).to(dtype=latent_mask.dtype)

    def _build_interior_gradient_latent_mask(
        self,
        latent_mask: torch.Tensor,
        *,
        spatial_radius: int,
    ) -> torch.Tensor:
        if spatial_radius <= 0:
            return latent_mask.float().clamp(0.0, 1.0)
        mask_np = latent_mask.detach().float().cpu().numpy()
        _, _, latent_t, latent_h, latent_w = mask_np.shape
        weights = np.zeros((1, 1, latent_t, latent_h, latent_w), dtype=np.float32)
        max_dist = float(max(1, spatial_radius))
        for idx in range(latent_t):
            seed = (mask_np[0, 0, idx] > 0.5).astype(np.uint8)
            if int(np.count_nonzero(seed)) <= 0:
                continue
            dist = cv2.distanceTransform(seed, cv2.DIST_L2, 5)
            weights[0, 0, idx] = np.clip(dist / max_dist, 0.0, 1.0)
        return torch.from_numpy(weights).to(device=latent_mask.device, dtype=latent_mask.dtype)

    def _latent_mask_to_token_values(self, latent_mask: torch.Tensor) -> torch.Tensor:
        token_values = F.avg_pool3d(
            latent_mask.float().clamp(0.0, 1.0),
            kernel_size=(1, 2, 2),
            stride=(1, 2, 2),
            padding=0,
        )
        return token_values.clamp(0.0, 1.0).to(dtype=latent_mask.dtype)

    def _feather_latent_mask(self, latent_mask: torch.Tensor, *, spatial_radius: int) -> torch.Tensor:
        if spatial_radius <= 0:
            return latent_mask
        kernel = (1, 2 * spatial_radius + 1, 2 * spatial_radius + 1)
        padding = (0, spatial_radius, spatial_radius)
        smoothed = F.avg_pool3d(latent_mask.float(), kernel_size=kernel, stride=1, padding=padding)
        return smoothed.clamp(0.0, 1.0).to(dtype=latent_mask.dtype)

    def _build_final_edit_mask(
        self,
        *,
        step_target_latent_masks: list[torch.Tensor],
        base_edit_mask: torch.Tensor,
        associated_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not step_target_latent_masks:
            final_edit_mask = base_edit_mask.to(dtype=base_edit_mask.dtype)
            return torch.maximum(final_edit_mask, associated_mask.to(dtype=base_edit_mask.dtype))

        strategy = self.final_edit_mask_strategy
        if strategy == "last_step_plus_ae":
            final_edit_mask = step_target_latent_masks[-1].to(dtype=base_edit_mask.dtype)
        elif strategy == "late_step_union_plus_ae":
            final_edit_mask = step_target_latent_masks[-1].to(dtype=base_edit_mask.dtype)
            late_count = min(len(step_target_latent_masks), self.final_edit_mask_late_steps)
            for step_mask in step_target_latent_masks[-late_count:-1]:
                final_edit_mask = torch.maximum(
                    final_edit_mask,
                    step_mask.to(dtype=base_edit_mask.dtype),
                )
        else:
            final_edit_mask = step_target_latent_masks[0].to(dtype=base_edit_mask.dtype)
            for step_mask in step_target_latent_masks[1:]:
                final_edit_mask = torch.maximum(
                    final_edit_mask,
                    step_mask.to(dtype=base_edit_mask.dtype),
                )
        return torch.maximum(final_edit_mask, associated_mask.to(dtype=base_edit_mask.dtype))

    def _compute_framewise_temporal_delta(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        if not frames_bgr:
            return np.zeros((0, 0, 0), dtype=np.float32)
        gray_frames = [
            (0.114 * frame[..., 0] + 0.587 * frame[..., 1] + 0.299 * frame[..., 2]).astype(np.float32) / 255.0
            for frame in frames_bgr
        ]
        stack = np.stack(gray_frames, axis=0)
        deltas = np.zeros_like(stack, dtype=np.float32)
        if stack.shape[0] <= 1:
            return deltas
        diff = np.abs(np.diff(stack, axis=0))
        counts = np.ones((stack.shape[0], 1, 1), dtype=np.float32)
        counts[1:-1] = 2.0
        deltas[:-1] += diff
        deltas[1:] += diff
        deltas /= counts
        return deltas

    def _cleanup_seed_components(
        self,
        *,
        seed_mask: np.ndarray,
        anchor_mask: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, float]]:
        if not self.final_pixel_component_cleanup_enabled:
            return seed_mask, {
                "final_pixel_component_cleanup_enabled": 0.0,
                "final_pixel_component_cleanup_kept_fraction": 1.0,
                "final_pixel_component_cleanup_removed_fraction": 0.0,
                "final_pixel_component_cleanup_removed_components": 0.0,
            }

        seed_u8 = seed_mask.astype(np.uint8)
        if int(np.count_nonzero(seed_u8)) <= 0:
            return seed_u8, {
                "final_pixel_component_cleanup_enabled": 1.0,
                "final_pixel_component_cleanup_kept_fraction": 0.0,
                "final_pixel_component_cleanup_removed_fraction": 0.0,
                "final_pixel_component_cleanup_removed_components": 0.0,
            }

        anchor_u8 = (anchor_mask > 0).astype(np.uint8)
        expand_radius = int(self.final_pixel_component_cleanup_anchor_expand_radius)
        if expand_radius > 0 and int(np.count_nonzero(anchor_u8)) > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * expand_radius + 1, 2 * expand_radius + 1),
            )
            anchor_u8 = cv2.dilate(anchor_u8, kernel, iterations=1)

        distance_limit = float(self.final_pixel_component_cleanup_max_distance)
        distance_to_anchor = cv2.distanceTransform((1 - anchor_u8).astype(np.uint8), cv2.DIST_L2, 5)
        component_count, labels, stats, _ = cv2.connectedComponentsWithStats(seed_u8, connectivity=8)
        keep = np.zeros_like(seed_u8)
        removed_components = 0
        original_area = float(np.count_nonzero(seed_u8))
        min_area = int(self.final_pixel_component_cleanup_min_area)

        for label in range(1, int(component_count)):
            component = labels == label
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area <= 0:
                continue
            intersects_anchor = bool(np.any(anchor_u8[component] > 0))
            near_anchor = bool(distance_limit > 0 and float(np.min(distance_to_anchor[component])) <= distance_limit)
            large_enough = bool(area >= min_area)
            if large_enough and (intersects_anchor or near_anchor):
                keep[component] = 1
            else:
                removed_components += 1

        kept_area = float(np.count_nonzero(keep))
        removed_fraction = 0.0 if original_area <= 0 else float(max(0.0, original_area - kept_area) / original_area)
        kept_fraction = 0.0 if original_area <= 0 else float(kept_area / original_area)
        return keep, {
            "final_pixel_component_cleanup_enabled": 1.0,
            "final_pixel_component_cleanup_kept_fraction": kept_fraction,
            "final_pixel_component_cleanup_removed_fraction": removed_fraction,
            "final_pixel_component_cleanup_removed_components": float(removed_components),
        }

    def _apply_final_pixel_source_composite_to_frames(
        self,
        *,
        edited_frames_bgr: list[np.ndarray],
        source_frames_bgr: list[np.ndarray],
        composite_mask: torch.Tensor,
        anchor_mask: torch.Tensor | None = None,
    ) -> tuple[list[np.ndarray], dict[str, float]]:
        frame_count = min(len(edited_frames_bgr), len(source_frames_bgr))
        if frame_count <= 0:
            return edited_frames_bgr, {
                "final_pixel_edit_mask_coverage_pre_feather": 0.0,
                "final_pixel_edit_mask_coverage": 0.0,
                "final_pixel_keep_mask_coverage": 0.0,
            }

        height, width = edited_frames_bgr[0].shape[:2]
        pixel_mask = F.interpolate(
            composite_mask.float(),
            size=(frame_count, height, width),
            mode="trilinear",
            align_corners=False,
        ).clamp(0.0, 1.0)
        pixel_anchor_np: np.ndarray | None = None
        if anchor_mask is not None:
            pixel_anchor = F.interpolate(
                anchor_mask.float(),
                size=(frame_count, height, width),
                mode="trilinear",
                align_corners=False,
            ).clamp(0.0, 1.0)
            pixel_anchor_np = pixel_anchor.detach().cpu().numpy()[0, 0]
        pre_feather_cov = self._mask_coverage(pixel_mask)
        pixel_mask_np = pixel_mask.detach().cpu().numpy()[0, 0]
        temporal_seed_distance_np = np.zeros_like(pixel_mask_np, dtype=np.float32)
        cleanup_kept_fraction = 0.0
        cleanup_removed_fraction = 0.0
        cleanup_removed_components = 0.0

        if self.final_pixel_composite_expand_radius > 0 and self.final_pixel_composite_mode != "local_band_lock":
            radius = int(self.final_pixel_composite_expand_radius)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (2 * radius + 1, 2 * radius + 1),
            )
            for idx in range(frame_count):
                pixel_mask_np[idx] = cv2.dilate(pixel_mask_np[idx], kernel, iterations=1)
            pixel_mask_np = np.clip(pixel_mask_np, 0.0, 1.0)

        if self.final_pixel_composite_mode == "top_rect_source_lock":
            top_rows_lock = max(0, min(height, int(round(height * self.final_pixel_composite_rect_top_ratio))))
            transition_radius = max(0, int(self.final_pixel_composite_feather_radius))
            for idx in range(frame_count):
                alpha = np.ones((height, width), dtype=np.float32)
                if top_rows_lock > 0:
                    alpha[:top_rows_lock, :] = 0.0
                if transition_radius > 0 and top_rows_lock < height:
                    band_end = min(height, top_rows_lock + transition_radius)
                    if band_end > top_rows_lock:
                        ramp = np.linspace(0.0, 1.0, band_end - top_rows_lock, endpoint=False, dtype=np.float32)
                        alpha[top_rows_lock:band_end, :] = np.maximum(alpha[top_rows_lock:band_end, :], ramp[:, None])
                pixel_mask_np[idx] = alpha
                temporal_seed_distance_np[idx] = cv2.distanceTransform(
                    (alpha <= float(self.final_pixel_composite_mask_threshold)).astype(np.uint8),
                    cv2.DIST_L2,
                    5,
                )
        elif self.final_pixel_composite_mode == "distance_band":
            transition_radius = max(0, int(self.final_pixel_composite_feather_radius))
            threshold = float(self.final_pixel_composite_mask_threshold)
            for idx in range(frame_count):
                seed = (pixel_mask_np[idx] >= threshold).astype(np.uint8)
                temporal_seed_distance_np[idx] = cv2.distanceTransform((1 - seed).astype(np.uint8), cv2.DIST_L2, 5)
                if transition_radius <= 0:
                    pixel_mask_np[idx] = seed.astype(np.float32)
                    continue
                outside_dist = temporal_seed_distance_np[idx]
                alpha = np.clip(1.0 - (outside_dist / float(transition_radius)), 0.0, 1.0)
                alpha[seed > 0] = 1.0
                pixel_mask_np[idx] = alpha.astype(np.float32)
        elif self.final_pixel_composite_mode == "local_band_lock":
            transition_radius = max(0, int(self.final_pixel_composite_feather_radius))
            threshold = float(self.final_pixel_composite_mask_threshold)
            expand_radius = max(0, int(self.final_pixel_composite_expand_radius))
            if expand_radius > 0:
                expand_kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE,
                    (2 * expand_radius + 1, 2 * expand_radius + 1),
                )
            else:
                    expand_kernel = None
            for idx in range(frame_count):
                seed = (pixel_mask_np[idx] >= threshold).astype(np.uint8)
                if pixel_anchor_np is not None:
                    cleaned_seed, cleanup_diag = self._cleanup_seed_components(
                        seed_mask=seed,
                        anchor_mask=(pixel_anchor_np[idx] >= 0.05).astype(np.uint8),
                    )
                    seed = cleaned_seed
                    cleanup_kept_fraction += float(cleanup_diag["final_pixel_component_cleanup_kept_fraction"])
                    cleanup_removed_fraction += float(cleanup_diag["final_pixel_component_cleanup_removed_fraction"])
                    cleanup_removed_components += float(cleanup_diag["final_pixel_component_cleanup_removed_components"])
                temporal_seed_distance_np[idx] = cv2.distanceTransform((1 - seed).astype(np.uint8), cv2.DIST_L2, 5)
                support = seed
                if expand_kernel is not None:
                    support = cv2.dilate(support, expand_kernel, iterations=1)
                if transition_radius <= 0:
                    pixel_mask_np[idx] = support.astype(np.float32)
                    continue
                outside_dist = cv2.distanceTransform((1 - support).astype(np.uint8), cv2.DIST_L2, 5)
                alpha = np.clip(1.0 - (outside_dist / float(transition_radius)), 0.0, 1.0)
                alpha[support > 0] = 1.0
                pixel_mask_np[idx] = alpha.astype(np.float32)
        else:
            if self.final_pixel_composite_feather_radius > 0:
                kernel = 2 * self.final_pixel_composite_feather_radius + 1
                for idx in range(frame_count):
                    pixel_mask_np[idx] = cv2.GaussianBlur(
                        pixel_mask_np[idx],
                        (kernel, kernel),
                        sigmaX=0,
                        sigmaY=0,
                        borderType=cv2.BORDER_REPLICATE,
                    )
                pixel_mask_np = np.clip(pixel_mask_np, 0.0, 1.0)

            if self.final_pixel_composite_hard_mask:
                pixel_mask_np = (pixel_mask_np >= float(self.final_pixel_composite_mask_threshold)).astype(np.float32)
            threshold = float(self.final_pixel_composite_mask_threshold)
            for idx in range(frame_count):
                seed = (pixel_mask_np[idx] >= threshold).astype(np.uint8)
                temporal_seed_distance_np[idx] = cv2.distanceTransform((1 - seed).astype(np.uint8), cv2.DIST_L2, 5)

        collapse_coverage = 0.0
        collapse_top_band = 0.0
        collapse_top_right = 0.0
        collapse_ratio_mean = 0.0
        collapse_ratio_top_right = 0.0
        collapse_excess_mean = 0.0
        collapse_excess_top_right = 0.0
        collapse_hard_lock_coverage = 0.0
        collapse_hard_lock_top_right = 0.0
        if self.final_pixel_temporal_collapse_enabled and frame_count > 1:
            edited_delta_np = self._compute_framewise_temporal_delta(edited_frames_bgr)
            source_delta_np = self._compute_framewise_temporal_delta(source_frames_bgr)
            eps = 1e-4
            ratio_threshold = float(self.final_pixel_temporal_collapse_ratio_threshold)
            ratio_span = float(self.final_pixel_temporal_collapse_ratio_span)
            abs_margin = float(self.final_pixel_temporal_collapse_abs_margin)
            distance_radius = float(self.final_pixel_temporal_collapse_distance_radius)
            blur_radius = int(self.final_pixel_temporal_collapse_blur_radius)
            hard_lock = bool(self.final_pixel_temporal_collapse_hard_lock)
            hard_threshold = float(self.final_pixel_temporal_collapse_hard_threshold)
            collapse_strength_np = np.zeros_like(pixel_mask_np, dtype=np.float32)
            collapse_hard_mask_np = np.zeros_like(pixel_mask_np, dtype=np.float32)
            ratio_np = edited_delta_np / np.maximum(source_delta_np, eps)
            excess_np = np.maximum(edited_delta_np - source_delta_np - abs_margin, 0.0)
            for idx in range(frame_count):
                far_field = temporal_seed_distance_np[idx] >= distance_radius
                if not np.any(far_field):
                    continue
                strength = np.clip((ratio_np[idx] - ratio_threshold) / ratio_span, 0.0, 1.0)
                strength *= (excess_np[idx] > 0.0).astype(np.float32)
                strength *= far_field.astype(np.float32)
                if blur_radius > 0:
                    kernel = 2 * blur_radius + 1
                    strength = cv2.GaussianBlur(
                        strength.astype(np.float32),
                        (kernel, kernel),
                        sigmaX=0,
                        sigmaY=0,
                        borderType=cv2.BORDER_REPLICATE,
                    )
                strength = np.clip(strength, 0.0, 1.0)
                if hard_lock:
                    hard_mask = strength >= hard_threshold
                    pixel_mask_np[idx][hard_mask] = 0.0
                    pixel_mask_np[idx][~hard_mask] *= (1.0 - strength[~hard_mask])
                    collapse_hard_mask_np[idx] = hard_mask.astype(np.float32)
                else:
                    pixel_mask_np[idx] *= (1.0 - strength)
                collapse_strength_np[idx] = strength.astype(np.float32)

            top_rows = max(1, int(round(height * 0.30)))
            right_cols = max(1, int(round(width * 0.35)))
            top_band_collapse = collapse_strength_np[:, :top_rows, :]
            top_right_collapse = collapse_strength_np[:, :top_rows, width - right_cols :]
            top_right_hard_lock = collapse_hard_mask_np[:, :top_rows, width - right_cols :]
            top_band_ratio = ratio_np[:, :top_rows, :]
            top_right_ratio = ratio_np[:, :top_rows, width - right_cols :]
            top_band_excess = excess_np[:, :top_rows, :]
            top_right_excess = excess_np[:, :top_rows, width - right_cols :]
            collapse_coverage = float(np.mean(collapse_strength_np > 0.05))
            collapse_top_band = float(np.mean(top_band_collapse))
            collapse_top_right = float(np.mean(top_right_collapse))
            collapse_ratio_mean = float(np.mean(np.clip(ratio_np, 0.0, 10.0)))
            collapse_ratio_top_right = float(np.mean(np.clip(top_right_ratio, 0.0, 10.0)))
            collapse_excess_mean = float(np.mean(excess_np))
            collapse_excess_top_right = float(np.mean(top_right_excess))
            collapse_hard_lock_coverage = float(np.mean(collapse_hard_mask_np > 0.5))
            collapse_hard_lock_top_right = float(np.mean(top_right_hard_lock > 0.5))

        top_rows = max(1, int(round(height * 0.30)))
        right_cols = max(1, int(round(width * 0.35)))
        top_band = pixel_mask_np[:, :top_rows, :]
        top_right = pixel_mask_np[:, :top_rows, width - right_cols :]

        composited_frames: list[np.ndarray] = []
        for idx in range(frame_count):
            alpha = pixel_mask_np[idx][..., None].astype(np.float32)
            src = source_frames_bgr[idx].astype(np.float32)
            edited = edited_frames_bgr[idx].astype(np.float32)
            mixed = src * (1.0 - alpha) + edited * alpha
            composited_frames.append(np.clip(np.rint(mixed), 0.0, 255.0).astype(np.uint8))

        return composited_frames, {
            "final_pixel_edit_mask_coverage_pre_feather": float(pre_feather_cov),
            "final_pixel_edit_mask_coverage": float(np.mean(pixel_mask_np)),
            "final_pixel_keep_mask_coverage": float(np.mean(1.0 - pixel_mask_np)),
            "final_pixel_alpha_fraction_le_0_05": float(np.mean(pixel_mask_np <= 0.05)),
            "final_pixel_alpha_fraction_le_0_25": float(np.mean(pixel_mask_np <= 0.25)),
            "final_pixel_alpha_fraction_ge_0_75": float(np.mean(pixel_mask_np >= 0.75)),
            "final_pixel_alpha_fraction_ge_0_95": float(np.mean(pixel_mask_np >= 0.95)),
            "final_pixel_alpha_mean_top_band": float(np.mean(top_band)),
            "final_pixel_alpha_mean_top_right": float(np.mean(top_right)),
            "final_pixel_source_lock_fraction_top_band_strict": float(np.mean(top_band <= 0.05)),
            "final_pixel_source_lock_fraction_top_right_strict": float(np.mean(top_right <= 0.05)),
            "final_pixel_source_lock_fraction_top_band_soft": float(np.mean(top_band <= 0.25)),
            "final_pixel_source_lock_fraction_top_right_soft": float(np.mean(top_right <= 0.25)),
            "final_pixel_component_cleanup_kept_fraction": float(cleanup_kept_fraction / max(1, frame_count)),
            "final_pixel_component_cleanup_removed_fraction": float(cleanup_removed_fraction / max(1, frame_count)),
            "final_pixel_component_cleanup_removed_components": float(cleanup_removed_components / max(1, frame_count)),
            "final_pixel_temporal_collapse_coverage": float(collapse_coverage),
            "final_pixel_temporal_collapse_mean_top_band": float(collapse_top_band),
            "final_pixel_temporal_collapse_mean_top_right": float(collapse_top_right),
            "final_pixel_temporal_collapse_hard_lock_coverage": float(collapse_hard_lock_coverage),
            "final_pixel_temporal_collapse_hard_lock_top_right": float(collapse_hard_lock_top_right),
            "final_pixel_temporal_raw_delta_ratio_mean": float(collapse_ratio_mean),
            "final_pixel_temporal_raw_delta_ratio_top_right": float(collapse_ratio_top_right),
            "final_pixel_temporal_raw_delta_excess_mean": float(collapse_excess_mean),
            "final_pixel_temporal_raw_delta_excess_top_right": float(collapse_excess_top_right),
        }

    def _resolve_final_pixel_composite_mask(
        self,
        *,
        final_edit_mask: torch.Tensor,
        associated_mask_pre_dilate: torch.Tensor,
        associated_mask_post_dilate: torch.Tensor,
        core_mask: torch.Tensor,
    ) -> torch.Tensor:
        source = self.final_pixel_composite_mask_source
        if source == "associated_pre_dilate":
            return associated_mask_pre_dilate.to(dtype=final_edit_mask.dtype)
        if source == "associated_post_dilate":
            return associated_mask_post_dilate.to(dtype=final_edit_mask.dtype)
        if source == "core":
            return core_mask.to(dtype=final_edit_mask.dtype)
        return final_edit_mask.to(dtype=final_edit_mask.dtype)

    def inpaint_video(
        self,
        *,
        frames_bgr: list[np.ndarray],
        masks: list[np.ndarray],
        fps: float,
        output_video_no_audio: Path,
        inpaint_radius: int,
        target_prompt: str,
        source_prompt: str,
        seed: int,
        object_query_terms: list[str] | None = None,
        effect_query_terms: list[str] | None = None,
        detailed_diagnostics: bool = False,
    ) -> None:
        del inpaint_radius  # Not used in RF edit loop.
        self.last_diagnostics = {}

        if not frames_bgr:
            raise ValueError("No frames provided for Hunyuan inpainting.")

        input_frame_count = len(frames_bgr)
        frames_bgr, masks = self._normalize_frame_count(frames_bgr, masks)
        frame_count = len(frames_bgr)
        source_frames_bgr = frames_bgr
        output_height, output_width = frames_bgr[0].shape[:2]
        pad_bottom, pad_right = self._padding_to_multiple(output_height, output_width, multiple=16)
        frames_bgr, masks = self._pad_frames_and_masks(
            frames_bgr,
            masks,
            pad_bottom=pad_bottom,
            pad_right=pad_right,
        )
        height, width = frames_bgr[0].shape[:2]

        inversion_prompt = source_prompt or target_prompt or "a clean static background scene"
        denoise_prompt, query_prompt = self._extract_denoise_and_query_prompts(
            source_prompt=source_prompt,
            target_prompt=target_prompt,
            inversion_prompt=inversion_prompt,
        )
        explicit_object_terms = self._normalize_query_terms(object_query_terms or self.explicit_object_query_terms)
        explicit_effect_terms = self._normalize_query_terms(effect_query_terms or self.explicit_effect_query_terms)
        diag: dict[str, object] = {
            "editor_mode": "paper_repro",
            "diagnostics_detail": "detailed" if detailed_diagnostics else "production",
            "rf_steps": int(self.rf_steps),
            "inversion_cfg": float(self.inversion_cfg),
            "denoise_cfg": float(self.denoise_cfg),
            "source_prompt": str(source_prompt or ""),
            "target_prompt": str(target_prompt or ""),
            "inversion_prompt": str(inversion_prompt or ""),
            "denoise_prompt": str(denoise_prompt or ""),
            "query_prompt": str(query_prompt or ""),
            "input_frame_size": {"height": int(output_height), "width": int(output_width)},
            "working_frame_size": {"height": int(height), "width": int(width)},
            "input_padding": {"bottom": int(pad_bottom), "right": int(pad_right)},
            "use_value_feature_copy": bool(self.use_value_feature_copy),
            "value_copy_mask_mode": str(self.value_copy_mask_mode),
            "value_copy_blend": float(self.value_copy_blend),
            "value_copy_store_device": str(self.value_copy_store_device),
            "value_copy_blend_late_after_step": int(self.value_copy_blend_late_after_step),
            "value_copy_blend_late_value": (
                float(self.value_copy_blend_late_value) if self.value_copy_blend_late_value is not None else None
            ),
            "value_copy_blend_late_local_after_step": int(self.value_copy_blend_late_local_after_step),
            "value_copy_blend_late_local_value": (
                float(self.value_copy_blend_late_local_value) if self.value_copy_blend_late_local_value is not None else None
            ),
            "value_copy_blend_late_local_spatial_radius": int(self.value_copy_blend_late_local_spatial_radius),
            "value_copy_blend_late_local_mode": str(self.value_copy_blend_late_local_mode),
            "use_latent_copyback": bool(self.use_latent_copyback),
            "use_direct_attention_scaling": bool(self.use_direct_attention_scaling),
            "attention_scale_exclude_text_queries": bool(self.attention_scale_exclude_text_queries),
            "use_associated_effect_mask": bool(self.use_associated_effect_mask),
            "associated_effect_assoc_mode": str(self.associated_effect_assoc_mode),
            "associated_effect_final_threshold_scale": float(self.associated_effect_final_threshold_scale),
            "restrict_attention_to_core_mask": bool(self.restrict_attention_to_core_mask),
            "use_union_reinit_mask": bool(self.use_union_reinit_mask),
            "adaptive_mask_num_steps": int(self.adaptive_mask_num_steps),
            "adaptive_mask_threshold_scale": float(self.adaptive_mask_threshold_scale),
            "adaptive_post_connect_to_core": bool(self.adaptive_post_connect_to_core),
            "adaptive_gate_to_proposal_envelope": bool(self.adaptive_gate_to_proposal_envelope),
            "adaptive_proposal_dilate_tokens": int(self.adaptive_proposal_dilate_tokens),
            "reinit_random_noise_ratio": float(self.reinit_random_noise_ratio),
            "preserve_full_edit_region_on_restore": bool(self.preserve_full_edit_region_on_restore),
            "value_copy_exclude_ae_only_after_step": int(self.value_copy_exclude_ae_only_after_step),
            "core_reinit_ratio": (
                float(self.core_reinit_ratio) if self.core_reinit_ratio is not None else None
            ),
            "ae_reinit_ratio": (
                float(self.ae_reinit_ratio) if self.ae_reinit_ratio is not None else None
            ),
            "core_context_blend": float(self.core_context_blend),
            "core_context_fill_iterations": int(self.core_context_fill_iterations),
            "copyback_keep_mask_hard": bool(self.copyback_keep_mask_hard),
            "copyback_keep_mask_threshold": float(self.copyback_keep_mask_threshold),
            "apply_final_source_blend": bool(self.apply_final_source_blend),
            "final_blend_hard_mask": bool(self.final_blend_hard_mask),
            "final_blend_mask_threshold": float(self.final_blend_mask_threshold),
            "apply_final_pixel_source_composite": bool(self.apply_final_pixel_source_composite),
            "final_pixel_composite_mask_source": str(self.final_pixel_composite_mask_source),
            "final_pixel_composite_mode": str(self.final_pixel_composite_mode),
            "final_pixel_composite_expand_radius": int(self.final_pixel_composite_expand_radius),
            "final_pixel_composite_hard_mask": bool(self.final_pixel_composite_hard_mask),
            "final_pixel_composite_mask_threshold": float(self.final_pixel_composite_mask_threshold),
            "final_pixel_composite_feather_radius": int(self.final_pixel_composite_feather_radius),
            "final_pixel_composite_rect_top_ratio": float(self.final_pixel_composite_rect_top_ratio),
            "final_pixel_temporal_collapse_enabled": bool(self.final_pixel_temporal_collapse_enabled),
            "final_pixel_temporal_collapse_distance_radius": int(self.final_pixel_temporal_collapse_distance_radius),
            "final_pixel_temporal_collapse_ratio_threshold": float(self.final_pixel_temporal_collapse_ratio_threshold),
            "final_pixel_temporal_collapse_ratio_span": float(self.final_pixel_temporal_collapse_ratio_span),
            "final_pixel_temporal_collapse_abs_margin": float(self.final_pixel_temporal_collapse_abs_margin),
            "final_pixel_temporal_collapse_blur_radius": int(self.final_pixel_temporal_collapse_blur_radius),
            "final_pixel_temporal_collapse_hard_lock": bool(self.final_pixel_temporal_collapse_hard_lock),
            "final_pixel_temporal_collapse_hard_threshold": float(self.final_pixel_temporal_collapse_hard_threshold),
            "final_pixel_component_cleanup_enabled": bool(self.final_pixel_component_cleanup_enabled),
            "final_pixel_component_cleanup_anchor_expand_radius": int(
                self.final_pixel_component_cleanup_anchor_expand_radius
            ),
            "final_pixel_component_cleanup_max_distance": int(self.final_pixel_component_cleanup_max_distance),
            "final_pixel_component_cleanup_min_area": int(self.final_pixel_component_cleanup_min_area),
        }
        diag["input_frame_count"] = int(input_frame_count)
        diag["normalized_frame_count"] = int(frame_count)
        diag["dropped_frame_count"] = int(max(0, input_frame_count - frame_count))
        diag["padded_frame_count"] = int(max(0, frame_count - input_frame_count))
        diag["frame_normalization_rule"] = "ceil_to_4n_plus_1_by_tail_duplication"
        if explicit_object_terms or explicit_effect_terms:
            diag["explicit_query_terms"] = {
                "object": [str(t) for t in explicit_object_terms],
                "effect": [str(t) for t in explicit_effect_terms],
            }

        phase_times: dict[str, float] = {}
        phase_start = time.perf_counter()

        def _sync_cuda() -> None:
            if torch.cuda.is_available():
                torch.cuda.synchronize(self.device)

        def _mark_phase(name: str) -> None:
            nonlocal phase_start
            _sync_cuda()
            now = time.perf_counter()
            phase_times[name] = round(float(now - phase_start), 4)
            phase_start = now

        _mark_phase("setup")

        with torch.inference_mode():
            source_latents = self._encode_video_latents(frames_bgr)
            _mark_phase("vae_encode")
            latent_t = int(source_latents.shape[2]) if source_latents.dim() >= 5 else 0
            diag["latent_frame_count"] = latent_t
            diag["source_frames_per_latent_frame"] = (
                float(frame_count) / float(latent_t) if latent_t > 0 else 0.0
            )
            latent_mask_np = self._build_latent_mask(masks, tuple(source_latents.shape))
            core_mask = torch.from_numpy(latent_mask_np).to(device=self.device, dtype=source_latents.dtype)
            core_token_mask = self._latent_mask_to_token_mask(core_mask)
            diag["core_latent_mask_coverage"] = self._mask_coverage(core_mask)
            diag["core_token_mask_coverage"] = self._mask_coverage(core_token_mask)
            text_query_masks = self._build_text_query_masks(
                query_prompt or denoise_prompt,
                extract_prompt=query_prompt,
                scene_context_prompt=source_prompt,
                explicit_object_terms=explicit_object_terms,
                explicit_effect_terms=explicit_effect_terms,
            )
            object_query_terms = text_query_masks.get("object_terms") or []
            effect_query_terms = text_query_masks.get("effect_terms") or []
            scene_context_terms = text_query_masks.get("scene_context_terms") or []
            text_combined_mask = text_query_masks.get("combined")
            text_object_mask = text_query_masks.get("object")
            text_effect_mask = text_query_masks.get("effect")
            diag["query_terms"] = {
                "object": [str(t) for t in object_query_terms],
                "effect": [str(t) for t in effect_query_terms],
                "scene_context": [str(t) for t in scene_context_terms],
            }
            diag["query_term_extraction_mode"] = (
                "explicit_terms" if (explicit_object_terms or explicit_effect_terms) else "paper_repro_removal_clause"
            )
            diag["text_query_token_counts"] = {
                "valid_text_tokens": int(text_query_masks.get("valid_text_tokens") or 0),
                "combined": int(text_combined_mask.sum().item()) if text_combined_mask is not None else 0,
                "object": int(text_object_mask.sum().item()) if text_object_mask is not None else 0,
                "effect": int(text_effect_mask.sum().item()) if text_effect_mask is not None else 0,
            }
            model = getattr(self.sampler, "model", None)
            single_layer_start = None
            if model is not None:
                single_layer_start = int(len(getattr(model, "double_blocks", [])))
            attention_collector = AssociatedEffectAttentionCollector(
                query_token_mask=core_token_mask,
                text_query_mask=text_combined_mask,
                text_object_query_mask=text_object_mask,
                text_effect_query_mask=text_effect_mask,
                collector_mode="paper_repro",
                proposal_step_ids=self.associated_effect_step_ids,
                total_steps=int(self.rf_steps),
                adaptive_window_steps=int(self.adaptive_mask_num_steps),
                single_layer_start=single_layer_start,
                adaptive_single_only=True,
                collect_every=self.associated_effect_collect_every,
                max_calls=self.associated_effect_max_calls,
                max_heads=self.associated_effect_max_heads,
                max_query_tokens=self.associated_effect_query_tokens,
                quantile=self.associated_effect_quantile,
                min_extra_tokens=self.associated_effect_min_extra_tokens,
                max_extra_ratio=self.associated_effect_max_extra_ratio,
                locality_radius_tokens=self.associated_effect_locality_radius_tokens,
                spatial_smooth_radius=self.associated_effect_spatial_smooth_radius,
                adaptive_quantile=self.adaptive_mask_quantile,
                adaptive_mask_threshold_scale=self.adaptive_mask_threshold_scale,
                adaptive_min_extra_tokens=self.adaptive_mask_min_extra_tokens,
                adaptive_max_extra_ratio=self.adaptive_mask_max_extra_ratio,
                adaptive_locality_radius_tokens=self.adaptive_mask_locality_radius_tokens,
                adaptive_spatial_smooth_radius=self.adaptive_mask_spatial_smooth_radius,
                assoc_mode=self.associated_effect_assoc_mode,
                final_mask_threshold_scale=self.associated_effect_final_threshold_scale,
            )
            _mark_phase("pre_inversion_setup")
            inversion_scale_stats: dict[str, object] = {}
            inversion_scale_control = None
            if self.use_direct_attention_scaling:
                inversion_scale_control = {
                    "mode": "inversion",
                    "token_masks": core_token_mask.detach().to(dtype=torch.bool, device=self.device),
                    "active_steps": int(self.inversion_attention_scale_steps),
                    "apply_last_steps": True,
                    "total_steps": int(self.rf_steps),
                    "scale_c": float(self.attention_scale_c),
                    "scale_b": 1.0,
                    "exclude_text_queries": bool(self.attention_scale_exclude_text_queries),
                    "stats": inversion_scale_stats,
                }
            value_feature_bank: dict[tuple[int, int], torch.Tensor] = {}
            value_copy_layer_ids = self._select_value_copy_layers()
            value_copy_step_ids = self._select_value_copy_steps()
            value_capture_stats: dict[str, int | float] = {}
            value_apply_stats: dict[str, int | float] = {}
            diag["value_copy_layer_count"] = int(len(value_copy_layer_ids))
            diag["value_copy_step_count"] = int(len(value_copy_step_ids))
            diag["value_copy_layer_minmax"] = (
                [int(min(value_copy_layer_ids)), int(max(value_copy_layer_ids))]
                if value_copy_layer_ids
                else []
            )
            diag["value_copy_step_ids"] = [int(s) for s in value_copy_step_ids]
            inversion_value_control = None
            if self.use_value_feature_copy and value_copy_layer_ids and value_copy_step_ids:
                inversion_value_control = {
                    "mode": "capture",
                    "layer_ids": value_copy_layer_ids,
                    "step_ids": value_copy_step_ids,
                    "step_tolerance": int(self.value_copy_step_tolerance),
                    "total_steps": int(self.rf_steps),
                    "feature_bank": value_feature_bank,
                    "store_device": str(self.value_copy_store_device),
                    "stats": value_capture_stats,
                }

            inverted_noise, inversion_steps = self._run_rf_pass(
                latents=source_latents,
                prompt=inversion_prompt,
                video_length=frame_count,
                height=height,
                width=width,
                reverse=False,
                guidance_scale=self.inversion_cfg,
                attention_collector=attention_collector,
                attention_scale_control=inversion_scale_control,
                value_feature_control=inversion_value_control,
                capture_step_latents=bool(self.use_latent_copyback),
            )
            _mark_phase("rf_inversion")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            associated_token_mask = attention_collector.build_associated_token_mask(core_token_mask)
            if not self.use_associated_effect_mask:
                associated_token_mask = core_token_mask.clone()
            adaptive_token_masks = attention_collector.build_adaptive_token_masks(
                core_token_mask=core_token_mask,
                num_steps=self.rf_steps,
                active_steps=self.adaptive_mask_num_steps,
                mirror_step_index=True,
                fallback_to_core_after_window=True,
            )
            exact_step_indices = self._diagnostic_exact_step_indices(
                total_steps=int(self.rf_steps),
                active_steps=int(self.adaptive_mask_num_steps),
            )
            diag["adaptive_mask_policy"] = {
                "num_steps": int(self.rf_steps),
                "active_steps": int(self.adaptive_mask_num_steps),
                "mirror_step_index": True,
                "fallback_to_core_after_window_pre_ae": True,
                "post_ae_connect_to_core": bool(self.adaptive_post_connect_to_core),
                "gate_to_proposal_envelope": bool(self.adaptive_gate_to_proposal_envelope),
                "proposal_envelope_dilate_tokens": int(self.adaptive_proposal_dilate_tokens),
                "post_ae_hold_last_active_mask": True,
                "exact_step_indices": sorted(int(s) for s in exact_step_indices),
            }
            diag["attention_collector"] = attention_collector.get_stats()
            if detailed_diagnostics:
                diag["associated_effect_visual_diagnostics"] = attention_collector.get_visual_diagnostics()
            diag["adaptive_token_mask_steps_pre_ae"] = self._summarize_token_mask_step_sequence(
                adaptive_token_masks,
                token_shape=core_token_mask.shape[-3:],
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            adaptive_active_steps = max(1, min(int(self.rf_steps), int(self.adaptive_mask_num_steps)))
            proposal_envelope_token_mask = None
            if self.adaptive_gate_to_proposal_envelope:
                proposal_envelope_token_mask = attention_collector.build_proposal_envelope_mask(
                    reference_mask=core_token_mask,
                    dilate_radius_tokens=self.adaptive_proposal_dilate_tokens,
                )
            if proposal_envelope_token_mask is not None:
                diag["proposal_envelope_token_mask"] = AssociatedEffectAttentionCollector._summarize_binary_mask(
                    proposal_envelope_token_mask.to(dtype=torch.bool),
                    token_shape=core_token_mask.shape[-3:],
                    grid_size=12,
                )
                diag["adaptive_mask_policy"]["proposal_envelope_available"] = True
            else:
                diag["proposal_envelope_token_mask"] = None
                diag["adaptive_mask_policy"]["proposal_envelope_available"] = False
            adaptive_token_masks = [
                (
                    torch.maximum(
                        associated_token_mask,
                        (
                            (step_mask.to(dtype=torch.bool) & proposal_envelope_token_mask.to(dtype=torch.bool))
                            if proposal_envelope_token_mask is not None
                            else step_mask.to(dtype=torch.bool)
                        ).to(dtype=core_token_mask.dtype)
                    )
                    if step_idx < adaptive_active_steps
                    else step_mask
                ).to(dtype=core_token_mask.dtype)
                for step_idx, step_mask in enumerate(adaptive_token_masks)
            ]
            if self.adaptive_post_connect_to_core:
                adaptive_token_masks = [
                    self._connected_token_mask_touching_anchor(step_mask, anchor_mask=core_token_mask)
                    for step_mask in adaptive_token_masks
                ]
            if adaptive_token_masks:
                hold_idx = max(0, min(len(adaptive_token_masks) - 1, adaptive_active_steps - 1))
                held_mask = adaptive_token_masks[hold_idx].clone()
                adaptive_token_masks = [
                    (held_mask.clone() if step_idx >= adaptive_active_steps else step_mask)
                    for step_idx, step_mask in enumerate(adaptive_token_masks)
                ]
            diag["adaptive_token_mask_steps_post_ae"] = self._summarize_token_mask_step_sequence(
                adaptive_token_masks,
                token_shape=core_token_mask.shape[-3:],
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            union_token_mask = torch.maximum(core_token_mask, associated_token_mask)
            if detailed_diagnostics:
                diag["final_fused_foreground_token_mask"] = attention_collector.get_visual_diagnostics().get(
                    "final_fused_foreground_token_mask"
                )
            associated_mask = self._token_mask_to_latent_mask(associated_token_mask, source_latents.shape)
            associated_mask = torch.maximum(associated_mask, core_mask)
            associated_mask_pre_dilate = associated_mask.clone()
            union_mask = torch.maximum(core_mask, associated_mask)
            diag["associated_token_mask_coverage"] = self._mask_coverage(associated_token_mask)
            diag["associated_latent_mask_coverage"] = self._mask_coverage(associated_mask)
            diag["associated_latent_mask_coverage_pre_dilate"] = self._mask_coverage(associated_mask_pre_dilate)
            diag["union_latent_mask_coverage_pre_dilate"] = self._mask_coverage(union_mask)
            diag["associated_latent_mask_pre_dilate_exact"] = AssociatedEffectAttentionCollector._summarize_exact_binary_mask(
                associated_mask_pre_dilate,
                token_shape=associated_mask_pre_dilate.shape[-3:],
            )
            diag["union_latent_mask_pre_dilate_exact"] = AssociatedEffectAttentionCollector._summarize_exact_binary_mask(
                union_mask,
                token_shape=union_mask.shape[-3:],
            )
            adaptive_latent_masks = [
                torch.maximum(
                    self._token_mask_to_latent_mask(step_mask, source_latents.shape),
                    core_mask,
                ).to(dtype=source_latents.dtype)
                for step_mask in adaptive_token_masks
            ]
            source_reference_schedule: list[torch.Tensor] = []
            if self.use_latent_copyback and inversion_steps:
                for step_idx in range(self.rf_steps):
                    inversion_idx = self.rf_steps - 2 - step_idx
                    if 0 <= inversion_idx < len(inversion_steps):
                        source_reference_schedule.append(inversion_steps[inversion_idx])
                    else:
                        source_reference_schedule.append(source_latents)
            inversion_steps = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if self.associated_effect_dilate_latent > 0:
                associated_mask = self._dilate_latent_mask(
                    associated_mask,
                    spatial_radius=self.associated_effect_dilate_latent,
                    temporal_radius=0,
                )
                adaptive_latent_masks = [
                    self._dilate_latent_mask(m, spatial_radius=self.associated_effect_dilate_latent, temporal_radius=0)
                    for m in adaptive_latent_masks
                ]
                union_mask = torch.maximum(union_mask, associated_mask)
            base_edit_mask = union_mask if self.use_union_reinit_mask else core_mask
            base_edit_mask_hard = base_edit_mask.clone()
            diag["union_latent_mask_coverage"] = self._mask_coverage(union_mask)
            diag["associated_latent_mask_exact"] = AssociatedEffectAttentionCollector._summarize_exact_binary_mask(
                associated_mask,
                token_shape=associated_mask.shape[-3:],
            )
            diag["union_latent_mask_exact"] = AssociatedEffectAttentionCollector._summarize_exact_binary_mask(
                union_mask,
                token_shape=union_mask.shape[-3:],
            )
            diag["base_edit_mask_coverage_pre_feather"] = self._mask_coverage(base_edit_mask)
            diag["base_edit_mask_hard_exact"] = AssociatedEffectAttentionCollector._summarize_exact_binary_mask(
                base_edit_mask_hard,
                token_shape=base_edit_mask_hard.shape[-3:],
            )
            if self.latent_mask_feather_radius > 0:
                base_edit_mask = self._feather_latent_mask(
                    base_edit_mask,
                    spatial_radius=self.latent_mask_feather_radius,
                )
            diag["base_edit_mask_coverage"] = self._mask_coverage(base_edit_mask)
            diag["base_edit_mask_exact"] = AssociatedEffectAttentionCollector._summarize_exact_binary_mask(
                base_edit_mask,
                token_shape=base_edit_mask.shape[-3:],
            )
            _mark_phase("adaptive_mask_build")
            steps = max(1, int(self.rf_steps))
            early_union_steps = 0
            if self.use_union_reinit_mask:
                ratio_steps = int(round(float(steps) * float(self.union_mask_early_step_ratio)))
                early_union_steps = min(
                    steps,
                    max(int(self.union_mask_min_early_steps), ratio_steps),
                )

            step_target_latent_masks: list[torch.Tensor] = []
            step_target_token_masks: list[torch.Tensor] = []
            step_restrict_token_masks: list[torch.Tensor] = []
            if adaptive_latent_masks:
                for step_idx in range(steps):
                    idx = min(step_idx, len(adaptive_latent_masks) - 1)
                    core_step_latent = torch.maximum(adaptive_latent_masks[idx], core_mask).to(dtype=source_latents.dtype)
                    if self.use_union_reinit_mask and step_idx < early_union_steps:
                        step_target_latent = torch.maximum(core_step_latent, union_mask).to(dtype=source_latents.dtype)
                    else:
                        step_target_latent = core_step_latent
                    if self.latent_mask_feather_radius > 0:
                        step_target_latent = self._feather_latent_mask(
                            step_target_latent,
                            spatial_radius=self.latent_mask_feather_radius,
                        )
                    step_target_latent_masks.append(step_target_latent)
            else:
                target_fallback = base_edit_mask.to(dtype=source_latents.dtype)
                step_target_latent_masks = [target_fallback for _ in range(steps)]

            if adaptive_token_masks:
                for step_idx in range(steps):
                    idx = min(step_idx, len(adaptive_token_masks) - 1)
                    core_step_token = torch.maximum(adaptive_token_masks[idx], core_token_mask).to(dtype=core_token_mask.dtype)
                    if self.use_union_reinit_mask and step_idx < early_union_steps:
                        step_target_token = torch.maximum(core_step_token, union_token_mask).to(dtype=core_token_mask.dtype)
                    else:
                        step_target_token = core_step_token
                    # Restriction mask semantics: when enabled, constrain denoise
                    # controls to the user-provided core object region.
                    step_restrict_token = core_token_mask.to(dtype=core_token_mask.dtype)
                    step_target_token_masks.append(step_target_token)
                    step_restrict_token_masks.append(step_restrict_token)
            else:
                step_target_token_masks = [
                    (union_token_mask if self.use_union_reinit_mask else core_token_mask)
                    for _ in range(steps)
                ]
                step_restrict_token_masks = [core_token_mask.clone() for _ in range(steps)]
            reinit_noise_stats: dict[str, object] = {}
            reinitialized_noise = self._reinitialize_masked_latents(
                latent_noise=inverted_noise,
                latent_mask=base_edit_mask,
                core_mask=core_mask,
                associated_mask=associated_mask,
                seed=seed,
                diagnostics=reinit_noise_stats,
            )
            _mark_phase("latent_reinit")
            diag["reinit_noise_stats"] = reinit_noise_stats
            diag["reinit_masked_region_coverage"] = float(reinit_noise_stats.get("mask_coverage", 0.0))
            diag["reinit_effective_ratio"] = float(reinit_noise_stats.get("effective_reinit_ratio_masked_mean", 0.0))
            diag["reinit_variance_summary"] = {
                "edited_before": float(reinit_noise_stats.get("edited_latent_variance_before", 0.0)),
                "edited_after": float(reinit_noise_stats.get("edited_latent_variance_after", 0.0)),
                "preserved_before": float(reinit_noise_stats.get("preserved_latent_variance_before", 0.0)),
                "preserved_after": float(reinit_noise_stats.get("preserved_latent_variance_after", 0.0)),
            }
            keep_mask_soft = 1.0 - base_edit_mask if self.preserve_outside_core_mask else 1.0 - associated_mask
            keep_mask = (
                self._harden_latent_mask(keep_mask_soft, threshold=self.copyback_keep_mask_threshold)
                if self.copyback_keep_mask_hard
                else keep_mask_soft
            )
            diag["keep_mask_coverage_pre_hard"] = self._mask_coverage(keep_mask_soft)
            diag["keep_mask_coverage"] = self._mask_coverage(keep_mask)
            diag["copyback_keep_mask_softness_gain"] = float(
                self._mask_coverage(keep_mask_soft) - self._mask_coverage(keep_mask)
            )
            diag["copyback_keep_mask_soft_leak"] = self._summarize_keep_mask_leakage(
                keep_mask=keep_mask_soft,
                core_mask=core_mask,
            )
            diag["copyback_keep_mask_effective_leak"] = self._summarize_keep_mask_leakage(
                keep_mask=keep_mask,
                core_mask=core_mask,
            )
            diag["adaptive_latent_mask_schedule"] = self._summarize_mask_schedule(adaptive_latent_masks)
            diag["adaptive_latent_mask_schedule_values"] = self._mask_schedule_values(adaptive_latent_masks)
            diag["adaptive_latent_mask_steps"] = self._summarize_latent_mask_step_sequence(
                adaptive_latent_masks,
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            diag["step_target_latent_mask_schedule"] = self._summarize_mask_schedule(step_target_latent_masks)
            diag["step_target_latent_mask_schedule_values"] = self._mask_schedule_values(step_target_latent_masks)
            diag["step_target_latent_mask_steps"] = self._summarize_latent_mask_step_sequence(
                step_target_latent_masks,
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            denoise_token_masks = step_target_token_masks
            if self.restrict_attention_to_core_mask:
                restrict_masks = step_restrict_token_masks
                denoise_token_masks = [
                    (m.to(dtype=torch.bool) & restrict_masks[idx].to(dtype=torch.bool)).to(dtype=core_token_mask.dtype)
                    for idx, m in enumerate(denoise_token_masks)
                ]
            canonical_foreground_token_masks = [
                m.to(dtype=core_token_mask.dtype) for m in denoise_token_masks
            ]
            canonical_preserved_background_token_masks = self._complement_mask_schedule(
                canonical_foreground_token_masks,
                dtype=core_token_mask.dtype,
            )
            diag["mask_controller_mode"] = "single_canonical_schedule"
            diag["restore_controller_mode"] = "background_value_features_only"
            diag["canonical_foreground_token_mask_schedule"] = self._summarize_mask_schedule(
                canonical_foreground_token_masks
            )
            diag["canonical_foreground_token_mask_schedule_values"] = self._mask_schedule_values(
                canonical_foreground_token_masks
            )
            diag["canonical_foreground_token_mask_steps"] = self._summarize_token_mask_step_sequence(
                canonical_foreground_token_masks,
                token_shape=core_token_mask.shape[-3:],
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            diag["canonical_preserved_background_token_mask_schedule"] = self._summarize_mask_schedule(
                canonical_preserved_background_token_masks
            )
            diag["canonical_preserved_background_token_mask_schedule_values"] = self._mask_schedule_values(
                canonical_preserved_background_token_masks
            )
            diag["canonical_preserved_background_token_mask_steps"] = self._summarize_token_mask_step_sequence(
                canonical_preserved_background_token_masks,
                token_shape=core_token_mask.shape[-3:],
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            diag["restore_token_mask_schedule"] = self._summarize_mask_schedule(
                canonical_preserved_background_token_masks
            )
            diag["restore_token_mask_schedule_values"] = self._mask_schedule_values(
                canonical_preserved_background_token_masks
            )
            diag["foreground_token_stability"] = self._summarize_center_vs_seam_token_stability(
                canonical_foreground_token_masks
            )

            value_copy_token_masks: list[torch.Tensor] = []
            value_copy_keep_token_masks: list[torch.Tensor] | None = None
            value_copy_preserve_token_masks: list[torch.Tensor]
            value_copy_alternate_blend_token_masks: list[torch.Tensor] | None = None
            value_copy_alternate_blend_token_weights: list[torch.Tensor] | None = None
            value_copy_alternate_blend_schedule: list[float] | None = None

            value_copy_token_masks = [m.clone() for m in canonical_foreground_token_masks]
            value_copy_preserve_token_masks = [m.clone() for m in canonical_preserved_background_token_masks]
            diag["value_copy_floor_mask_mode"] = "canonical_foreground_schedule"
            diag["value_copy_floor_mask_coverage"] = self._mask_coverage(
                canonical_foreground_token_masks[0]
            ) if canonical_foreground_token_masks else 0.0
            diag["persistent_no_restore_token_mask_coverage"] = 0.0
            diag["ae_only_token_mask_coverage"] = 0.0
            diag["denoise_token_mask_schedule"] = self._summarize_mask_schedule(denoise_token_masks)
            diag["denoise_token_mask_schedule_values"] = self._mask_schedule_values(denoise_token_masks)
            diag["denoise_token_mask_steps"] = self._summarize_token_mask_step_sequence(
                denoise_token_masks,
                token_shape=core_token_mask.shape[-3:],
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            diag["edited_token_mask_schedule"] = self._summarize_mask_schedule(denoise_token_masks)
            diag["edited_token_mask_schedule_values"] = self._mask_schedule_values(denoise_token_masks)
            diag["value_copy_token_mask_schedule"] = self._summarize_mask_schedule(value_copy_token_masks)
            diag["value_copy_token_mask_schedule_values"] = self._mask_schedule_values(value_copy_token_masks)
            diag["value_copy_token_mask_steps"] = self._summarize_token_mask_step_sequence(
                value_copy_token_masks,
                token_shape=core_token_mask.shape[-3:],
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            denoise_only_values, value_only_values = self._pair_directional_coverage_values(
                canonical_foreground_token_masks, value_copy_token_masks
            )
            diag["controller_conflict_token_schedule"] = self._summarize_scalar_values(denoise_only_values)
            diag["controller_conflict_token_schedule_values"] = denoise_only_values
            diag["controller_value_only_token_schedule"] = self._summarize_scalar_values(value_only_values)
            diag["controller_value_only_token_schedule_values"] = value_only_values
            constant_base_edit_schedule = [base_edit_mask for _ in range(steps)]
            controller_alignment = {
                "canonical_foreground_vs_value_copy_token_masks": self._summarize_mask_pair_schedule(
                    canonical_foreground_token_masks, value_copy_token_masks
                ),
                "foreground_complement_vs_restore_token_masks": self._summarize_mask_pair_schedule(
                    canonical_preserved_background_token_masks,
                    value_copy_preserve_token_masks,
                ),
                "denoise_vs_value_copy_token_masks": self._summarize_mask_pair_schedule(
                    canonical_foreground_token_masks, value_copy_token_masks
                ),
                "step_target_vs_base_edit_latent_masks": self._summarize_mask_pair_schedule(
                    step_target_latent_masks, constant_base_edit_schedule
                ),
            }
            diag["controller_alignment_mode"] = "planned_schedule_only"
            diag["controller_alignment"] = controller_alignment
            diag["value_copy_preserve_token_mask_schedule"] = self._summarize_mask_schedule(
                value_copy_preserve_token_masks
            )
            diag["value_copy_preserve_token_mask_schedule_values"] = self._mask_schedule_values(
                value_copy_preserve_token_masks
            )
            diag["value_copy_preserve_token_mask_steps"] = self._summarize_token_mask_step_sequence(
                value_copy_preserve_token_masks,
                token_shape=core_token_mask.shape[-3:],
                include_exact=detailed_diagnostics,
                exact_step_indices=exact_step_indices,
            )
            diag["denoise_vs_restore_mask_iou"] = controller_alignment["foreground_complement_vs_restore_token_masks"]
            value_copy_apply_coverage_values = self._build_value_copy_apply_coverage_values(
                preserve_masks=value_copy_preserve_token_masks,
                active_step_ids=value_copy_step_ids,
                total_steps=steps,
                mirror_step_index=True,
            )
            diag["value_copy_apply_coverage_by_step"] = value_copy_apply_coverage_values
            diag["value_copy_apply_coverage_schedule"] = self._summarize_scalar_values(
                value_copy_apply_coverage_values
            )
            value_copy_blend_schedule = [float(self.value_copy_blend) for _ in range(steps)]
            if self.value_copy_blend_late_after_step >= 0 and self.value_copy_blend_late_value is not None:
                for step_idx in range(steps):
                    if step_idx >= self.value_copy_blend_late_after_step:
                        value_copy_blend_schedule[step_idx] = float(self.value_copy_blend_late_value)
            diag["value_copy_blend_schedule"] = self._summarize_scalar_values(value_copy_blend_schedule)
            diag["value_copy_blend_schedule_values"] = [float(v) for v in value_copy_blend_schedule]
            if (
                self.value_copy_blend_late_local_after_step >= 0
                and self.value_copy_blend_late_local_value is not None
            ):
                late_local_mask = base_edit_mask_hard
                if self.value_copy_blend_late_local_spatial_radius > 0:
                    if self.value_copy_blend_late_local_mode == "interior_gradient":
                        late_local_mask = self._build_interior_gradient_latent_mask(
                            late_local_mask,
                            spatial_radius=self.value_copy_blend_late_local_spatial_radius,
                        )
                    elif self.value_copy_blend_late_local_mode == "interior_erode":
                        late_local_mask = self._erode_latent_mask(
                            late_local_mask,
                            spatial_radius=self.value_copy_blend_late_local_spatial_radius,
                            temporal_radius=0,
                        )
                    else:
                        late_local_mask = self._dilate_latent_mask(
                            late_local_mask,
                            spatial_radius=self.value_copy_blend_late_local_spatial_radius,
                            temporal_radius=0,
                        )
                if self.value_copy_blend_late_local_mode == "interior_gradient":
                    late_local_token_weights = self._latent_mask_to_token_values(late_local_mask).to(dtype=core_token_mask.dtype)
                    late_local_token_mask = (late_local_token_weights > 0.0).to(dtype=core_token_mask.dtype)
                    zero_token_weights = torch.zeros_like(late_local_token_weights)
                else:
                    late_local_token_weights = None
                    late_local_token_mask = self._latent_mask_to_token_mask(late_local_mask).to(dtype=core_token_mask.dtype)
                    zero_token_weights = None
                zero_token_mask = torch.zeros_like(late_local_token_mask)
                value_copy_alternate_blend_token_masks = []
                value_copy_alternate_blend_token_weights = [] if late_local_token_weights is not None else None
                value_copy_alternate_blend_schedule = [float(v) for v in value_copy_blend_schedule]
                for step_idx in range(steps):
                    if step_idx >= self.value_copy_blend_late_local_after_step:
                        value_copy_alternate_blend_token_masks.append(late_local_token_mask)
                        if value_copy_alternate_blend_token_weights is not None:
                            value_copy_alternate_blend_token_weights.append(late_local_token_weights)
                        value_copy_alternate_blend_schedule[step_idx] = float(self.value_copy_blend_late_local_value)
                    else:
                        value_copy_alternate_blend_token_masks.append(zero_token_mask)
                        if value_copy_alternate_blend_token_weights is not None:
                            value_copy_alternate_blend_token_weights.append(zero_token_weights)
                diag["value_copy_alternate_blend_mask_schedule"] = self._summarize_mask_schedule(
                    value_copy_alternate_blend_token_masks
                )
                diag["value_copy_alternate_blend_mask_schedule_values"] = self._mask_schedule_values(
                    value_copy_alternate_blend_token_masks
                )
                if value_copy_alternate_blend_token_weights is not None:
                    diag["value_copy_alternate_blend_weight_schedule"] = self._summarize_mask_schedule(
                        value_copy_alternate_blend_token_weights
                    )
                    diag["value_copy_alternate_blend_weight_schedule_values"] = self._mask_schedule_values(
                        value_copy_alternate_blend_token_weights
                    )
                diag["value_copy_alternate_blend_schedule"] = self._summarize_scalar_values(
                    value_copy_alternate_blend_schedule
                )
                diag["value_copy_alternate_blend_schedule_values"] = [
                    float(v) for v in value_copy_alternate_blend_schedule
                ]
            if value_copy_keep_token_masks is not None:
                diag["value_copy_keep_token_mask_schedule"] = self._summarize_mask_schedule(
                    value_copy_keep_token_masks
                )
                diag["value_copy_keep_token_mask_schedule_values"] = self._mask_schedule_values(
                    value_copy_keep_token_masks
                )
                diag["value_copy_keep_token_mask_steps"] = self._summarize_token_mask_step_sequence(
                    value_copy_keep_token_masks,
                    token_shape=core_token_mask.shape[-3:],
                )
            denoise_scale_stats: dict[str, object] = {}
            denoise_scale_control = None
            if self.use_direct_attention_scaling:
                denoise_scale_control = {
                    "mode": "denoise",
                    "token_masks": [
                        m.detach().to(dtype=torch.bool, device=self.device)
                        for m in denoise_token_masks
                    ],
                    "active_steps": int(self.denoise_attention_scale_steps),
                    "apply_last_steps": False,
                    "total_steps": int(self.rf_steps),
                    "scale_c": float(self.attention_scale_c),
                    "scale_b": float(self.attention_scale_b),
                    "exclude_text_queries": bool(self.attention_scale_exclude_text_queries),
                    "stats": denoise_scale_stats,
                }
            denoise_value_control = None
            if self.use_value_feature_copy and value_feature_bank and value_copy_layer_ids and value_copy_step_ids:
                denoise_value_control = {
                    "mode": "apply",
                    "layer_ids": value_copy_layer_ids,
                    "step_ids": value_copy_step_ids,
                    "step_tolerance": int(self.value_copy_step_tolerance),
                    "total_steps": int(self.rf_steps),
                    "mirror_step_index": True,
                    "token_masks": [
                        m.detach().to(dtype=torch.bool, device=self.device)
                        for m in value_copy_token_masks
                    ],
                    "keep_token_masks": [
                        m.detach().to(dtype=torch.bool, device=self.device)
                        for m in value_copy_keep_token_masks
                    ]
                    if value_copy_keep_token_masks is not None
                    else None,
                    "alternate_blend_token_masks": [
                        m.detach().to(dtype=torch.bool, device=self.device)
                        for m in value_copy_alternate_blend_token_masks
                    ]
                    if value_copy_alternate_blend_token_masks is not None
                    else None,
                    "alternate_blend_token_weights": [
                        m.detach().to(dtype=torch.float32, device=self.device)
                        for m in value_copy_alternate_blend_token_weights
                    ]
                    if value_copy_alternate_blend_token_weights is not None
                    else None,
                    "feature_bank": value_feature_bank,
                    "blend": float(self.value_copy_blend),
                    "blend_schedule": [float(v) for v in value_copy_blend_schedule],
                    "alternate_blend_schedule": [float(v) for v in value_copy_alternate_blend_schedule]
                    if value_copy_alternate_blend_schedule is not None
                    else None,
                    "use_nearest_step": False,
                    "stats": value_apply_stats,
                }
            _mark_phase("pre_denoise_setup")
            copyback_stats: dict[str, int | float] = {}
            edited_latents, _ = self._run_rf_pass(
                latents=reinitialized_noise,
                prompt=denoise_prompt,
                video_length=frame_count,
                height=height,
                width=width,
                reverse=True,
                guidance_scale=self.denoise_cfg,
                copyback_reference_latents=source_latents if self.use_latent_copyback else None,
                copyback_reference_schedule=source_reference_schedule if self.use_latent_copyback else None,
                copyback_keep_mask=keep_mask if self.use_latent_copyback else None,
                copyback_per_step_edit_masks=(
                    step_target_latent_masks
                    if (self.use_latent_copyback and self.copyback_use_per_step_edit_masks)
                    else None
                ),
                copyback_persistent_edit_mask=(
                    base_edit_mask if (self.use_latent_copyback and self.preserve_full_edit_region_on_restore) else None
                ),
                attention_scale_control=denoise_scale_control,
                value_feature_control=denoise_value_control,
                copyback_stats=copyback_stats,
            )
            _mark_phase("rf_denoise")
            if copyback_stats:
                steps_used = max(1, int(copyback_stats.get("steps", 0)))
                diag["copyback_step_stats"] = {
                    "steps": int(copyback_stats.get("steps", 0)),
                    "mean_step_scale": float(copyback_stats.get("step_scale_sum", 0.0)) / float(steps_used),
                    "mean_keep_coverage": float(copyback_stats.get("keep_coverage_sum", 0.0)) / float(steps_used),
                    "mean_edit_coverage": float(copyback_stats.get("edit_coverage_sum", 0.0)) / float(steps_used),
                    "mean_delta_l1": float(copyback_stats.get("delta_l1_sum", 0.0)) / float(steps_used),
                }
            final_edit_mask = self._build_final_edit_mask(
                step_target_latent_masks=step_target_latent_masks,
                base_edit_mask=base_edit_mask,
                associated_mask=associated_mask,
            ).to(dtype=source_latents.dtype)
            diag["final_edit_mask_strategy"] = self.final_edit_mask_strategy
            diag["final_edit_mask_late_steps"] = int(self.final_edit_mask_late_steps)
            diag["final_edit_mask_coverage_pre_hard"] = self._mask_coverage(final_edit_mask)
            if self.apply_final_source_blend:
                # Optional stabilization fallback: the paper-aligned path keeps denoise output
                # as-is and relies on adaptive masking + in-denoise copy/value controls.
                # Preserve all edited regions across the denoise schedule to avoid
                # restoring source content in areas expanded by adaptive masks.
                if self.final_blend_feather_radius > 0:
                    final_edit_mask = self._feather_latent_mask(
                        final_edit_mask,
                        spatial_radius=self.final_blend_feather_radius,
                    )
                if self.final_blend_hard_mask:
                    final_edit_mask = self._harden_latent_mask(
                        final_edit_mask,
                        threshold=self.final_blend_mask_threshold,
                    )
                final_keep_mask = 1.0 - final_edit_mask
                edited_latents = edited_latents * final_edit_mask + source_latents * final_keep_mask
                diag["final_edit_mask_coverage"] = self._mask_coverage(final_edit_mask)
                diag["final_keep_mask_coverage"] = self._mask_coverage(final_keep_mask)
                diag["final_keep_mask_leak"] = self._summarize_keep_mask_leakage(
                    keep_mask=final_keep_mask,
                    core_mask=core_mask,
                )
            decoded = self._decode_latents(edited_latents)
            _mark_phase("vae_decode")

            diag["value_feature_bank_entries"] = int(len(value_feature_bank))
            diag["value_feature_bank_unique_layers"] = int(
                len({int(k[0]) for k in value_feature_bank.keys() if isinstance(k, tuple) and len(k) == 2})
            )
            expected_bank_entries = int(len(value_copy_layer_ids) * len(value_copy_step_ids))
            diag["value_feature_bank_expected_entries"] = expected_bank_entries
            diag["value_feature_bank_coverage"] = (
                float(len(value_feature_bank)) / float(expected_bank_entries)
                if expected_bank_entries > 0
                else 0.0
            )
            diag["attention_scale_inversion_stats"] = self._extract_flat_numeric_stats(inversion_scale_stats)
            diag["attention_scale_inversion_runtime"] = self._normalize_stats_tree(inversion_scale_stats)
            diag["attention_scale_inversion_runtime_summary"] = self._summarize_attention_runtime_stats(
                inversion_scale_stats
            )
            diag["attention_scale_denoise_stats"] = self._extract_flat_numeric_stats(denoise_scale_stats)
            diag["attention_scale_denoise_runtime"] = self._normalize_stats_tree(denoise_scale_stats)
            diag["attention_scale_denoise_runtime_summary"] = self._summarize_attention_runtime_stats(
                denoise_scale_stats
            )
            diag["value_copy_capture_stats"] = self._extract_flat_numeric_stats(value_capture_stats)
            diag["value_copy_capture_runtime"] = self._normalize_stats_tree(value_capture_stats)
            diag["value_copy_capture_runtime_summary"] = self._summarize_value_copy_runtime_stats(
                value_capture_stats,
                mode="capture",
            )
            diag["value_copy_apply_stats"] = self._extract_flat_numeric_stats(value_apply_stats)
            diag["value_copy_apply_runtime"] = self._normalize_stats_tree(value_apply_stats)
            diag["value_copy_apply_runtime_summary"] = self._summarize_value_copy_runtime_stats(
                value_apply_stats,
                mode="apply",
            )
            risk_flags: list[str] = []
            if self.use_latent_copyback and self.use_value_feature_copy and self.use_direct_attention_scaling:
                risk_flags.append("controller_conflict_copyback_valuecopy_attention")
            if self.use_latent_copyback and self.copyback_keep_mask_hard and not self.apply_final_source_blend:
                risk_flags.append("hard_copyback_without_final_blend")
            if (not self.use_associated_effect_mask) and int(self.adaptive_mask_num_steps) <= 1:
                risk_flags.append("core_only_mask_regime")
            denoise_vs_value = controller_alignment.get("denoise_vs_value_copy_token_masks", {})
            if float(denoise_vs_value.get("mean_iou", 1.0)) < 0.90:
                risk_flags.append("mask_controller_misalignment_denoise_vs_value_copy")
            if float(denoise_vs_value.get("mean_a_only", 0.0)) > 0.01:
                risk_flags.append("value_copy_overwrites_denoise_regions")
            step_vs_base = controller_alignment.get("step_target_vs_base_edit_latent_masks", {})
            if self.use_latent_copyback and float(step_vs_base.get("mean_abs_diff", 0.0)) > 0.01:
                risk_flags.append("copyback_mask_mismatch_step_vs_base")
            diag["risk_flags"] = risk_flags
            _mark_phase("diagnostics_finalize")
        self.last_diagnostics = diag

        out_frames = self._tensor_to_bgr_frames(decoded, expected_frames=frame_count)
        if pad_bottom > 0 or pad_right > 0:
            out_frames = self._crop_frames(out_frames, height=output_height, width=output_width)
        _mark_phase("tensor_to_frames")
        if self.apply_final_pixel_source_composite:
            final_pixel_composite_mask = self._resolve_final_pixel_composite_mask(
                final_edit_mask=final_edit_mask,
                associated_mask_pre_dilate=associated_mask_pre_dilate,
                associated_mask_post_dilate=associated_mask,
                core_mask=core_mask,
            )
            diag["final_pixel_composite_source_mask_coverage"] = self._mask_coverage(final_pixel_composite_mask)
            out_frames, pixel_composite_diag = self._apply_final_pixel_source_composite_to_frames(
                edited_frames_bgr=out_frames,
                source_frames_bgr=source_frames_bgr,
                composite_mask=final_pixel_composite_mask,
                anchor_mask=core_mask,
            )
            diag.update(pixel_composite_diag)
            self.last_diagnostics = diag
        _mark_phase("final_pixel_composite")

        if len(out_frames) > input_frame_count:
            out_frames = out_frames[:input_frame_count]
            diag["trimmed_padded_output_frame_count"] = int(frame_count - input_frame_count)
            self.last_diagnostics = diag
        else:
            diag["trimmed_padded_output_frame_count"] = 0
            self.last_diagnostics = diag

        if not self._write_frames_h264_ffmpeg(
            output_video=output_video_no_audio,
            frames_bgr=out_frames,
            fps=fps,
            width=output_width,
            height=output_height,
        ):
            writer = cv2.VideoWriter(
                str(output_video_no_audio),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (output_width, output_height),
            )
            for frame in out_frames:
                writer.write(frame)
            writer.release()
        _mark_phase("write_output_video")
        diag["phase_timing_seconds"] = phase_times
        diag["phase_timing_total_seconds"] = round(float(sum(phase_times.values())), 4)
        if not detailed_diagnostics:
            diag = self._compact_diagnostics_for_production(diag)
        self.last_diagnostics = diag
