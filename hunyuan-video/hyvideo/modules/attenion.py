import importlib.metadata
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import flash_attn
    from flash_attn.flash_attn_interface import _flash_attn_forward
    from flash_attn.flash_attn_interface import flash_attn_varlen_func
except ImportError:
    flash_attn = None
    flash_attn_varlen_func = None
    _flash_attn_forward = None


MEMORY_LAYOUT = {
    "flash": (
        lambda x: x.view(x.shape[0] * x.shape[1], *x.shape[2:]),
        lambda x: x,
    ),
    "torch": (
        lambda x: x.transpose(1, 2),
        lambda x: x.transpose(1, 2),
    ),
    "vanilla": (
        lambda x: x.transpose(1, 2),
        lambda x: x.transpose(1, 2),
    ),
}

_ASSOCIATED_EFFECT_COLLECTOR = None
_OBJECT_WIPER_DIFFUSION_STEP = 0
_OBJECT_WIPER_ATTENTION_CONTROL = None
_OBJECT_WIPER_LAYER_ID = -1
_OBJECT_WIPER_VALUE_FEATURE_CONTROL = None


def set_associated_effect_collector(collector) -> None:
    global _ASSOCIATED_EFFECT_COLLECTOR
    _ASSOCIATED_EFFECT_COLLECTOR = collector


def clear_associated_effect_collector() -> None:
    global _ASSOCIATED_EFFECT_COLLECTOR
    _ASSOCIATED_EFFECT_COLLECTOR = None


def set_object_wiper_diffusion_step(step: int) -> None:
    global _OBJECT_WIPER_DIFFUSION_STEP
    _OBJECT_WIPER_DIFFUSION_STEP = int(max(0, step))


def get_object_wiper_diffusion_step() -> int:
    return int(_OBJECT_WIPER_DIFFUSION_STEP)


def set_object_wiper_attention_control(control) -> None:
    global _OBJECT_WIPER_ATTENTION_CONTROL
    _OBJECT_WIPER_ATTENTION_CONTROL = control


def clear_object_wiper_attention_control() -> None:
    global _OBJECT_WIPER_ATTENTION_CONTROL
    _OBJECT_WIPER_ATTENTION_CONTROL = None


def set_object_wiper_layer_id(layer_id: int) -> None:
    global _OBJECT_WIPER_LAYER_ID
    _OBJECT_WIPER_LAYER_ID = int(layer_id)


def get_object_wiper_layer_id() -> int:
    return int(_OBJECT_WIPER_LAYER_ID)


def set_object_wiper_value_feature_control(control) -> None:
    global _OBJECT_WIPER_VALUE_FEATURE_CONTROL
    _OBJECT_WIPER_VALUE_FEATURE_CONTROL = control


def clear_object_wiper_value_feature_control() -> None:
    global _OBJECT_WIPER_VALUE_FEATURE_CONTROL
    _OBJECT_WIPER_VALUE_FEATURE_CONTROL = None


def _record_value_feature_stat(control, key: str, value: int | float = 1) -> None:
    stats = control.get("stats") if isinstance(control, dict) else None
    if not isinstance(stats, dict):
        return
    prev = stats.get(key, 0)
    if isinstance(value, float):
        stats[key] = float(prev) + float(value)
    else:
        stats[key] = int(prev) + int(value)


def _record_object_wiper_stat(control, key: str, value: int | float = 1) -> None:
    stats = control.get("stats") if isinstance(control, dict) else None
    if not isinstance(stats, dict):
        return
    prev = stats.get(key, 0)
    if isinstance(value, float):
        stats[key] = float(prev) + float(value)
    else:
        stats[key] = int(prev) + int(value)


def _record_object_wiper_bucket_stat(
    control,
    bucket: str,
    *,
    primary: int,
    secondary: int | None = None,
    value: int | float = 1,
) -> None:
    stats = control.get("stats") if isinstance(control, dict) else None
    if not isinstance(stats, dict):
        return
    bucket_stats = stats.setdefault(bucket, {})
    if not isinstance(bucket_stats, dict):
        return
    primary_key = str(int(primary))
    if secondary is None:
        prev = bucket_stats.get(primary_key, 0)
        if isinstance(value, float):
            bucket_stats[primary_key] = float(prev) + float(value)
        else:
            bucket_stats[primary_key] = int(prev) + int(value)
        return

    nested = bucket_stats.setdefault(primary_key, {})
    if not isinstance(nested, dict):
        return
    secondary_key = str(int(secondary))
    prev = nested.get(secondary_key, 0)
    if isinstance(value, float):
        nested[secondary_key] = float(prev) + float(value)
    else:
        nested[secondary_key] = int(prev) + int(value)


def _resolve_object_wiper_step_value(
    control,
    *,
    step: int,
    key: str,
    default: float | None,
) -> float | None:
    if not isinstance(control, dict):
        return None if default is None else float(default)
    schedule = control.get(key)
    if schedule is None:
        return None if default is None else float(default)
    if not isinstance(schedule, (list, tuple)) or not schedule:
        return None if default is None else float(default)
    idx = int(max(0, min(int(step), len(schedule) - 1)))
    try:
        return float(schedule[idx])
    except (TypeError, ValueError):
        return None if default is None else float(default)


def _resolve_object_wiper_step_slot(control, *, step: int) -> int | None:
    step_ids = control.get("step_ids")
    if step_ids is None:
        return int(step)
    cleaned = sorted({int(s) for s in step_ids if int(s) >= 0})
    if not cleaned:
        return None
    tolerance = int(max(0, control.get("step_tolerance", 0)))
    candidates = [s for s in cleaned if abs(int(step) - s) <= tolerance]
    if not candidates:
        return None
    return int(min(candidates, key=lambda s: abs(int(step) - s)))


def _is_object_wiper_layer_active(control) -> bool:
    layer_ids = control.get("layer_ids")
    if layer_ids is None:
        return True
    layer = get_object_wiper_layer_id()
    cleaned = {int(layer_id) for layer_id in layer_ids}
    return int(layer) in cleaned


def _resolve_object_wiper_token_mask(control, *, img_len: int, step: int, device: torch.device, key: str = "token_masks"):
    token_masks = control.get(key)
    if token_masks is None:
        return None
    if isinstance(token_masks, (list, tuple)):
        if len(token_masks) == 0:
            return None
        idx = min(step, len(token_masks) - 1)
        mask = token_masks[idx]
    else:
        mask = token_masks
    if mask is None:
        return None
    flat = mask.detach().flatten().to(dtype=torch.bool, device=device)
    if flat.numel() < img_len:
        padded = torch.zeros(img_len, dtype=torch.bool, device=device)
        padded[: flat.numel()] = flat
        flat = padded
    else:
        flat = flat[:img_len]
    if int(flat.sum().item()) <= 0:
        return None
    return flat


def _resolve_object_wiper_token_values(control, *, img_len: int, step: int, device: torch.device, key: str):
    if not isinstance(control, dict):
        return None
    token_values = control.get(key)
    if token_values is None:
        return None
    if isinstance(token_values, (list, tuple)):
        if len(token_values) == 0:
            return None
        idx = min(step, len(token_values) - 1)
        values = token_values[idx]
    else:
        values = token_values
    if values is None:
        return None
    flat = values.detach().flatten().to(dtype=torch.float32, device=device)
    if flat.numel() < img_len:
        padded = torch.zeros(img_len, dtype=torch.float32, device=device)
        padded[: flat.numel()] = flat
        flat = padded
    else:
        flat = flat[:img_len]
    flat = flat.clamp(0.0, 1.0)
    if float(flat.max().item()) <= 0.0:
        return None
    return flat


def _resolve_object_wiper_scaling_state(
    *,
    img_q_len,
    img_kv_len,
    control,
    device: torch.device | None = None,
):
    if not _is_object_wiper_layer_active(control):
        _record_object_wiper_stat(control, "skip_inactive_layer")
        return None
    step = get_object_wiper_diffusion_step()
    active_steps = int(max(0, control.get("active_steps", 0)))
    total_steps = int(max(1, control.get("total_steps", active_steps if active_steps > 0 else 1)))
    apply_last = bool(control.get("apply_last_steps", False))
    if active_steps <= 0:
        _record_object_wiper_stat(control, "skip_zero_active_steps")
        return None
    if apply_last:
        is_active = step >= max(0, total_steps - active_steps)
    else:
        is_active = step < active_steps
    if not is_active:
        _record_object_wiper_stat(control, "skip_inactive_step")
        return None

    if img_q_len is None or img_kv_len is None or img_q_len <= 0 or img_kv_len <= 0:
        _record_object_wiper_stat(control, "skip_invalid_img_lengths")
        return None

    obj_img = _resolve_object_wiper_token_mask(
        control,
        img_len=int(min(img_q_len, img_kv_len)),
        step=step,
        device=device or torch.device("cpu"),
    )
    if obj_img is None:
        _record_object_wiper_stat(control, "skip_empty_object_mask")
        return None

    mode = str(control.get("mode", "denoise")).lower()
    c = float(control.get("scale_c", 1.0))
    b = float(control.get("scale_b", 1.0))
    exclude_text_queries = bool(control.get("exclude_text_queries", False))
    _record_object_wiper_stat(control, "active_state_resolved")
    _record_object_wiper_bucket_stat(control, "per_step_resolved", primary=step)
    _record_object_wiper_bucket_stat(
        control,
        "per_step_layer_resolved",
        primary=step,
        secondary=get_object_wiper_layer_id(),
    )
    return {
        "step": int(step),
        "mode": mode,
        "scale_c": float(c),
        "scale_b": float(b),
        "exclude_text_queries": bool(exclude_text_queries),
        "object_mask": obj_img,
        "control": control,
    }


def _apply_object_wiper_qk_scaling_state(
    *,
    q_bsad,
    k_bsad,
    img_q_len,
    img_kv_len,
    state,
):
    if state is None:
        return q_bsad, k_bsad

    obj_img = state["object_mask"].to(device=q_bsad.device, dtype=torch.bool)
    mode = str(state["mode"])
    c = float(state["scale_c"])
    b = float(state["scale_b"])

    q = q_bsad
    k = k_bsad
    img_len = int(min(img_q_len, img_kv_len, int(obj_img.numel())))

    if c != 1.0:
        if k is k_bsad:
            k = k.clone()
        k_scale = torch.ones((img_kv_len,), dtype=k.dtype, device=k.device)
        k_scale[:img_len] = torch.where(
            obj_img[:img_len],
            torch.full((img_len,), float(c), dtype=k.dtype, device=k.device),
            k_scale[:img_len],
        )
        k[:, :img_kv_len, :, :] = k[:, :img_kv_len, :, :] * k_scale[None, :, None, None]

    if mode == "denoise" and b != 1.0:
        if q is q_bsad:
            q = q.clone()
        q_scale = torch.ones((img_q_len,), dtype=q.dtype, device=q.device)
        q_scale[:img_len] = torch.where(
            obj_img[:img_len],
            torch.full((img_len,), float(b), dtype=q.dtype, device=q.device),
            q_scale[:img_len],
        )
        q[:, :img_q_len, :, :] = q[:, :img_q_len, :, :] * q_scale[None, :, None, None]

    return q, k


def _apply_object_wiper_qk_scaling_fallback(
    *,
    q_bsad,
    k_bsad,
    img_q_len,
    img_kv_len,
    control,
):
    state = _resolve_object_wiper_scaling_state(
        img_q_len=img_q_len,
        img_kv_len=img_kv_len,
        control=control,
        device=q_bsad.device,
    )
    return _apply_object_wiper_qk_scaling_state(
        q_bsad=q_bsad,
        k_bsad=k_bsad,
        img_q_len=img_q_len,
        img_kv_len=img_kv_len,
        state=state,
    )


def _apply_object_wiper_value_feature_control(
    *,
    v_bsad: torch.Tensor,
    img_kv_len: int,
    control,
):
    if img_kv_len is None or img_kv_len <= 0:
        _record_value_feature_stat(control, "skip_invalid_img_kv_len")
        return v_bsad
    if not _is_object_wiper_layer_active(control):
        _record_value_feature_stat(control, "skip_inactive_layer")
        return v_bsad

    step = get_object_wiper_diffusion_step()
    mode = str(control.get("mode", "capture")).lower()
    _record_value_feature_stat(control, f"{mode}_calls")
    _record_object_wiper_bucket_stat(control, f"per_step_{mode}_calls", primary=step)
    _record_object_wiper_bucket_stat(
        control,
        f"per_step_layer_{mode}_calls",
        primary=step,
        secondary=get_object_wiper_layer_id(),
    )
    slot_step = int(step)
    if mode == "apply" and bool(control.get("mirror_step_index", False)):
        total_steps = int(max(1, control.get("total_steps", step + 1)))
        slot_step = max(0, total_steps - 1 - int(step))
    step_slot = _resolve_object_wiper_step_slot(control, step=slot_step)
    if step_slot is None:
        _record_value_feature_stat(control, f"{mode}_step_slot_miss")
        _record_object_wiper_bucket_stat(control, f"per_step_{mode}_step_slot_miss", primary=step)
        return v_bsad

    feature_bank = control.get("feature_bank")
    if not isinstance(feature_bank, dict):
        _record_value_feature_stat(control, f"{mode}_feature_bank_invalid")
        return v_bsad

    layer = get_object_wiper_layer_id()
    key = (int(layer), int(step_slot))
    _record_object_wiper_bucket_stat(
        control,
        f"per_step_{mode}_matched_slot_counts",
        primary=step,
        secondary=step_slot,
    )
    _record_object_wiper_bucket_stat(
        control,
        f"per_step_layer_{mode}_slot_hits",
        primary=step,
        secondary=layer,
    )

    if mode == "capture":
        # Preserve per-head value features. Averaging heads discards important
        # structure and can produce coarse/noisy reconstructions on apply.
        store_device = str(control.get("store_device", "gpu") or "gpu").strip().lower()
        target_device = torch.device("cpu") if store_device == "cpu" else v_bsad.device
        stored = (
            v_bsad[:, :img_kv_len, :, :]
            .detach()
            .to(dtype=torch.float16, device=target_device)
            .contiguous()
        )
        feature_bank[key] = stored
        _record_value_feature_stat(control, "capture_store")
        if target_device.type == "cpu":
            _record_value_feature_stat(control, "capture_store_cpu")
        else:
            _record_value_feature_stat(control, "capture_store_gpu")
        _record_object_wiper_bucket_stat(control, "per_step_capture_store", primary=step)
        return v_bsad

    if mode != "apply":
        _record_value_feature_stat(control, "skip_unknown_mode")
        return v_bsad

    ref = feature_bank.get(key)
    if ref is None and bool(control.get("use_nearest_step", True)):
        same_layer = [k for k in feature_bank.keys() if isinstance(k, tuple) and len(k) == 2 and int(k[0]) == int(layer)]
        if same_layer:
            nearest = min(same_layer, key=lambda k: abs(int(k[1]) - int(step_slot)))
            ref = feature_bank.get(nearest)
            _record_value_feature_stat(control, "apply_used_nearest_step")
    if ref is None:
        _record_value_feature_stat(control, "apply_ref_miss")
        _record_object_wiper_bucket_stat(control, "per_step_apply_ref_miss", primary=step)
        return v_bsad

    _record_value_feature_stat(control, "apply_ref_hit")
    _record_object_wiper_bucket_stat(control, "per_step_apply_ref_hit", primary=step)
    if ref.device == v_bsad.device:
        _record_value_feature_stat(control, "apply_ref_device_hit")
    else:
        _record_value_feature_stat(control, "apply_ref_device_transfer")
    ref = ref.to(device=v_bsad.device, dtype=v_bsad.dtype)
    if ref.dim() == 3:
        # Backward compatibility with older cached banks: [B, S, D].
        ref = ref.unsqueeze(2)
    elif ref.dim() != 4:
        _record_value_feature_stat(control, "apply_ref_invalid_rank")
        return v_bsad

    if ref.shape[1] < img_kv_len:
        pad = torch.zeros(
            (ref.shape[0], img_kv_len - ref.shape[1], ref.shape[2], ref.shape[3]),
            dtype=ref.dtype,
            device=ref.device,
        )
        ref = torch.cat([ref, pad], dim=1)
    elif ref.shape[1] > img_kv_len:
        ref = ref[:, :img_kv_len, :, :]

    batch = int(v_bsad.shape[0])
    if ref.shape[0] == 1 and batch > 1:
        ref = ref.expand(batch, -1, -1, -1)
    elif ref.shape[0] != batch:
        ref = ref[:1].expand(batch, -1, -1, -1)

    edit_mask = _resolve_object_wiper_token_mask(
        control,
        img_len=int(img_kv_len),
        step=step,
        device=v_bsad.device,
    )
    keep_mask = None
    explicit_keep_mask = _resolve_object_wiper_token_mask(
        control,
        img_len=int(img_kv_len),
        step=step,
        device=v_bsad.device,
        key="keep_token_masks",
    )
    if explicit_keep_mask is not None:
        keep_mask = explicit_keep_mask[:img_kv_len]
    elif edit_mask is not None:
        keep_mask = ~edit_mask[:img_kv_len]
    if keep_mask is not None:
        _record_value_feature_stat(control, "apply_keep_tokens_sum", int(keep_mask.sum().item()))
        _record_value_feature_stat(control, "apply_tokens_total_sum", int(img_kv_len))
        _record_object_wiper_bucket_stat(
            control,
            "per_step_apply_keep_tokens_sum",
            primary=step,
            value=int(keep_mask.sum().item()),
        )
        _record_object_wiper_bucket_stat(
            control,
            "per_step_apply_tokens_total_sum",
            primary=step,
            value=int(img_kv_len),
        )

    expected_heads = int(v_bsad.shape[2])
    ref_head_count = int(ref.shape[2])
    if ref_head_count != expected_heads:
        if ref_head_count == 1 and expected_heads > 1:
            ref = ref.expand(-1, -1, expected_heads, -1)
        elif ref_head_count > expected_heads:
            ref = ref[:, :, :expected_heads, :]
        else:
            reps = int(math.ceil(float(expected_heads) / float(max(1, ref_head_count))))
            ref = ref.repeat(1, 1, reps, 1)[:, :, :expected_heads, :]

    blend = float(max(0.0, min(1.0, control.get("blend", 1.0))))
    blend = float(max(0.0, min(1.0, _resolve_object_wiper_step_value(control, step=step, key="blend_schedule", default=blend))))
    alt_blend_value = _resolve_object_wiper_step_value(control, step=step, key="alternate_blend_schedule", default=None)
    alt_blend = None
    if alt_blend_value is not None:
        alt_blend = float(max(0.0, min(1.0, alt_blend_value)))
    alt_weight = _resolve_object_wiper_token_values(
        control,
        img_len=int(img_kv_len),
        step=step,
        device=v_bsad.device,
        key="alternate_blend_token_weights",
    )
    alt_mask = _resolve_object_wiper_token_mask(
        control,
        img_len=int(img_kv_len),
        step=step,
        device=v_bsad.device,
        key="alternate_blend_token_masks",
    )
    if alt_mask is not None:
        alt_mask = alt_mask[:img_kv_len]

    ref_heads = ref
    out = v_bsad.clone()
    img_values = out[:, :img_kv_len, :, :]

    if keep_mask is None:
        primary_mask = torch.ones((img_kv_len,), dtype=torch.bool, device=v_bsad.device)
    else:
        primary_mask = keep_mask

    alt_apply_mask = None
    primary_only_mask = primary_mask
    if alt_weight is not None and alt_blend is not None:
        alt_apply_mask = (alt_weight > 0.0) & primary_mask
        primary_only_mask = primary_mask & (~alt_apply_mask)
    elif alt_mask is not None and alt_blend is not None:
        alt_apply_mask = alt_mask & primary_mask
        primary_only_mask = primary_mask & (~alt_apply_mask)

    if int(primary_only_mask.sum().item()) > 0 and blend > 0.0:
        img_values[:, primary_only_mask, :, :] = (
            img_values[:, primary_only_mask, :, :] * (1.0 - blend)
            + ref_heads[:, primary_only_mask, :, :] * blend
        )
        _record_value_feature_stat(control, "apply_blend_sum", float(blend))
        _record_value_feature_stat(control, "apply_blend_count", 1)
        _record_object_wiper_bucket_stat(control, "per_step_apply_blend_sum", primary=step, value=float(blend))
        _record_object_wiper_bucket_stat(control, "per_step_apply_blend_count", primary=step)
    elif blend <= 0.0:
        _record_value_feature_stat(control, "apply_blend_zero")

    if alt_apply_mask is not None and int(alt_apply_mask.sum().item()) > 0:
        _record_value_feature_stat(control, "apply_alt_tokens_sum", int(alt_apply_mask.sum().item()))
        _record_value_feature_stat(control, "apply_alt_tokens_count", 1)
        if alt_weight is not None and alt_blend is not None:
            weight = alt_weight[alt_apply_mask].view(1, -1, 1, 1).to(dtype=img_values.dtype)
            per_token_blend = (blend + (alt_blend - blend) * weight).to(dtype=img_values.dtype)
            img_values[:, alt_apply_mask, :, :] = (
                img_values[:, alt_apply_mask, :, :] * (1.0 - per_token_blend)
                + ref_heads[:, alt_apply_mask, :, :] * per_token_blend
            )
            _record_value_feature_stat(control, "apply_alt_blend_sum", float(per_token_blend.mean().item()))
            _record_value_feature_stat(control, "apply_alt_blend_count", 1)
            _record_value_feature_stat(control, "apply_alt_weight_sum", float(weight.mean().item()))
            _record_value_feature_stat(control, "apply_alt_weight_count", 1)
        elif alt_blend is not None and alt_blend > 0.0:
            img_values[:, alt_apply_mask, :, :] = (
                img_values[:, alt_apply_mask, :, :] * (1.0 - alt_blend)
                + ref_heads[:, alt_apply_mask, :, :] * alt_blend
            )
            _record_value_feature_stat(control, "apply_alt_blend_sum", float(alt_blend))
            _record_value_feature_stat(control, "apply_alt_blend_count", 1)
        else:
            _record_value_feature_stat(control, "apply_alt_blend_zero", 1)

    out[:, :img_kv_len, :, :] = img_values
    return out


def _slice_attn_mask_rows(attn_mask: torch.Tensor | None, row_idx: torch.Tensor) -> torch.Tensor | None:
    if attn_mask is None:
        return None
    if attn_mask.dim() >= 2:
        return attn_mask[..., row_idx, :]
    return attn_mask


def _scaled_dot_product_attention_with_object_wiper(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    drop_rate: float,
    causal: bool,
    state,
    img_q_len: int,
    img_kv_len: int,
):
    if state is None:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_rate, is_causal=causal
        )

    mode = str(state.get("mode", "denoise")).lower()
    c = float(state.get("scale_c", 1.0))
    b = float(state.get("scale_b", 1.0))
    exclude_text_queries = bool(state.get("exclude_text_queries", False))
    obj_img = state.get("object_mask")
    control = state.get("control")
    if obj_img is None:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_rate, is_causal=causal
        )

    q_len = int(q.shape[2])
    k_len = int(k.shape[2])
    shared_img_len = int(min(q_len, k_len, int(img_q_len), int(img_kv_len), int(obj_img.numel())))
    if shared_img_len <= 0:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_rate, is_causal=causal
        )

    obj_img = obj_img[:shared_img_len].to(device=q.device, dtype=torch.bool)
    if int(obj_img.sum().item()) <= 0:
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_rate, is_causal=causal
        )

    step = int(state.get("step", get_object_wiper_diffusion_step()))
    layer = get_object_wiper_layer_id()
    object_tokens = int(obj_img.sum().item())
    _record_object_wiper_stat(control, "sdpa_calls")
    _record_object_wiper_stat(control, "object_tokens_sum", object_tokens)
    _record_object_wiper_stat(control, "shared_img_tokens_sum", int(shared_img_len))
    _record_object_wiper_stat(control, "q_tokens_total_sum", int(q_len))
    _record_object_wiper_stat(control, "k_tokens_total_sum", int(k_len))
    _record_object_wiper_stat(control, "img_q_tokens_total_sum", int(max(0, int(img_q_len))))
    _record_object_wiper_stat(control, "img_kv_tokens_total_sum", int(max(0, int(img_kv_len))))
    _record_object_wiper_bucket_stat(control, "per_step_calls", primary=step)
    _record_object_wiper_bucket_stat(control, "per_step_object_tokens_sum", primary=step, value=object_tokens)
    _record_object_wiper_bucket_stat(control, "per_step_shared_img_tokens_sum", primary=step, value=int(shared_img_len))
    _record_object_wiper_bucket_stat(control, "per_step_layer_calls", primary=step, secondary=layer)

    if not exclude_text_queries:
        _record_object_wiper_stat(control, "non_exclusive_text_query_mode_calls")
        key_scale_common = torch.ones((k_len,), dtype=k.dtype, device=k.device)
        if c != 1.0:
            key_scale_common[:shared_img_len] = torch.where(
                obj_img,
                torch.full((shared_img_len,), float(c), dtype=k.dtype, device=k.device),
                key_scale_common[:shared_img_len],
            )
        k_common = k * key_scale_common.view(1, 1, k_len, 1)

        obj_query_mask = torch.zeros((q_len,), dtype=torch.bool, device=q.device)
        obj_query_mask[:shared_img_len] = obj_img
        obj_query_idx = torch.nonzero(obj_query_mask, as_tuple=False).flatten()
        other_query_idx = torch.nonzero(~obj_query_mask, as_tuple=False).flatten()
        _record_object_wiper_stat(control, "object_query_tokens_sum", int(obj_query_idx.numel()))
        _record_object_wiper_stat(control, "other_query_tokens_sum", int(other_query_idx.numel()))
        _record_object_wiper_bucket_stat(
            control,
            "per_step_object_query_tokens_sum",
            primary=step,
            value=int(obj_query_idx.numel()),
        )
        _record_object_wiper_bucket_stat(
            control,
            "per_step_other_query_tokens_sum",
            primary=step,
            value=int(other_query_idx.numel()),
        )
        if obj_query_idx.numel() == 0 or other_query_idx.numel() == 0:
            return F.scaled_dot_product_attention(
                q, k_common, v, attn_mask=attn_mask, dropout_p=drop_rate, is_causal=causal
            )

        q_obj = q.index_select(dim=2, index=obj_query_idx)
        q_other = q.index_select(dim=2, index=other_query_idx)
        mask_obj = _slice_attn_mask_rows(attn_mask, obj_query_idx)
        mask_other = _slice_attn_mask_rows(attn_mask, other_query_idx)

        k_for_obj = k_common
        if mode == "denoise" and b != 1.0:
            bg_img = (~obj_img).to(device=k.device, dtype=torch.bool)
            if int(bg_img.sum().item()) > 0:
                key_scale_obj = torch.ones((k_len,), dtype=k.dtype, device=k.device)
                key_scale_obj[:shared_img_len] = torch.where(
                    bg_img,
                    torch.full((shared_img_len,), float(b), dtype=k.dtype, device=k.device),
                    key_scale_obj[:shared_img_len],
                )
                k_for_obj = k_common * key_scale_obj.view(1, 1, k_len, 1)

        out_obj = F.scaled_dot_product_attention(
            q_obj, k_for_obj, v, attn_mask=mask_obj, dropout_p=drop_rate, is_causal=causal
        )
        out_other = F.scaled_dot_product_attention(
            q_other, k_common, v, attn_mask=mask_other, dropout_p=drop_rate, is_causal=causal
        )

        out = torch.zeros_like(q)
        out.index_copy_(dim=2, index=obj_query_idx, source=out_obj)
        out.index_copy_(dim=2, index=other_query_idx, source=out_other)
        return out

    img_query_len = int(min(max(0, int(img_q_len)), q_len))
    img_key_len = int(min(max(0, int(img_kv_len)), k_len))

    key_scale_bg_to_obj = torch.ones((k_len,), dtype=k.dtype, device=k.device)
    if c != 1.0:
        key_scale_bg_to_obj[:shared_img_len] = torch.where(
            obj_img,
            torch.full((shared_img_len,), float(c), dtype=k.dtype, device=k.device),
            key_scale_bg_to_obj[:shared_img_len],
        )
    k_for_img_background = k * key_scale_bg_to_obj.view(1, 1, k_len, 1)

    img_object_query_mask = torch.zeros((q_len,), dtype=torch.bool, device=q.device)
    img_object_query_mask[:shared_img_len] = obj_img

    img_background_query_mask = torch.zeros((q_len,), dtype=torch.bool, device=q.device)
    if img_query_len > 0:
        img_background_query_mask[:img_query_len] = True
        img_background_query_mask[:shared_img_len] = ~obj_img

    text_query_mask = torch.zeros((q_len,), dtype=torch.bool, device=q.device)
    if q_len > img_query_len:
        text_query_mask[img_query_len:] = True

    img_object_query_idx = torch.nonzero(img_object_query_mask, as_tuple=False).flatten()
    img_background_query_idx = torch.nonzero(img_background_query_mask, as_tuple=False).flatten()
    text_query_idx = torch.nonzero(text_query_mask, as_tuple=False).flatten()
    _record_object_wiper_stat(control, "exclusive_text_query_mode_calls")
    _record_object_wiper_stat(control, "img_object_query_tokens_sum", int(img_object_query_idx.numel()))
    _record_object_wiper_stat(control, "img_background_query_tokens_sum", int(img_background_query_idx.numel()))
    _record_object_wiper_stat(control, "text_query_tokens_sum", int(text_query_idx.numel()))
    _record_object_wiper_stat(control, "effective_img_query_tokens_sum", int(img_query_len))
    _record_object_wiper_stat(control, "effective_img_key_tokens_sum", int(img_key_len))
    _record_object_wiper_bucket_stat(
        control,
        "per_step_img_object_query_tokens_sum",
        primary=step,
        value=int(img_object_query_idx.numel()),
    )
    _record_object_wiper_bucket_stat(
        control,
        "per_step_img_background_query_tokens_sum",
        primary=step,
        value=int(img_background_query_idx.numel()),
    )
    _record_object_wiper_bucket_stat(
        control,
        "per_step_text_query_tokens_sum",
        primary=step,
        value=int(text_query_idx.numel()),
    )
    _record_object_wiper_bucket_stat(
        control,
        "per_step_effective_img_query_tokens_sum",
        primary=step,
        value=int(img_query_len),
    )
    _record_object_wiper_bucket_stat(
        control,
        "per_step_effective_img_key_tokens_sum",
        primary=step,
        value=int(img_key_len),
    )

    key_scale_obj_to_bg = torch.ones((k_len,), dtype=k.dtype, device=k.device)
    if mode == "denoise" and b != 1.0 and img_key_len > 0:
        bg_key_mask = torch.zeros((k_len,), dtype=torch.bool, device=k.device)
        if shared_img_len > 0:
            bg_key_mask[:shared_img_len] = ~obj_img.to(device=k.device)
        if img_key_len > shared_img_len:
            bg_key_mask[shared_img_len:img_key_len] = True
        bg_key_tokens = int(bg_key_mask[:img_key_len].sum().item())
        _record_object_wiper_stat(control, "background_key_tokens_sum", bg_key_tokens)
        _record_object_wiper_bucket_stat(
            control,
            "per_step_background_key_tokens_sum",
            primary=step,
            value=bg_key_tokens,
        )
        if int(bg_key_mask[:img_key_len].sum().item()) > 0:
            key_scale_obj_to_bg[:img_key_len] = torch.where(
                bg_key_mask[:img_key_len],
                torch.full((img_key_len,), float(b), dtype=k.dtype, device=k.device),
                key_scale_obj_to_bg[:img_key_len],
            )
    key_scale_img_object = key_scale_bg_to_obj * key_scale_obj_to_bg
    k_for_img_object = k * key_scale_img_object.view(1, 1, k_len, 1)

    if (
        img_object_query_idx.numel() == 0
        and img_background_query_idx.numel() == 0
        and text_query_idx.numel() == 0
    ):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_rate, is_causal=causal
        )

    out = torch.zeros_like(q)

    if img_object_query_idx.numel() > 0:
        q_obj = q.index_select(dim=2, index=img_object_query_idx)
        mask_obj = _slice_attn_mask_rows(attn_mask, img_object_query_idx)
        out_obj = F.scaled_dot_product_attention(
            q_obj,
            k_for_img_object,
            v,
            attn_mask=mask_obj,
            dropout_p=drop_rate,
            is_causal=causal,
        )
        out.index_copy_(dim=2, index=img_object_query_idx, source=out_obj)

    if img_background_query_idx.numel() > 0:
        q_bg = q.index_select(dim=2, index=img_background_query_idx)
        mask_bg = _slice_attn_mask_rows(attn_mask, img_background_query_idx)
        out_bg = F.scaled_dot_product_attention(
            q_bg,
            k_for_img_background,
            v,
            attn_mask=mask_bg,
            dropout_p=drop_rate,
            is_causal=causal,
        )
        out.index_copy_(dim=2, index=img_background_query_idx, source=out_bg)

    if text_query_idx.numel() > 0:
        q_text = q.index_select(dim=2, index=text_query_idx)
        mask_text = _slice_attn_mask_rows(attn_mask, text_query_idx)
        out_text = F.scaled_dot_product_attention(
            q_text,
            k,
            v,
            attn_mask=mask_text,
            dropout_p=drop_rate,
            is_causal=causal,
        )
        out.index_copy_(dim=2, index=text_query_idx, source=out_text)

    return out


def get_cu_seqlens(text_mask, img_len):
    """Calculate cu_seqlens_q, cu_seqlens_kv using text_mask and img_len

    Args:
        text_mask (torch.Tensor): the mask of text
        img_len (int): the length of image

    Returns:
        torch.Tensor: the calculated cu_seqlens for flash attention
    """
    batch_size = text_mask.shape[0]
    text_len = text_mask.sum(dim=1)
    max_len = text_mask.shape[1] + img_len

    cu_seqlens = torch.zeros([2 * batch_size + 1], dtype=torch.int32, device="cuda")

    for i in range(batch_size):
        s = text_len[i] + img_len
        s1 = i * max_len + s
        s2 = (i + 1) * max_len
        cu_seqlens[2 * i + 1] = s1
        cu_seqlens[2 * i + 2] = s2

    return cu_seqlens


def attention(
    q,
    k,
    v,
    mode="flash",
    drop_rate=0,
    attn_mask=None,
    causal=False,
    cu_seqlens_q=None,
    cu_seqlens_kv=None,
    max_seqlen_q=None,
    max_seqlen_kv=None,
    batch_size=1,
    img_q_len: Optional[int] = None,
    img_kv_len: Optional[int] = None,
):
    """
    Perform QKV self attention.

    Args:
        q (torch.Tensor): Query tensor with shape [b, s, a, d], where a is the number of heads.
        k (torch.Tensor): Key tensor with shape [b, s1, a, d]
        v (torch.Tensor): Value tensor with shape [b, s1, a, d]
        mode (str): Attention mode. Choose from 'self_flash', 'cross_flash', 'torch', and 'vanilla'.
        drop_rate (float): Dropout rate in attention map. (default: 0)
        attn_mask (torch.Tensor): Attention mask with shape [b, s1] (cross_attn), or [b, a, s, s1] (torch or vanilla).
            (default: None)
        causal (bool): Whether to use causal attention. (default: False)
        cu_seqlens_q (torch.Tensor): dtype torch.int32. The cumulative sequence lengths of the sequences in the batch,
            used to index into q.
        cu_seqlens_kv (torch.Tensor): dtype torch.int32. The cumulative sequence lengths of the sequences in the batch,
            used to index into kv.
        max_seqlen_q (int): The maximum sequence length in the batch of q.
        max_seqlen_kv (int): The maximum sequence length in the batch of k and v.

    Returns:
        torch.Tensor: Output tensor after self attention with shape [b, s, ad]
    """
    if (
        _ASSOCIATED_EFFECT_COLLECTOR is not None
        and img_q_len is not None
        and img_kv_len is not None
        and img_q_len > 0
        and img_kv_len > 0
    ):
        try:
            _ASSOCIATED_EFFECT_COLLECTOR.collect(
                q_bsad=q,
                k_bsad=k,
                img_q_len=int(img_q_len),
                img_kv_len=int(img_kv_len),
                diffusion_step=get_object_wiper_diffusion_step(),
                layer_id=get_object_wiper_layer_id(),
            )
        except Exception:
            # Attention collection is best-effort and should not break generation.
            pass

    object_wiper_scaling_state = None
    force_torch_for_object_wiper = False
    if _OBJECT_WIPER_ATTENTION_CONTROL is not None:
        object_wiper_scaling_state = _resolve_object_wiper_scaling_state(
            img_q_len=img_q_len,
            img_kv_len=img_kv_len,
            control=_OBJECT_WIPER_ATTENTION_CONTROL,
            device=q.device,
        )
        if object_wiper_scaling_state is not None and mode == "flash":
            _record_object_wiper_stat(_OBJECT_WIPER_ATTENTION_CONTROL, "flash_qk_scaling_calls")
            q, k = _apply_object_wiper_qk_scaling_state(
                q_bsad=q,
                k_bsad=k,
                img_q_len=img_q_len,
                img_kv_len=img_kv_len,
                state=object_wiper_scaling_state,
            )
            object_wiper_scaling_state = None
        elif object_wiper_scaling_state is not None and mode == "vanilla":
            _record_object_wiper_stat(_OBJECT_WIPER_ATTENTION_CONTROL, "force_torch_calls")
            # Pair-specific scaling (object-query vs background-key weighting) is
            # implemented in the SDPA object-wiper path below for non-flash callers.
            mode = "torch"
            force_torch_for_object_wiper = True
        elif object_wiper_scaling_state is None:
            _record_object_wiper_stat(_OBJECT_WIPER_ATTENTION_CONTROL, "fallback_qk_scaling_calls")
            # Fallback keeps behavior for unsupported attention modes.
            q, k = _apply_object_wiper_qk_scaling_fallback(
                q_bsad=q,
                k_bsad=k,
                img_q_len=img_q_len,
                img_kv_len=img_kv_len,
                control=_OBJECT_WIPER_ATTENTION_CONTROL,
            )
    if _OBJECT_WIPER_VALUE_FEATURE_CONTROL is not None:
        v = _apply_object_wiper_value_feature_control(
            v_bsad=v,
            img_kv_len=int(img_kv_len) if img_kv_len is not None else 0,
            control=_OBJECT_WIPER_VALUE_FEATURE_CONTROL,
        )

    flash_fallback = mode == "flash" and flash_attn_varlen_func is None
    if flash_fallback:
        mode = "torch"

    pre_attn_layout, post_attn_layout = MEMORY_LAYOUT[mode]
    q = pre_attn_layout(q)
    k = pre_attn_layout(k)
    v = pre_attn_layout(v)

    if mode == "torch":
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.to(q.dtype)
        # FlashAttention path supplies packed sequence metadata; for SDPA fallback we
        # emulate valid-token masking per sample and run standard batched attention.
        if (flash_fallback or force_torch_for_object_wiper) and cu_seqlens_q is not None:
            max_len = q.shape[2]
            batch = q.shape[0]
            valid = torch.zeros((batch, max_len), dtype=torch.bool, device=q.device)
            for i in range(batch):
                packed_end = int(cu_seqlens_q[2 * i + 1].item())
                valid_len = packed_end - i * max_len
                if valid_len < 0:
                    valid_len = 0
                if valid_len > max_len:
                    valid_len = max_len
                if valid_len > 0:
                    valid[i, :valid_len] = True
            seq_mask = valid[:, None, :, None] & valid[:, None, None, :]
            if attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    attn_mask = attn_mask & seq_mask
                else:
                    attn_mask = attn_mask.masked_fill(~seq_mask, float("-inf"))
            else:
                attn_mask = seq_mask
            x = _scaled_dot_product_attention_with_object_wiper(
                q=q,
                k=k,
                v=v,
                attn_mask=attn_mask,
                drop_rate=drop_rate,
                causal=causal,
                state=object_wiper_scaling_state,
                img_q_len=int(img_q_len) if img_q_len is not None else 0,
                img_kv_len=int(img_kv_len) if img_kv_len is not None else 0,
            )
            x = x * valid[:, None, :, None].to(dtype=x.dtype)
        elif cu_seqlens_q is None:
            x = _scaled_dot_product_attention_with_object_wiper(
                q=q,
                k=k,
                v=v,
                attn_mask=attn_mask,
                drop_rate=drop_rate,
                causal=causal,
                state=object_wiper_scaling_state,
                img_q_len=int(img_q_len) if img_q_len is not None else 0,
                img_kv_len=int(img_kv_len) if img_kv_len is not None else 0,
            )
        else:
            attn1 = _scaled_dot_product_attention_with_object_wiper(
                q=q[:, :, :cu_seqlens_q[1]],
                k=k[:, :, :cu_seqlens_kv[1]],
                v=v[:, :, :cu_seqlens_kv[1]],
                attn_mask=attn_mask,
                drop_rate=drop_rate,
                causal=causal,
                state=object_wiper_scaling_state,
                img_q_len=int(img_q_len) if img_q_len is not None else 0,
                img_kv_len=int(img_kv_len) if img_kv_len is not None else 0,
            )
            attn2 = F.scaled_dot_product_attention(
                q[:, :, cu_seqlens_q[1]:],
                k[:, :, cu_seqlens_kv[1]:],
                v[:, :, cu_seqlens_kv[1]:],
                attn_mask=None,
                dropout_p=drop_rate,
                is_causal=False
            )
            x = torch.cat([attn1, attn2], dim=2)
    elif mode == "flash":
        x = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_kv,
            max_seqlen_q,
            max_seqlen_kv,
        )
        # x with shape [(bxs), a, d]
        x = x.view(
            batch_size, max_seqlen_q, x.shape[-2], x.shape[-1]
        )  # reshape x to [b, s, a, d]
    elif mode == "vanilla":
        scale_factor = 1 / math.sqrt(q.size(-1))

        b, a, s, _ = q.shape
        s1 = k.size(2)
        attn_bias = torch.zeros(b, a, s, s1, dtype=q.dtype, device=q.device)
        if causal:
            # Only applied to self attention
            assert (
                attn_mask is None
            ), "Causal mask and attn_mask cannot be used together"
            temp_mask = torch.ones(b, a, s, s, dtype=torch.bool, device=q.device).tril(
                diagonal=0
            )
            attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
            attn_bias.to(q.dtype)

        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                attn_bias.masked_fill_(attn_mask.logical_not(), float("-inf"))
            else:
                attn_bias += attn_mask

        # TODO: Maybe force q and k to be float32 to avoid numerical overflow
        attn = (q @ k.transpose(-2, -1)) * scale_factor
        attn += attn_bias
        attn = attn.softmax(dim=-1)
        attn = torch.dropout(attn, p=drop_rate, train=True)
        x = attn @ v
    else:
        raise NotImplementedError(f"Unsupported attention mode: {mode}")

    x = post_attn_layout(x)
    b, s, a, d = x.shape
    out = x.reshape(b, s, -1)
    return out


def parallel_attention(
    hybrid_seq_parallel_attn,
    q,
    k,
    v,
    img_q_len,
    img_kv_len,
    cu_seqlens_q,
    cu_seqlens_kv
):
    attn1 = hybrid_seq_parallel_attn(
        None,
        q[:, :img_q_len, :, :],
        k[:, :img_kv_len, :, :],
        v[:, :img_kv_len, :, :],
        dropout_p=0.0,
        causal=False,
        joint_tensor_query=q[:,img_q_len:cu_seqlens_q[1]],
        joint_tensor_key=k[:,img_kv_len:cu_seqlens_kv[1]],
        joint_tensor_value=v[:,img_kv_len:cu_seqlens_kv[1]],
        joint_strategy="rear",
    )
    if flash_attn.__version__ >= '2.7.0':
        attn2, *_ = _flash_attn_forward(
            q[:,cu_seqlens_q[1]:],
            k[:,cu_seqlens_kv[1]:],
            v[:,cu_seqlens_kv[1]:],
            dropout_p=0.0,
            softmax_scale=q.shape[-1] ** (-0.5),
            causal=False,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )
    else:
        attn2, *_ = _flash_attn_forward(
            q[:,cu_seqlens_q[1]:],
            k[:,cu_seqlens_kv[1]:],
            v[:,cu_seqlens_kv[1]:],
            dropout_p=0.0,
            softmax_scale=q.shape[-1] ** (-0.5),
            causal=False,
            window_size=(-1, -1),
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )
    attn = torch.cat([attn1, attn2], dim=1)
    b, s, a, d = attn.shape
    attn = attn.reshape(b, s, -1)

    return attn
