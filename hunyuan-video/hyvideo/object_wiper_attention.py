import math

import torch
import torch.nn.functional as F


class AssociatedEffectAttentionCollector:
    """
    Collects image-token attention statistics for masked object queries and derives
    an associated-effect token mask.
    """

    def __init__(
        self,
        *,
        query_token_mask: torch.Tensor,
        text_query_mask: torch.Tensor | None = None,
        text_object_query_mask: torch.Tensor | None = None,
        text_effect_query_mask: torch.Tensor | None = None,
        collector_mode: str = "default",
        proposal_step_ids: tuple[int, ...] = (6, 7, 10),
        total_steps: int = 25,
        adaptive_window_steps: int = 15,
        single_layer_start: int | None = None,
        adaptive_single_only: bool = True,
        collect_every: int = 12,
        max_calls: int = 192,
        max_heads: int | None = 4,
        max_query_tokens: int | None = 256,
        quantile: float = 0.985,
        min_extra_tokens: int = 32,
        max_extra_ratio: float = 0.08,
        locality_radius_tokens: int = 6,
        spatial_smooth_radius: int = 1,
        adaptive_quantile: float | None = None,
        adaptive_min_extra_tokens: int | None = None,
        adaptive_max_extra_ratio: float | None = None,
        adaptive_locality_radius_tokens: int | None = None,
        adaptive_spatial_smooth_radius: int | None = None,
        assoc_mode: str = "text_or_two_hop",
        final_mask_threshold_scale: float = 1.0,
        adaptive_mask_threshold_scale: float = 1.0,
        diagnostic_grid_size: int = 12,
    ):
        self.query_token_mask_flat = (
            query_token_mask.detach().flatten().to(dtype=torch.bool, device="cpu")
        )
        self.token_shape = tuple(int(v) for v in query_token_mask.shape[-3:])
        self.tokens_per_frame = (
            int(self.token_shape[1] * self.token_shape[2]) if len(self.token_shape) == 3 else None
        )
        self.text_query_mask_flat = (
            text_query_mask.detach().flatten().to(dtype=torch.bool, device="cpu")
            if text_query_mask is not None
            else None
        )
        self.text_object_query_mask_flat = (
            text_object_query_mask.detach().flatten().to(dtype=torch.bool, device="cpu")
            if text_object_query_mask is not None
            else None
        )
        self.text_effect_query_mask_flat = (
            text_effect_query_mask.detach().flatten().to(dtype=torch.bool, device="cpu")
            if text_effect_query_mask is not None
            else None
        )
        mode = str(collector_mode or "default").strip().lower()
        if mode not in {"default", "paper_repro"}:
            raise ValueError(f"collector_mode must be 'default' or 'paper_repro'; got '{collector_mode}'")
        self.collector_mode = mode
        self.proposal_step_ids = tuple(sorted({int(s) for s in proposal_step_ids if int(s) >= 0}))
        self.total_steps = max(1, int(total_steps))
        self.adaptive_window_steps = max(1, min(self.total_steps, int(adaptive_window_steps)))
        self.single_layer_start = int(single_layer_start) if single_layer_start is not None else None
        self.adaptive_single_only = bool(adaptive_single_only)
        self.collect_every = max(1, int(collect_every))
        self.max_calls = max(1, int(max_calls))
        self.max_heads = None if max_heads is None or int(max_heads) <= 0 else max(1, int(max_heads))
        self.max_query_tokens = (
            None if max_query_tokens is None or int(max_query_tokens) <= 0 else max(1, int(max_query_tokens))
        )
        if self.collector_mode == "paper_repro":
            # The strict lane should collect every eligible proposal/adaptive call.
            # Preserve the caller's intent when it is already larger, but do not let
            # a small bookkeeping cap truncate full-layer collection.
            self.max_calls = max(self.max_calls, int(self.total_steps * 512))
        self.quantile = float(max(0.0, min(1.0, quantile)))
        self.min_extra_tokens = max(0, int(min_extra_tokens))
        self.max_extra_ratio = float(max(0.0, min(1.0, max_extra_ratio)))
        self.locality_radius_tokens = max(0, int(locality_radius_tokens))
        self.spatial_smooth_radius = max(0, int(spatial_smooth_radius))
        self.adaptive_quantile = float(
            max(0.0, min(1.0, adaptive_quantile if adaptive_quantile is not None else self.quantile))
        )
        self.adaptive_min_extra_tokens = max(
            0,
            int(adaptive_min_extra_tokens if adaptive_min_extra_tokens is not None else self.min_extra_tokens),
        )
        self.adaptive_max_extra_ratio = float(
            max(
                0.0,
                min(1.0, adaptive_max_extra_ratio if adaptive_max_extra_ratio is not None else self.max_extra_ratio),
            )
        )
        self.adaptive_locality_radius_tokens = max(
            0,
            int(
                adaptive_locality_radius_tokens
                if adaptive_locality_radius_tokens is not None
                else self.locality_radius_tokens
            ),
        )
        self.adaptive_spatial_smooth_radius = max(
            0,
            int(
                adaptive_spatial_smooth_radius
                if adaptive_spatial_smooth_radius is not None
                else self.spatial_smooth_radius
            ),
        )
        mode = str(assoc_mode or "text_or_two_hop").strip().lower()
        if mode not in {"text_or_two_hop", "direct_object_1hop", "text_or_two_hop_plus_1hop"}:
            raise ValueError(
                "assoc_mode must be 'text_or_two_hop', 'direct_object_1hop', or "
                "'text_or_two_hop_plus_1hop'; "
                f"got '{assoc_mode}'"
            )
        self.assoc_mode = mode
        self.final_mask_threshold_scale = float(max(0.0, final_mask_threshold_scale))
        self.adaptive_mask_threshold_scale = float(max(0.0, adaptive_mask_threshold_scale))
        self.diagnostic_grid_size = max(2, int(diagnostic_grid_size))

        self.call_count = 0
        self.total_updates = 0
        self.assoc_updates = 0
        self.cross_score_sum_cpu: torch.Tensor | None = None
        self.self_score_sum_cpu: torch.Tensor | None = None
        self.assoc_cross_score_sum_cpu: torch.Tensor | None = None
        self.assoc_self_score_sum_cpu: torch.Tensor | None = None
        self.step_self_score_sum_cpu: dict[int, torch.Tensor] = {}
        self.step_update_count: dict[int, int] = {}
        self.step_cross_score_sum_cpu: dict[int, torch.Tensor] = {}
        self.step_cross_update_count: dict[int, int] = {}
        self.step_assoc_self_score_sum_cpu: dict[int, torch.Tensor] = {}
        self.step_assoc_update_count: dict[int, int] = {}
        self.step_cross_raw_proposal_mask_cpu: dict[int, torch.Tensor] = {}
        self.step_cross_proposal_mask_cpu: dict[int, torch.Tensor] = {}
        self.step_direct_object_proposal_mask_cpu: dict[int, torch.Tensor] = {}
        self.last_associated_effect_diagnostics: dict[str, object] = {}
        self.last_adaptive_mask_diagnostics: list[dict[str, object]] = []
        self.query_token_count = int(self.query_token_mask_flat.sum().item())
        self.text_query_token_count = int(self.text_query_mask_flat.sum().item()) if self.text_query_mask_flat is not None else 0
        self.text_object_query_token_count = (
            int(self.text_object_query_mask_flat.sum().item()) if self.text_object_query_mask_flat is not None else 0
        )
        self.text_effect_query_token_count = (
            int(self.text_effect_query_mask_flat.sum().item()) if self.text_effect_query_mask_flat is not None else 0
        )

    def _proposal_grouping_mode(self) -> str:
        if self.collector_mode == "paper_repro":
            has_object = self.text_object_query_mask_flat is not None
            has_effect = self.text_effect_query_mask_flat is not None
            if has_object and has_effect:
                return "effect_gated_by_object_linkage"
            if has_object or has_effect:
                return "single_group_text"
        return "combined_or_legacy"

    def _select_mask_indices(
        self,
        *,
        mask_flat: torch.Tensor | None,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if mask_flat is None:
            return None
        mask_slice = mask_flat[:seq_len]
        if mask_slice.numel() == 0:
            return None
        idx = torch.nonzero(mask_slice, as_tuple=False).flatten()
        if idx.numel() == 0:
            return None
        if self.max_query_tokens is not None and idx.numel() > self.max_query_tokens:
            pick = torch.linspace(
                0,
                idx.numel() - 1,
                steps=self.max_query_tokens,
                dtype=torch.float32,
                device=idx.device,
            ).round().to(dtype=torch.long)
            idx = idx[pick]
        return idx.to(device=device, dtype=torch.long)

    def _candidate_indices_from_scores(self, scores: torch.Tensor) -> torch.Tensor | None:
        if scores.numel() == 0:
            return None
        threshold = torch.quantile(scores, self.quantile)
        idx = torch.nonzero(scores >= threshold, as_tuple=False).flatten()
        if idx.numel() == 0:
            return None
        budget = int(max(self.min_extra_tokens, int(scores.numel() * self.max_extra_ratio)))
        budget = min(max(1, budget), int(scores.numel()))
        if idx.numel() > budget:
            keep = idx[torch.topk(scores[idx], k=budget).indices]
            return keep
        return idx

    @staticmethod
    def _otsu_threshold(scores: torch.Tensor) -> float:
        flat = scores.detach().flatten().to(dtype=torch.float32, device="cpu")
        if flat.numel() == 0:
            return 0.0
        finite = torch.isfinite(flat)
        if not bool(finite.any()):
            return 0.0
        flat = flat[finite]
        if flat.numel() == 0:
            return 0.0
        v_min = float(flat.min().item())
        v_max = float(flat.max().item())
        if not math.isfinite(v_min) or not math.isfinite(v_max):
            return 0.0
        if v_max <= v_min:
            return v_max

        bins = 256
        hist = torch.histc(flat, bins=bins, min=v_min, max=v_max)
        prob = hist / hist.sum().clamp_min(1e-12)
        omega = torch.cumsum(prob, dim=0)
        centers = torch.linspace(v_min, v_max, steps=bins, dtype=torch.float32)
        mu = torch.cumsum(prob * centers, dim=0)
        mu_total = mu[-1]
        denom = (omega * (1.0 - omega)).clamp_min(1e-12)
        sigma_between = ((mu_total * omega - mu) ** 2) / denom
        best_idx = int(torch.argmax(sigma_between).item())
        return float(centers[best_idx].item())

    def _cross_attention_heat_for_mask(
        self,
        *,
        txt_q: torch.Tensor,
        k_img: torch.Tensor,
        mask_flat: torch.Tensor | None,
        txt_q_len: int,
        scale: float,
    ) -> torch.Tensor | None:
        txt_idx = self._select_mask_indices(
            mask_flat=mask_flat,
            seq_len=txt_q_len,
            device=txt_q.device,
        )
        if txt_idx is None or txt_idx.numel() == 0:
            return None
        txt_sel = txt_q.index_select(dim=2, index=txt_idx)
        cross_scores = torch.einsum("bhqd,bhkd->bhqk", txt_sel, k_img) * scale
        cross_attn = torch.softmax(cross_scores, dim=-1)
        return cross_attn.mean(dim=(0, 1, 2))

    def _proposal_indices_from_cross_heat(self, scores: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if scores.numel() == 0:
            return None, None
        threshold = self._otsu_threshold(scores)
        raw_idx = torch.nonzero(scores >= threshold, as_tuple=False).flatten()
        idx = raw_idx
        if self.collector_mode == "paper_repro":
            floor_tokens = int(max(8, min(24, max(1, int(scores.numel() * 0.004)))))
            if 0 < idx.numel() < floor_tokens:
                topk = min(int(scores.numel()), floor_tokens)
                support_idx = torch.topk(scores, k=topk).indices
                idx = torch.unique(torch.cat([idx, support_idx], dim=0), sorted=False)
        if idx.numel() == 0 or idx.numel() == scores.numel():
            return raw_idx, self._candidate_indices_from_scores(scores)
        return raw_idx, idx

    @staticmethod
    def _full_mask_indices(
        *,
        mask_flat: torch.Tensor | None,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if mask_flat is None:
            return None
        mask_slice = mask_flat[:seq_len]
        if mask_slice.numel() == 0:
            return None
        idx = torch.nonzero(mask_slice, as_tuple=False).flatten()
        if idx.numel() == 0:
            return None
        return idx.to(device=device, dtype=torch.long)

    @staticmethod
    def _self_response_ratio(
        *,
        q_img: torch.Tensor,
        k_img: torch.Tensor,
        key_indices: torch.Tensor | None,
        scale: float,
        token_shape: tuple[int, int, int] | None = None,
        same_frame_only: bool = False,
        query_chunk_size: int = 256,
    ) -> torch.Tensor | None:
        if key_indices is None or key_indices.numel() == 0:
            return None
        if q_img.numel() == 0 or k_img.numel() == 0:
            return None

        key_count = int(k_img.shape[2])
        key_indices = key_indices.to(device=q_img.device, dtype=torch.long)
        key_indices = key_indices[(key_indices >= 0) & (key_indices < key_count)]
        if key_indices.numel() == 0:
            return None

        total_queries = int(q_img.shape[2])
        if total_queries <= 0:
            return None

        if same_frame_only and token_shape is not None and len(token_shape) == 3:
            frame_count, token_h, token_w = (int(v) for v in token_shape)
            tokens_per_frame = int(token_h * token_w)
            if frame_count > 0 and tokens_per_frame > 0:
                response_frames = []
                for frame_idx in range(frame_count):
                    frame_start = frame_idx * tokens_per_frame
                    frame_end = min(total_queries, frame_start + tokens_per_frame)
                    key_end = min(key_count, frame_start + tokens_per_frame)
                    if frame_start >= total_queries or frame_start >= key_count or frame_end <= frame_start:
                        break

                    q_frame = q_img[:, :, frame_start:frame_end, :]
                    k_frame = k_img[:, :, frame_start:key_end, :]
                    local_keys = key_indices[(key_indices >= frame_start) & (key_indices < key_end)] - frame_start
                    if k_frame.numel() == 0:
                        continue

                    frame_query_count = int(q_frame.shape[2])
                    chunk = max(1, min(int(query_chunk_size), frame_query_count))
                    frame_responses = []
                    for start in range(0, frame_query_count, chunk):
                        end = min(frame_query_count, start + chunk)
                        q_chunk = q_frame[:, :, start:end, :]
                        scores = torch.einsum("bhqd,bhkd->bhqk", q_chunk, k_frame) * scale
                        if local_keys.numel() == 0:
                            frame_responses.append(
                                torch.zeros(
                                    scores.shape[:3],
                                    dtype=scores.dtype,
                                    device=scores.device,
                                )
                            )
                            continue
                        log_denom = torch.logsumexp(scores, dim=-1)
                        log_num = torch.logsumexp(scores.index_select(dim=-1, index=local_keys), dim=-1)
                        frame_responses.append(torch.exp(log_num - log_denom))

                    if frame_responses:
                        response_frames.append(torch.cat(frame_responses, dim=2))

                if response_frames:
                    response = torch.cat(response_frames, dim=2).mean(dim=(0, 1))
                    if response.shape[0] < total_queries:
                        padded = torch.zeros(total_queries, dtype=response.dtype, device=response.device)
                        padded[: response.shape[0]] = response
                        response = padded
                    return response

        chunk = max(1, min(int(query_chunk_size), total_queries))
        responses = []
        for start in range(0, total_queries, chunk):
            end = min(total_queries, start + chunk)
            q_chunk = q_img[:, :, start:end, :]
            scores = torch.einsum("bhqd,bhkd->bhqk", q_chunk, k_img) * scale
            log_denom = torch.logsumexp(scores, dim=-1)
            log_num = torch.logsumexp(scores.index_select(dim=-1, index=key_indices), dim=-1)
            responses.append(torch.exp(log_num - log_denom))

        response = torch.cat(responses, dim=2).mean(dim=(0, 1))
        return response

    @staticmethod
    def _accumulate(sum_buf: torch.Tensor | None, cur: torch.Tensor) -> torch.Tensor:
        if sum_buf is None or sum_buf.shape[0] != cur.shape[0]:
            sum_buf = torch.zeros_like(cur)
        sum_buf += cur
        return sum_buf

    @staticmethod
    def _mask_from_indices(length: int, indices: torch.Tensor | None) -> torch.Tensor:
        mask = torch.zeros(length, dtype=torch.bool)
        if indices is None or indices.numel() == 0:
            return mask
        safe_idx = indices.detach().to(dtype=torch.long, device="cpu")
        safe_idx = safe_idx[(safe_idx >= 0) & (safe_idx < length)]
        if safe_idx.numel() > 0:
            mask[safe_idx] = True
        return mask

    @staticmethod
    def _round_nested(values):
        if isinstance(values, list):
            return [AssociatedEffectAttentionCollector._round_nested(v) for v in values]
        return round(float(values), 4)

    @staticmethod
    def _flatten_to_token_volume(
        values: torch.Tensor | None,
        *,
        token_shape: torch.Size | tuple[int, ...],
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if values is None:
            return None
        total_tokens = int(torch.tensor(token_shape).prod().item())
        flat = values.detach().to(dtype=dtype, device="cpu").flatten()
        if flat.numel() < total_tokens:
            padded = torch.zeros(total_tokens, dtype=dtype)
            padded[: flat.numel()] = flat
            flat = padded
        else:
            flat = flat[:total_tokens]
        return flat.view(*token_shape)

    @classmethod
    def _summarize_exact_binary_mask(
        cls,
        mask: torch.Tensor | None,
        *,
        token_shape: torch.Size | tuple[int, ...] | None = None,
    ) -> dict[str, object] | None:
        if mask is None or token_shape is None or len(token_shape) < 3:
            return None
        volume = cls._flatten_to_token_volume(mask, token_shape=token_shape, dtype=torch.bool)
        if volume is None:
            return None

        frame_count, token_h, token_w = (int(v) for v in volume.shape[:3])
        tokens_per_frame = int(token_h * token_w)
        frames: dict[str, object] = {}
        total_count = 0
        for frame_idx in range(frame_count):
            frame = volume[frame_idx]
            coords = torch.nonzero(frame, as_tuple=False)
            token_entries = []
            for row, col in coords.tolist():
                flat_index = int(frame_idx * tokens_per_frame + int(row) * token_w + int(col))
                token_entries.append(
                    {
                        "flat_index": flat_index,
                        "row": int(row),
                        "col": int(col),
                    }
                )
            count = int(coords.shape[0])
            total_count += count
            frames[f"frame_{frame_idx:02d}"] = {
                "count": count,
                "coverage": round(float(frame.float().mean().item()), 6),
                "tokens": token_entries,
            }
        return {
            "token_shape": [frame_count, token_h, token_w],
            "total_count": int(total_count),
            "total_coverage": round(float(volume.float().mean().item()), 6),
            "frames": frames,
        }

    @classmethod
    def _summarize_score_token_tables(
        cls,
        scores: torch.Tensor | None,
        *,
        core_token_mask: torch.Tensor,
        token_shape: torch.Size | tuple[int, ...],
        threshold: float,
        frame_thresholds: list[dict[str, float | int]] | None = None,
        top_k: int = 16,
        threshold_band_k: int = 12,
    ) -> dict[str, object] | None:
        if scores is None or len(token_shape) < 3:
            return None
        volume_scores = cls._flatten_to_token_volume(scores, token_shape=token_shape, dtype=torch.float32)
        volume_core = cls._flatten_to_token_volume(core_token_mask, token_shape=token_shape, dtype=torch.bool)
        if volume_scores is None or volume_core is None:
            return None

        thresholds_by_frame: dict[int, float] = {}
        for item in frame_thresholds or []:
            frame_idx = int(item.get("frame_index", -1))
            if frame_idx >= 0:
                thresholds_by_frame[frame_idx] = float(item.get("threshold", threshold))

        frame_count, token_h, token_w = (int(v) for v in volume_scores.shape[:3])
        tokens_per_frame = int(token_h * token_w)
        frames: dict[str, object] = {}
        for frame_idx in range(frame_count):
            frame_scores = volume_scores[frame_idx]
            frame_core = volume_core[frame_idx]
            frame_noncore = ~frame_core
            coords = torch.nonzero(frame_noncore, as_tuple=False)
            frame_threshold = float(thresholds_by_frame.get(frame_idx, threshold))
            if coords.numel() == 0:
                frames[f"frame_{frame_idx:02d}"] = {
                    "threshold": round(frame_threshold, 6),
                    "top_noncore_tokens": [],
                    "threshold_band_tokens": [],
                }
                continue

            coord_rows = coords[:, 0]
            coord_cols = coords[:, 1]
            frame_noncore_scores = frame_scores[coord_rows, coord_cols]

            def _token_entry(local_index: int) -> dict[str, object]:
                row = int(coord_rows[local_index].item())
                col = int(coord_cols[local_index].item())
                score = float(frame_noncore_scores[local_index].item())
                flat_index = int(frame_idx * tokens_per_frame + row * token_w + col)
                return {
                    "flat_index": flat_index,
                    "row": row,
                    "col": col,
                    "score": round(score, 6),
                    "selected": bool(score >= frame_threshold),
                    "score_minus_threshold": round(float(score - frame_threshold), 6),
                }

            top_count = min(max(0, int(top_k)), int(frame_noncore_scores.numel()))
            top_indices = (
                torch.topk(frame_noncore_scores, k=top_count).indices.tolist()
                if top_count > 0
                else []
            )
            margin_count = min(max(0, int(threshold_band_k)), int(frame_noncore_scores.numel()))
            margin_indices = (
                torch.argsort(torch.abs(frame_noncore_scores - float(frame_threshold)))[:margin_count].tolist()
                if margin_count > 0
                else []
            )
            frames[f"frame_{frame_idx:02d}"] = {
                "threshold": round(frame_threshold, 6),
                "top_noncore_tokens": [_token_entry(int(local_idx)) for local_idx in top_indices],
                "threshold_band_tokens": [_token_entry(int(local_idx)) for local_idx in margin_indices],
            }

        return {
            "token_shape": [frame_count, token_h, token_w],
            "top_k": int(top_k),
            "threshold_band_k": int(threshold_band_k),
            "frames": frames,
        }

    @classmethod
    def _summarize_heatmap(cls, scores: torch.Tensor | None, *, token_shape: torch.Size, grid_size: int) -> dict[str, object] | None:
        if scores is None:
            return None
        total_tokens = int(torch.tensor(token_shape).prod().item())
        flat = scores.detach().to(dtype=torch.float32, device="cpu").flatten()
        if flat.numel() < total_tokens:
            padded = torch.zeros(total_tokens, dtype=torch.float32)
            padded[: flat.numel()] = flat
            flat = padded
        else:
            flat = flat[:total_tokens]

        volume = flat.view(1, 1, *token_shape).float()
        temporal_mean = volume.mean(dim=2, keepdim=True)
        temporal_mean = F.interpolate(
            temporal_mean,
            size=(1, grid_size, grid_size),
            mode="trilinear",
            align_corners=False,
        )[0, 0, 0]

        frame_count = int(token_shape[0]) if len(token_shape) > 0 else 1
        frame_ids = sorted({0, max(0, frame_count // 2), max(0, frame_count - 1)})
        if len(frame_ids) == 1:
            frame_labels = ("first",)
        elif len(frame_ids) == 2:
            frame_labels = ("first", "last")
        else:
            frame_labels = ("first", "mid", "last")
        frame_maps: dict[str, object] = {}
        for idx, label in zip(frame_ids, frame_labels):
            frame = volume[0, 0, idx : idx + 1]
            frame = F.interpolate(
                frame.unsqueeze(0),
                size=(grid_size, grid_size),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            frame_maps[label] = cls._round_nested(frame.tolist())
        all_frame_maps: dict[str, object] = {}
        for idx in range(frame_count):
            frame = volume[0, 0, idx : idx + 1]
            frame = F.interpolate(
                frame.unsqueeze(0),
                size=(grid_size, grid_size),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            all_frame_maps[f"frame_{idx:02d}"] = cls._round_nested(frame.tolist())

        return {
            "mean": round(float(flat.mean().item()), 6),
            "max": round(float(flat.max().item()), 6),
            "coverage_at_0_5": round(float((flat >= 0.5).float().mean().item()), 6),
            "temporal_mean": cls._round_nested(temporal_mean.tolist()),
            "frames": frame_maps,
            "all_frames": all_frame_maps,
        }

    @classmethod
    def _summarize_binary_mask(
        cls,
        mask: torch.Tensor | None,
        *,
        token_shape: torch.Size | None = None,
        grid_size: int | None = None,
    ) -> dict[str, object] | None:
        if mask is None:
            return None
        flat = mask.detach().to(dtype=torch.bool, device="cpu").flatten()
        summary = {
            "count": int(flat.sum().item()),
            "coverage": round(float(flat.float().mean().item()), 6),
        }
        if token_shape is not None and len(token_shape) >= 3:
            total_tokens = int(torch.tensor(token_shape).prod().item())
            if flat.numel() < total_tokens:
                padded = torch.zeros(total_tokens, dtype=torch.bool)
                padded[: flat.numel()] = flat
                flat = padded
            else:
                flat = flat[:total_tokens]
            volume = flat.view(*token_shape)
            frame_cov = volume.float().mean(dim=(1, 2))
            frame_ids = sorted({0, max(0, int(volume.shape[0]) // 2), max(0, int(volume.shape[0]) - 1)})
            if len(frame_ids) == 1:
                frame_labels = ("first",)
            elif len(frame_ids) == 2:
                frame_labels = ("first", "last")
            else:
                frame_labels = ("first", "mid", "last")
            summary["frame_coverage_first_mid_last"] = {str(idx): round(float(frame_cov[idx].item()), 6) for idx in frame_ids}
            summary["frame_coverage_mean"] = round(float(frame_cov.mean().item()), 6)
            summary["frame_coverage_max"] = round(float(frame_cov.max().item()), 6)
            if grid_size is not None and int(grid_size) > 0:
                frame_maps: dict[str, object] = {}
                all_frame_maps: dict[str, object] = {}
                volume_f = volume.float()
                for idx, label in zip(frame_ids, frame_labels):
                    frame = volume_f[idx : idx + 1].unsqueeze(0)
                    frame = F.interpolate(
                        frame,
                        size=(grid_size, grid_size),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    frame_maps[label] = cls._round_nested(frame.tolist())
                for idx in range(int(volume.shape[0])):
                    frame = volume_f[idx : idx + 1].unsqueeze(0)
                    frame = F.interpolate(
                        frame,
                        size=(grid_size, grid_size),
                        mode="bilinear",
                        align_corners=False,
                    )[0, 0]
                    all_frame_maps[f"frame_{idx:02d}"] = cls._round_nested(frame.tolist())
                summary["frames"] = frame_maps
                summary["all_frames"] = all_frame_maps
        return summary

    @classmethod
    def _summarize_support_counts(
        cls,
        counts: torch.Tensor | None,
        *,
        token_shape: torch.Size,
        grid_size: int,
    ) -> dict[str, object] | None:
        if counts is None:
            return None
        cpu = counts.detach().to(dtype=torch.float32, device="cpu").flatten()
        if cpu.numel() <= 0:
            return None
        nonzero = cpu[cpu > 0]
        return {
            "max": int(cpu.max().item()) if cpu.numel() > 0 else 0,
            "nonzero_count": int((cpu > 0).sum().item()),
            "nonzero_coverage": round(float((cpu > 0).float().mean().item()), 6),
            "nonzero_mean": round(float(nonzero.mean().item()), 6) if nonzero.numel() > 0 else 0.0,
            "heatmap": cls._summarize_heatmap(cpu, token_shape=token_shape, grid_size=grid_size),
        }

    def _noncore_candidate_mask(
        self,
        *,
        scores: torch.Tensor,
        noncore: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        candidate = torch.zeros_like(noncore, dtype=torch.bool)
        noncore_scores = scores[noncore]
        if noncore_scores.numel() == 0:
            return candidate, 0.0
        threshold = self._select_final_mask_threshold(noncore_scores)
        candidate[noncore] = noncore_scores >= threshold
        return candidate, float(threshold)

    def _normalize_scores_per_frame(self, scores: torch.Tensor) -> torch.Tensor:
        if len(self.token_shape) != 3:
            return scores
        total_tokens = int(math.prod(self.token_shape))
        cpu = scores.detach().to(dtype=torch.float32, device="cpu").flatten()
        if cpu.numel() < total_tokens:
            padded = torch.zeros(total_tokens, dtype=torch.float32)
            padded[: cpu.numel()] = cpu
            cpu = padded
        else:
            cpu = cpu[:total_tokens]
        volume = cpu.view(*self.token_shape)
        norm = torch.zeros_like(volume)
        for frame_idx in range(int(volume.shape[0])):
            frame = volume[frame_idx]
            frame_max = float(frame.max().item())
            if frame_max > 0.0:
                norm[frame_idx] = frame / frame_max
        return norm.flatten()

    def _per_frame_noncore_candidate_mask(
        self,
        *,
        scores: torch.Tensor,
        core_token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, float, list[dict[str, float | int]]]:
        flat_core_cpu = core_token_mask.detach().to(dtype=torch.bool, device="cpu").flatten()
        total_tokens = int(flat_core_cpu.numel())
        cpu = scores.detach().to(dtype=torch.float32, device="cpu").flatten()
        if cpu.numel() < total_tokens:
            padded = torch.zeros(total_tokens, dtype=torch.float32)
            padded[: cpu.numel()] = cpu
            cpu = padded
        else:
            cpu = cpu[:total_tokens]

        volume_shape: tuple[int, ...] | None = None
        if len(self.token_shape) == 3 and int(math.prod(self.token_shape)) == total_tokens:
            volume_shape = tuple(int(v) for v in self.token_shape)
        elif len(core_token_mask.shape) >= 3:
            volume_shape = tuple(int(v) for v in core_token_mask.shape)

        if volume_shape is None:
            noncore = ~flat_core_cpu
            candidate, threshold = self._noncore_candidate_mask(scores=cpu, noncore=noncore)
            return candidate, float(threshold), [
                {
                    "frame_index": 0,
                    "threshold": round(float(threshold), 6),
                    "count": int((candidate & noncore).sum().item()),
                    "coverage": round(float(candidate.float().mean().item()), 6),
                }
            ]

        candidate = torch.zeros(total_tokens, dtype=torch.bool)
        volume_scores = cpu.view(*volume_shape)
        volume_core = flat_core_cpu.view(*volume_shape)
        frame_thresholds: list[dict[str, float | int]] = []

        # First pass: compute per-frame Otsu thresholds
        per_frame_thresholds: list[tuple[int, float]] = []
        for frame_idx in range(int(volume_scores.shape[0])):
            frame_core = volume_core[frame_idx]
            frame_noncore = ~frame_core
            noncore_scores = volume_scores[frame_idx][frame_noncore]
            if noncore_scores.numel() <= 0:
                continue
            threshold = self._otsu_threshold(noncore_scores)
            if math.isfinite(threshold):
                threshold = float(max(0.0, threshold * self.final_mask_threshold_scale))
            else:
                threshold = 0.0
            per_frame_thresholds.append((frame_idx, threshold))

        # Use minimum threshold across frames so temporally consistent
        # features (reflections, shadows) are not lost when one frame's
        # score distribution is tighter than another's.
        if per_frame_thresholds:
            unified_threshold = min(t for _, t in per_frame_thresholds)
        else:
            unified_threshold = 0.0

        # Second pass: apply unified threshold to all frames
        for frame_idx in range(int(volume_scores.shape[0])):
            frame_scores = volume_scores[frame_idx]
            frame_core = volume_core[frame_idx]
            frame_noncore = ~frame_core
            noncore_scores = frame_scores[frame_noncore]
            if noncore_scores.numel() <= 0:
                frame_thresholds.append(
                    {
                        "frame_index": int(frame_idx),
                        "threshold": 0.0,
                        "otsu_threshold": 0.0,
                        "count": 0,
                        "coverage": 0.0,
                    }
                )
                continue
            # Find this frame's own Otsu threshold for diagnostics
            own_threshold = 0.0
            for fi, ft in per_frame_thresholds:
                if fi == frame_idx:
                    own_threshold = ft
                    break
            frame_candidate = torch.zeros_like(frame_core, dtype=torch.bool)
            frame_candidate[frame_noncore] = noncore_scores >= float(unified_threshold)
            candidate.view(*volume_shape)[frame_idx] = frame_candidate
            frame_thresholds.append(
                {
                    "frame_index": int(frame_idx),
                    "threshold": round(float(unified_threshold), 6),
                    "otsu_threshold": round(float(own_threshold), 6),
                    "count": int(frame_candidate.sum().item()),
                    "coverage": round(float(frame_candidate.float().mean().item()), 6),
                }
            )
        return candidate, float(unified_threshold), frame_thresholds

    def _build_step_support_counts(
        self,
        *,
        noncore: torch.Tensor,
        total_tokens: int,
    ) -> tuple[torch.Tensor, list[dict[str, float | int]]]:
        support_counts = torch.zeros(total_tokens, dtype=torch.int32)
        step_thresholds: list[dict[str, float | int]] = []
        for step in sorted(self.step_assoc_self_score_sum_cpu.keys()):
            score_sum = self.step_assoc_self_score_sum_cpu.get(step)
            if score_sum is None:
                continue
            score_count = max(1, int(self.step_assoc_update_count.get(step, 1)))
            scores = (score_sum / float(score_count)).detach().to(dtype=torch.float32, device="cpu")
            if scores.numel() < total_tokens:
                padded = torch.zeros(total_tokens, dtype=torch.float32)
                padded[: scores.numel()] = scores
                scores = padded
            else:
                scores = scores[:total_tokens]
            candidate, threshold = self._noncore_candidate_mask(scores=scores, noncore=noncore)
            support_counts += candidate.to(dtype=torch.int32)
            step_thresholds.append(
                {
                    "step": int(step),
                    "threshold": round(float(threshold), 6),
                    "count": int(candidate.sum().item()),
                    "coverage": round(float(candidate.float().mean().item()), 6),
                }
            )
        return support_counts, step_thresholds

    def _select_final_mask_threshold(self, scores: torch.Tensor) -> float:
        if self.collector_mode == "paper_repro":
            threshold = self._otsu_threshold(scores)
            if math.isfinite(threshold):
                return float(max(0.0, threshold * self.final_mask_threshold_scale))
        return float(torch.quantile(scores, self.quantile).item())

    def _record_step_tensor(
        self,
        *,
        target: dict[int, torch.Tensor],
        step: int,
        value: torch.Tensor,
        mode: str = "sum",
    ) -> None:
        cur = value.detach().to(dtype=torch.float32, device="cpu")
        if step not in target or target[step].shape[0] != cur.shape[0]:
            target[step] = cur.clone()
            return
        if mode == "max":
            target[step] = torch.maximum(target[step], cur)
            return
        target[step] += cur

    @torch.no_grad()
    def collect(
        self,
        *,
        q_bsad: torch.Tensor,
        k_bsad: torch.Tensor,
        img_q_len: int,
        img_kv_len: int,
        diffusion_step: int | None = None,
        layer_id: int | None = None,
    ) -> None:
        if img_q_len <= 0 or img_kv_len <= 0:
            return

        step = int(max(0, diffusion_step)) if diffusion_step is not None else 0
        is_mmdit_layer = True
        is_single_layer = True
        if self.single_layer_start is not None and layer_id is not None:
            is_mmdit_layer = int(layer_id) < int(self.single_layer_start)
            is_single_layer = int(layer_id) >= int(self.single_layer_start)
        use_for_assoc = (((not self.proposal_step_ids) or (step in self.proposal_step_ids)) and is_mmdit_layer)
        adaptive_start = max(0, int(self.total_steps) - int(self.adaptive_window_steps))
        is_adaptive_step = step >= adaptive_start
        use_for_adaptive = is_adaptive_step and (is_single_layer or (not self.adaptive_single_only))

        # Budget/sampling should only apply to calls that can affect associated/adaptive masks.
        if not (use_for_assoc or use_for_adaptive):
            return

        self.call_count += 1
        if self.total_updates >= self.max_calls:
            return
        if (self.call_count - 1) % self.collect_every != 0:
            return

        # [B, S, H, D] -> [B, H, S, D]
        q = q_bsad[:, :img_q_len, :, :].transpose(1, 2)
        k = k_bsad[:, :img_kv_len, :, :].transpose(1, 2)
        q_all = q_bsad.transpose(1, 2)
        total_q_len = int(q_bsad.shape[1])
        txt_q_len = max(0, total_q_len - int(img_q_len))

        if self.max_heads is None:
            head_count = min(q.shape[1], k.shape[1])
        else:
            head_count = min(self.max_heads, q.shape[1], k.shape[1])
        q = q[:, :head_count, :, :]
        k = k[:, :head_count, :, :]

        k_img = k.float()  # [B, H, K, D]
        scale = 1.0 / math.sqrt(float(k_img.shape[-1]))

        assoc_self_cpu = None
        adaptive_self_cpu = None
        object_idx = None
        object_linkage_cpu = None
        if use_for_assoc or use_for_adaptive:
            object_idx = self._full_mask_indices(
                mask_flat=self.query_token_mask_flat,
                seq_len=img_kv_len,
                device=q.device,
            )

        if use_for_assoc:
            cross_heat = None
            proposal_sets: list[torch.Tensor] = []
            if self.assoc_mode != "direct_object_1hop":
                # Stage 1: text-guided cross-attention proposal heat (T->I).
                if txt_q_len > 0:
                    txt_start = int(img_q_len)
                    txt_q = q_all[:, :head_count, txt_start : txt_start + txt_q_len, :].float()
                    if (
                        self.collector_mode == "paper_repro"
                        and self.text_object_query_mask_flat is not None
                        and self.text_effect_query_mask_flat is not None
                    ):
                        object_heat = self._cross_attention_heat_for_mask(
                            txt_q=txt_q,
                            k_img=k_img,
                            mask_flat=self.text_object_query_mask_flat,
                            txt_q_len=txt_q_len,
                            scale=scale,
                        )
                        effect_heat = self._cross_attention_heat_for_mask(
                            txt_q=txt_q,
                            k_img=k_img,
                            mask_flat=self.text_effect_query_mask_flat,
                            txt_q_len=txt_q_len,
                            scale=scale,
                        )
                        if effect_heat is not None and object_idx is not None and object_idx.numel() > 0:
                            object_linkage = self._self_response_ratio(
                                q_img=q.float(),
                                k_img=k_img,
                                key_indices=object_idx,
                                scale=scale,
                                token_shape=self.token_shape,
                                same_frame_only=True,
                            )
                            if object_linkage is not None:
                                object_linkage_cpu = object_linkage.detach().to(dtype=torch.float32, device="cpu")
                                cross_heat = torch.sqrt(
                                    effect_heat.clamp_min(0.0)
                                    * object_linkage.to(device=effect_heat.device, dtype=effect_heat.dtype).clamp_min(0.0)
                                )
                        if cross_heat is None:
                            if object_heat is not None and effect_heat is not None:
                                cross_heat = torch.sqrt(
                                    object_heat.clamp_min(0.0) * effect_heat.clamp_min(0.0)
                                )
                            else:
                                cross_heat = object_heat if object_heat is not None else effect_heat
                    else:
                        group_heats = []
                        use_group_masks = (
                            self.collector_mode != "paper_repro"
                            and (
                                self.text_object_query_mask_flat is not None
                                or self.text_effect_query_mask_flat is not None
                            )
                        )
                        mask_groups = (
                            (self.text_object_query_mask_flat, self.text_effect_query_mask_flat)
                            if use_group_masks
                            else (self.text_query_mask_flat,)
                        )
                        for mask_flat in mask_groups:
                            cross_group_heat = self._cross_attention_heat_for_mask(
                                txt_q=txt_q,
                                k_img=k_img,
                                mask_flat=mask_flat,
                                txt_q_len=txt_q_len,
                                scale=scale,
                            )
                            if cross_group_heat is not None:
                                group_heats.append(cross_group_heat)
                        if group_heats:
                            cross_heat = torch.stack(group_heats, dim=0).mean(dim=0)

                # Fallback to object-masked visual queries if text tokens are unavailable.
                if cross_heat is None:
                    query_idx = self._select_mask_indices(
                        mask_flat=self.query_token_mask_flat,
                        seq_len=img_q_len,
                        device=q.device,
                    )
                    if query_idx is not None and query_idx.numel() > 0:
                        q_sel = q.index_select(dim=2, index=query_idx)
                        q_pool = q_sel.float().mean(dim=2)  # [B, H, D]
                        scores = torch.einsum("bhd,bhkd->bhk", q_pool, k_img) * scale
                        attn = torch.softmax(scores, dim=-1)
                        cross_heat = attn.mean(dim=(0, 1))

                if cross_heat is not None:
                    raw_proposal_idx, proposal_idx = self._proposal_indices_from_cross_heat(cross_heat)
                    if raw_proposal_idx is not None and raw_proposal_idx.numel() > 0:
                        self.step_cross_raw_proposal_mask_cpu[step] = self._mask_from_indices(
                            int(img_kv_len),
                            raw_proposal_idx,
                        )
                    if proposal_idx is not None and proposal_idx.numel() > 0:
                        proposal_sets.append(proposal_idx)
                        self.step_cross_proposal_mask_cpu[step] = self._mask_from_indices(
                            int(img_kv_len),
                            proposal_idx,
                        )

            if self.assoc_mode in {"direct_object_1hop", "text_or_two_hop_plus_1hop"}:
                proposal_idx = self._full_mask_indices(
                    mask_flat=self.query_token_mask_flat,
                    seq_len=img_kv_len,
                    device=q.device,
                )
                if proposal_idx is not None and proposal_idx.numel() > 0:
                    proposal_sets.append(proposal_idx)
                    self.step_direct_object_proposal_mask_cpu[step] = self._mask_from_indices(
                        int(img_kv_len),
                        proposal_idx,
                    )

            if proposal_sets:
                assoc_responses = []
                for proposal_idx in proposal_sets:
                    assoc_self = self._self_response_ratio(
                        q_img=q.float(),
                        k_img=k_img,
                        key_indices=proposal_idx,
                        scale=scale,
                        token_shape=self.token_shape,
                        same_frame_only=(self.collector_mode == "paper_repro"),
                    )
                    if assoc_self is not None:
                        assoc_responses.append(assoc_self.detach().to(dtype=torch.float32, device="cpu"))

                if assoc_responses:
                    assoc_self_cpu = torch.stack(assoc_responses, dim=0).amax(dim=0)
                    self.assoc_self_score_sum_cpu = self._accumulate(
                        self.assoc_self_score_sum_cpu, assoc_self_cpu
                    )
                    self._record_step_tensor(
                        target=self.step_assoc_self_score_sum_cpu,
                        step=step,
                        value=assoc_self_cpu,
                    )
                    self.step_assoc_update_count[step] = int(self.step_assoc_update_count.get(step, 0)) + 1
                    if cross_heat is not None:
                        cross_heat_cpu = cross_heat.detach().to(dtype=torch.float32, device="cpu")
                        self.assoc_cross_score_sum_cpu = self._accumulate(
                            self.assoc_cross_score_sum_cpu, cross_heat_cpu
                        )
                        self.cross_score_sum_cpu = self._accumulate(self.cross_score_sum_cpu, cross_heat_cpu)
                        self._record_step_tensor(
                            target=self.step_cross_score_sum_cpu,
                            step=step,
                            value=cross_heat_cpu,
                        )
                        self.step_cross_update_count[step] = int(self.step_cross_update_count.get(step, 0)) + 1
                    self.assoc_updates += 1

        if use_for_adaptive:
            if object_linkage_cpu is not None:
                adaptive_self_cpu = object_linkage_cpu
            else:
                adaptive_self = self._self_response_ratio(
                    q_img=q.float(),
                    k_img=k_img,
                    key_indices=object_idx,
                    scale=scale,
                    token_shape=self.token_shape,
                    same_frame_only=(self.collector_mode == "paper_repro"),
                )
                if adaptive_self is not None:
                    adaptive_self_cpu = adaptive_self.detach().to(dtype=torch.float32, device="cpu")
            if adaptive_self_cpu is not None:
                self.self_score_sum_cpu = self._accumulate(self.self_score_sum_cpu, adaptive_self_cpu)
                if diffusion_step is not None:
                    prev = self.step_self_score_sum_cpu.get(step)
                    self.step_self_score_sum_cpu[step] = self._accumulate(prev, adaptive_self_cpu)
                    self.step_update_count[step] = int(self.step_update_count.get(step, 0)) + 1

        if assoc_self_cpu is not None or adaptive_self_cpu is not None:
            self.total_updates += 1

    @torch.no_grad()
    def build_associated_token_mask(self, core_token_mask: torch.Tensor) -> torch.Tensor:
        if self.total_updates == 0:
            return core_token_mask

        core_bool = core_token_mask.detach().to(dtype=torch.bool)
        flat_core_cpu = core_bool.flatten().to(device="cpu")
        total_tokens = flat_core_cpu.numel()

        if self.assoc_updates <= 0 or self.assoc_self_score_sum_cpu is None:
            return core_token_mask

        scores = self.assoc_self_score_sum_cpu / float(max(1, self.assoc_updates))

        if scores.numel() < total_tokens:
            padded = torch.zeros(total_tokens, dtype=scores.dtype)
            padded[: scores.numel()] = scores
            scores = padded
        else:
            scores = scores[:total_tokens]

        noncore = ~flat_core_cpu
        noncore_count = int(noncore.sum().item())
        if noncore_count <= 0:
            return core_token_mask

        noncore_scores = scores[noncore]
        if noncore_scores.numel() == 0:
            return core_token_mask

        if self.collector_mode == "paper_repro":
            fused_scores = scores.clone()
            score_fusion_mode = "self_only"
            if self.assoc_cross_score_sum_cpu is not None:
                cross_scores = self.assoc_cross_score_sum_cpu / float(max(1, self.assoc_updates))
                if cross_scores.numel() < total_tokens:
                    padded = torch.zeros(total_tokens, dtype=cross_scores.dtype)
                    padded[: cross_scores.numel()] = cross_scores
                    cross_scores = padded
                else:
                    cross_scores = cross_scores[:total_tokens]
                fused_scores = scores * self._normalize_scores_per_frame(cross_scores)
                score_fusion_mode = "self_weighted_by_cross"
            candidate, threshold, frame_thresholds = self._per_frame_noncore_candidate_mask(
                scores=fused_scores,
                core_token_mask=core_bool,
            )
            candidate_5d = candidate.view(core_bool.shape).to(device=core_token_mask.device)
            assoc = candidate_5d | core_bool
            if self.spatial_smooth_radius > 0:
                r = self.spatial_smooth_radius
                assoc = F.max_pool3d(
                    assoc.float(),
                    kernel_size=(1, 2 * r + 1, 2 * r + 1),
                    stride=1,
                    padding=(0, r, r),
                ).to(dtype=torch.bool)
                assoc = assoc | core_bool
            self.last_associated_effect_diagnostics = self._build_associated_effect_diagnostics(
                core_token_mask=core_bool,
                intermediate_candidate=candidate_5d.to(dtype=torch.bool),
                associated_token_mask=assoc.to(dtype=torch.bool),
                raw_otsu_candidate=candidate_5d.to(dtype=torch.bool),
                support_augmented_candidate=candidate_5d.to(dtype=torch.bool),
                budget_candidate=candidate_5d.to(dtype=torch.bool),
                final_scores=fused_scores,
                threshold=threshold,
                extra_budget=0,
                pre_budget_candidate_count=int((candidate & noncore).sum().item()),
                post_budget_candidate_count=int((candidate & noncore).sum().item()),
                budget_trim_applied=False,
                budget_floor_fill_applied=False,
                support_counts=None,
                support_required=0,
                support_candidate=torch.zeros_like(core_bool, dtype=torch.bool),
                step_support_thresholds=[],
                frame_thresholds=frame_thresholds,
                score_fusion_mode=score_fusion_mode,
            )
            return assoc.to(dtype=core_token_mask.dtype)

        candidate, threshold = self._noncore_candidate_mask(scores=scores, noncore=noncore)
        raw_candidate = candidate.clone()
        strong_support_mask = torch.zeros_like(flat_core_cpu)
        proposal_keep_mask = torch.zeros_like(flat_core_cpu)
        support_counts = None
        step_support_thresholds: list[dict[str, float | int]] = []
        support_required = 0
        ranking_scores = scores.clone()
        if self.collector_mode == "paper_repro" and self.step_assoc_self_score_sum_cpu:
            if self.step_cross_proposal_mask_cpu:
                proposal_union = torch.zeros(total_tokens, dtype=torch.bool)
                for proposal_mask in self.step_cross_proposal_mask_cpu.values():
                    if proposal_mask is None:
                        continue
                    proposal_flat = proposal_mask.flatten().to(dtype=torch.bool, device="cpu")
                    if proposal_flat.numel() < total_tokens:
                        padded = torch.zeros(total_tokens, dtype=torch.bool)
                        padded[: proposal_flat.numel()] = proposal_flat
                        proposal_flat = padded
                    else:
                        proposal_flat = proposal_flat[:total_tokens]
                    proposal_union |= proposal_flat

                if bool(proposal_union.any()):
                    proposal_union_5d = proposal_union.view(core_bool.shape).to(device=core_bool.device)
                    proposal_union_5d = F.max_pool3d(
                        proposal_union_5d.float(),
                        kernel_size=(1, 3, 3),
                        stride=1,
                        padding=(0, 1, 1),
                    ).to(dtype=torch.bool)
                    proposal_union = proposal_union_5d.flatten().to(device=flat_core_cpu.device)
                    proposal_gate = noncore & proposal_union & (scores >= float(threshold) * 0.70)
                    if bool(proposal_gate.any()):
                        candidate |= proposal_gate
                        proposal_keep_mask = proposal_gate.clone()
                        ranking_scores = ranking_scores + proposal_keep_mask.to(dtype=ranking_scores.dtype) * 0.15

            support_counts, step_support_thresholds = self._build_step_support_counts(
                noncore=noncore,
                total_tokens=total_tokens,
            )
            if int(support_counts.max().item()) > 0:
                support_required = 2 if len(step_support_thresholds) >= 2 else 1
                strong_support_mask = support_counts >= int(support_required)
                support_anchor = (candidate | flat_core_cpu).view(core_bool.shape)
                support_envelope = F.max_pool3d(
                    support_anchor.float(),
                    kernel_size=(1, 5, 5),
                    stride=1,
                    padding=(0, 2, 2),
                ).to(dtype=torch.bool).flatten().to(device=flat_core_cpu.device)
                support_gate = strong_support_mask & noncore & support_envelope & (scores >= float(threshold) * 0.85)
                candidate |= support_gate
                support_norm = support_counts.to(dtype=torch.float32) / float(max(1, len(step_support_thresholds)))
                ranking_scores = scores + 0.10 * support_norm

        support_candidate = candidate.clone()
        extra_budget = int(max(self.min_extra_tokens, int(total_tokens * self.max_extra_ratio)))
        extra_budget = min(extra_budget, noncore_count)
        cand_idx = torch.nonzero(candidate & noncore, as_tuple=False).flatten()
        pre_budget_candidate_count = int(cand_idx.numel())
        budget_trim_applied = False
        budget_floor_fill_applied = False
        if extra_budget > 0 and cand_idx.numel() > extra_budget:
            preserve_idx = torch.nonzero((proposal_keep_mask | strong_support_mask) & candidate & noncore, as_tuple=False).flatten()
            if preserve_idx.numel() >= extra_budget:
                preserve_scores = ranking_scores[preserve_idx]
                keep = preserve_idx[torch.topk(preserve_scores, k=extra_budget).indices]
            else:
                remaining_idx = cand_idx
                if preserve_idx.numel() > 0:
                    preserve_mask = torch.zeros_like(candidate)
                    preserve_mask[preserve_idx] = True
                    remaining_idx = cand_idx[~preserve_mask[cand_idx]]
                fill_budget = max(0, extra_budget - int(preserve_idx.numel()))
                if fill_budget > 0 and remaining_idx.numel() > 0:
                    fill_scores = ranking_scores[remaining_idx]
                    fill_keep = remaining_idx[torch.topk(fill_scores, k=min(fill_budget, int(remaining_idx.numel()))).indices]
                    keep = torch.unique(torch.cat([preserve_idx, fill_keep], dim=0), sorted=False)
                else:
                    keep = preserve_idx
            candidate.zero_()
            candidate[keep] = True
            budget_trim_applied = True
        elif extra_budget > 0 and cand_idx.numel() < min(self.min_extra_tokens, noncore_count):
            need = min(self.min_extra_tokens, noncore_count)
            noncore_idx = torch.nonzero(noncore, as_tuple=False).flatten()
            keep = noncore_idx[torch.topk(scores[noncore_idx], k=need).indices]
            candidate[keep] = True
            budget_floor_fill_applied = True

        post_budget_candidate_count = int((candidate & noncore).sum().item())
        budget_candidate = candidate.clone()

        candidate_5d = candidate.view(core_bool.shape).to(device=core_token_mask.device)
        if self.locality_radius_tokens > 0:
            r_loc = self.locality_radius_tokens
            local_window = F.max_pool3d(
                core_bool.float(),
                kernel_size=(1, 2 * r_loc + 1, 2 * r_loc + 1),
                stride=1,
                padding=(0, r_loc, r_loc),
            ).to(dtype=torch.bool)
            candidate_5d = candidate_5d & local_window

        assoc = candidate_5d | core_bool

        if self.spatial_smooth_radius > 0:
            r = self.spatial_smooth_radius
            assoc = F.max_pool3d(
                assoc.float(),
                kernel_size=(1, 2 * r + 1, 2 * r + 1),
                stride=1,
                padding=(0, r, r),
            ).to(dtype=torch.bool)

        assoc = assoc | core_bool
        self.last_associated_effect_diagnostics = self._build_associated_effect_diagnostics(
            core_token_mask=core_bool,
            intermediate_candidate=candidate_5d.to(dtype=torch.bool),
            associated_token_mask=assoc.to(dtype=torch.bool),
            raw_otsu_candidate=raw_candidate.view(core_bool.shape).to(dtype=torch.bool, device=core_bool.device),
            support_augmented_candidate=support_candidate.view(core_bool.shape).to(dtype=torch.bool, device=core_bool.device),
            budget_candidate=budget_candidate.view(core_bool.shape).to(dtype=torch.bool, device=core_bool.device),
            final_scores=scores,
            threshold=threshold,
            extra_budget=extra_budget,
            pre_budget_candidate_count=pre_budget_candidate_count,
            post_budget_candidate_count=post_budget_candidate_count,
            budget_trim_applied=budget_trim_applied,
            budget_floor_fill_applied=budget_floor_fill_applied,
            support_counts=support_counts,
            support_required=support_required,
            support_candidate=strong_support_mask.view(core_bool.shape).to(dtype=torch.bool, device=core_bool.device),
            step_support_thresholds=step_support_thresholds,
        )
        return assoc.to(dtype=core_token_mask.dtype)

    @torch.no_grad()
    def build_proposal_envelope_mask(
        self,
        *,
        reference_mask: torch.Tensor,
        dilate_radius_tokens: int = 0,
    ) -> torch.Tensor | None:
        flat_ref = reference_mask.detach().flatten().to(dtype=torch.bool, device="cpu")
        total_tokens = int(flat_ref.numel())
        if total_tokens <= 0:
            return None

        proposal_union = torch.zeros(total_tokens, dtype=torch.bool)
        found_any = False
        source_masks = (
            self.step_cross_proposal_mask_cpu
            if self.step_cross_proposal_mask_cpu
            else self.step_cross_raw_proposal_mask_cpu
        )
        for proposal_mask in source_masks.values():
            if proposal_mask is None:
                continue
            proposal_flat = proposal_mask.flatten().to(dtype=torch.bool, device="cpu")
            if proposal_flat.numel() < total_tokens:
                padded = torch.zeros(total_tokens, dtype=torch.bool)
                padded[: proposal_flat.numel()] = proposal_flat
                proposal_flat = padded
            else:
                proposal_flat = proposal_flat[:total_tokens]
            proposal_union |= proposal_flat
            found_any = True

        if (not found_any) or (not bool(proposal_union.any())):
            return None

        proposal_5d = proposal_union.view(reference_mask.shape).to(device=reference_mask.device)
        radius = max(0, int(dilate_radius_tokens))
        if radius > 0:
            proposal_5d = F.max_pool3d(
                proposal_5d.float(),
                kernel_size=(1, 2 * radius + 1, 2 * radius + 1),
                stride=1,
                padding=(0, radius, radius),
            ).to(dtype=torch.bool)
        return proposal_5d.to(dtype=reference_mask.dtype)

    def _build_associated_effect_diagnostics(
        self,
        *,
        core_token_mask: torch.Tensor,
        intermediate_candidate: torch.Tensor,
        associated_token_mask: torch.Tensor,
        final_scores: torch.Tensor,
        threshold: float,
        extra_budget: int,
        pre_budget_candidate_count: int,
        post_budget_candidate_count: int,
        budget_trim_applied: bool,
        budget_floor_fill_applied: bool,
        support_counts: torch.Tensor | None,
        support_required: int,
        support_candidate: torch.Tensor,
        step_support_thresholds: list[dict[str, float | int]],
        raw_otsu_candidate: torch.Tensor | None = None,
        support_augmented_candidate: torch.Tensor | None = None,
        budget_candidate: torch.Tensor | None = None,
        frame_thresholds: list[dict[str, float | int]] | None = None,
        score_fusion_mode: str = "self_only",
    ) -> dict[str, object]:
        token_shape = core_token_mask.shape[-3:]
        step_ids = sorted(set(self.step_cross_score_sum_cpu.keys()) | set(self.step_assoc_self_score_sum_cpu.keys()))
        proposal_steps = []
        for step in step_ids:
            cross_scores = self.step_cross_score_sum_cpu.get(step)
            cross_count = max(1, int(self.step_cross_update_count.get(step, 1)))
            assoc_scores = self.step_assoc_self_score_sum_cpu.get(step)
            assoc_count = max(1, int(self.step_assoc_update_count.get(step, 1)))
            proposal_steps.append(
                {
                    "step": int(step),
                    "cross_attention_heatmap": self._summarize_heatmap(
                        None if cross_scores is None else cross_scores / float(cross_count),
                        token_shape=token_shape,
                        grid_size=self.diagnostic_grid_size,
                    ),
                    "cross_attention_raw_otsu_proposal_mask": self._summarize_binary_mask(
                        self.step_cross_raw_proposal_mask_cpu.get(step),
                        token_shape=token_shape,
                        grid_size=self.diagnostic_grid_size,
                    ),
                    "cross_attention_proposal_mask": self._summarize_binary_mask(
                        self.step_cross_proposal_mask_cpu.get(step),
                        token_shape=token_shape,
                        grid_size=self.diagnostic_grid_size,
                    ),
                    "direct_object_proposal_mask": self._summarize_binary_mask(
                        self.step_direct_object_proposal_mask_cpu.get(step),
                        token_shape=token_shape,
                        grid_size=self.diagnostic_grid_size,
                    ),
                    "self_attention_propagation_map": self._summarize_heatmap(
                        None if assoc_scores is None else assoc_scores / float(assoc_count),
                        token_shape=token_shape,
                        grid_size=self.diagnostic_grid_size,
                    ),
                }
            )

        return {
            "collector_mode": str(self.collector_mode),
            "proposal_grouping_mode": self._proposal_grouping_mode(),
            "assoc_mode": str(self.assoc_mode),
            "score_fusion_mode": str(score_fusion_mode),
            "final_mask_threshold_scale": round(float(self.final_mask_threshold_scale), 6),
            "final_mask_threshold": round(float(threshold), 6),
            "frame_thresholds": frame_thresholds or [],
            "extra_budget": int(extra_budget),
            "pre_budget_candidate_count": int(pre_budget_candidate_count),
            "post_budget_candidate_count": int(post_budget_candidate_count),
            "budget_trim_applied": bool(budget_trim_applied),
            "budget_floor_fill_applied": bool(budget_floor_fill_applied),
            "support_required_steps": int(support_required),
            "step_support_thresholds": step_support_thresholds,
            "multi_step_support_counts": self._summarize_support_counts(
                support_counts,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "cross_attention_steps": proposal_steps,
            "intermediate_effect_mask": self._summarize_binary_mask(
                intermediate_candidate,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "intermediate_effect_mask_exact_tokens": self._summarize_exact_binary_mask(
                intermediate_candidate,
                token_shape=token_shape,
            ),
            "mae_raw_otsu_mask": self._summarize_binary_mask(
                raw_otsu_candidate,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "mae_raw_otsu_mask_exact_tokens": self._summarize_exact_binary_mask(
                raw_otsu_candidate,
                token_shape=token_shape,
            ),
            "mae_after_support_mask": self._summarize_binary_mask(
                support_augmented_candidate,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "mae_after_support_mask_exact_tokens": self._summarize_exact_binary_mask(
                support_augmented_candidate,
                token_shape=token_shape,
            ),
            "mae_after_budget_mask": self._summarize_binary_mask(
                budget_candidate,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "mae_after_budget_mask_exact_tokens": self._summarize_exact_binary_mask(
                budget_candidate,
                token_shape=token_shape,
            ),
            "multi_step_support_mask": self._summarize_binary_mask(
                support_candidate,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "intermediate_effect_heatmap": self._summarize_heatmap(
                final_scores,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "intermediate_effect_score_token_tables": self._summarize_score_token_tables(
                final_scores,
                core_token_mask=core_token_mask,
                token_shape=token_shape,
                threshold=threshold,
                frame_thresholds=frame_thresholds,
            ),
            "final_fused_foreground_token_mask": self._summarize_binary_mask(
                associated_token_mask,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "final_fused_foreground_token_mask_exact_tokens": self._summarize_exact_binary_mask(
                associated_token_mask,
                token_shape=token_shape,
            ),
            "core_token_mask": self._summarize_binary_mask(
                core_token_mask,
                token_shape=token_shape,
                grid_size=self.diagnostic_grid_size,
            ),
            "core_token_mask_exact_tokens": self._summarize_exact_binary_mask(
                core_token_mask,
                token_shape=token_shape,
            ),
        }

    @torch.no_grad()
    def build_adaptive_token_masks(
        self,
        *,
        core_token_mask: torch.Tensor,
        num_steps: int,
        min_quantile: float = 0.94,
        active_steps: int | None = None,
        mirror_step_index: bool = True,
        fallback_to_core_after_window: bool = True,
    ) -> list[torch.Tensor]:
        """
        Builds a per-step adaptive token mask list from step-indexed self-attention
        response statistics collected during inversion.
        """
        self.last_adaptive_mask_diagnostics = []
        steps = max(1, int(num_steps))
        active = steps if active_steps is None else max(1, min(steps, int(active_steps)))
        core_bool = core_token_mask.detach().to(dtype=torch.bool)
        flat_core_cpu = core_bool.flatten().to(device="cpu")
        total_tokens = int(flat_core_cpu.numel())
        noncore = ~flat_core_cpu
        noncore_count = int(noncore.sum().item())
        if noncore_count <= 0:
            return [core_token_mask.clone() for _ in range(steps)]

        global_scores_cpu = self.self_score_sum_cpu
        if global_scores_cpu is None:
            global_scores_cpu = torch.zeros(total_tokens, dtype=torch.float32)

        if global_scores_cpu.numel() < total_tokens:
            padded = torch.zeros(total_tokens, dtype=global_scores_cpu.dtype)
            padded[: global_scores_cpu.numel()] = global_scores_cpu
            global_scores_cpu = padded
        else:
            global_scores_cpu = global_scores_cpu[:total_tokens]

        if self.collector_mode == "paper_repro":
            masks: list[torch.Tensor] = []
            adaptive_diags: list[dict[str, object]] = []
            for step_idx in range(steps):
                if fallback_to_core_after_window and step_idx >= active:
                    adaptive_diags.append(
                        {
                            "step_index": int(step_idx),
                            "active": False,
                            "fallback_to_core_only": True,
                            "source_step": None,
                            "resolved_source_step": None,
                            "adaptive_mask_threshold_scale": round(float(self.adaptive_mask_threshold_scale), 6),
                            "self_response_heatmap": None,
                            "thresholded_candidate_mask": None,
                            "adaptive_token_mask": self._summarize_binary_mask(
                                core_token_mask,
                                token_shape=core_bool.shape[-3:],
                                grid_size=self.diagnostic_grid_size,
                            ),
                        }
                    )
                    masks.append(core_token_mask.clone())
                    continue

                source_step = (steps - 1 - step_idx) if mirror_step_index else step_idx
                chosen_step = None
                if source_step in self.step_self_score_sum_cpu:
                    chosen_step = int(source_step)
                elif self.step_self_score_sum_cpu:
                    chosen_step = int(
                        min(self.step_self_score_sum_cpu.keys(), key=lambda s: abs(int(s) - int(source_step)))
                    )

                if chosen_step is not None:
                    score_sum = self.step_self_score_sum_cpu[chosen_step]
                    score_count = max(1, int(self.step_update_count.get(chosen_step, 1)))
                    scores = (score_sum / float(score_count)).clone()
                    if scores.numel() < total_tokens:
                        padded = torch.zeros(total_tokens, dtype=scores.dtype)
                        padded[: scores.numel()] = scores
                        scores = padded
                    else:
                        scores = scores[:total_tokens]
                else:
                    scores = global_scores_cpu.clone()

                noncore_scores = scores[noncore]
                if noncore_scores.numel() == 0:
                    adaptive_diags.append(
                        {
                            "step_index": int(step_idx),
                            "active": True,
                            "fallback_to_core_only": True,
                            "source_step": int(source_step),
                            "resolved_source_step": int(chosen_step) if chosen_step is not None else None,
                            "adaptive_mask_threshold_scale": round(float(self.adaptive_mask_threshold_scale), 6),
                            "self_response_heatmap": self._summarize_heatmap(
                                scores,
                                token_shape=core_bool.shape[-3:],
                                grid_size=self.diagnostic_grid_size,
                            ),
                            "thresholded_candidate_mask": None,
                            "adaptive_token_mask": self._summarize_binary_mask(
                                core_token_mask,
                                token_shape=core_bool.shape[-3:],
                                grid_size=self.diagnostic_grid_size,
                            ),
                        }
                    )
                    masks.append(core_token_mask.clone())
                    continue

                threshold = self._otsu_threshold(noncore_scores) * float(self.adaptive_mask_threshold_scale)
                candidate = torch.zeros(total_tokens, dtype=torch.bool)
                candidate[noncore] = noncore_scores >= float(threshold)
                candidate_5d = candidate.view(core_bool.shape).to(device=core_token_mask.device)
                assoc = candidate_5d | core_bool
                assoc = assoc | core_bool
                assoc_mask = assoc.to(dtype=core_token_mask.dtype)
                masks.append(assoc_mask)
                adaptive_diags.append(
                    {
                        "step_index": int(step_idx),
                        "active": True,
                        "fallback_to_core_only": False,
                        "source_step": int(source_step),
                        "resolved_source_step": int(chosen_step) if chosen_step is not None else None,
                        "adaptive_mask_threshold_scale": round(float(self.adaptive_mask_threshold_scale), 6),
                        "otsu_threshold": round(float(threshold), 6),
                        "self_response_heatmap": self._summarize_heatmap(
                            scores,
                            token_shape=core_bool.shape[-3:],
                            grid_size=self.diagnostic_grid_size,
                        ),
                        "thresholded_candidate_mask": self._summarize_binary_mask(
                            candidate_5d.to(dtype=torch.bool),
                            token_shape=core_bool.shape[-3:],
                            grid_size=self.diagnostic_grid_size,
                        ),
                        "adaptive_token_mask": self._summarize_binary_mask(
                            assoc_mask,
                            token_shape=core_bool.shape[-3:],
                            grid_size=self.diagnostic_grid_size,
                        ),
                    }
                )

            self.last_adaptive_mask_diagnostics = adaptive_diags
            return masks

        q_hi = float(self.adaptive_quantile)
        q_lo = float(max(0.0, min(q_hi, min_quantile)))
        masks: list[torch.Tensor] = []
        for step_idx in range(steps):
            if fallback_to_core_after_window and step_idx >= active:
                masks.append(core_token_mask.clone())
                continue

            source_step = (steps - 1 - step_idx) if mirror_step_index else step_idx
            chosen_step = None
            if source_step in self.step_self_score_sum_cpu:
                chosen_step = int(source_step)
            elif self.step_self_score_sum_cpu:
                chosen_step = int(min(self.step_self_score_sum_cpu.keys(), key=lambda s: abs(int(s) - int(source_step))))

            if chosen_step is not None:
                score_sum = self.step_self_score_sum_cpu[chosen_step]
                score_count = max(1, int(self.step_update_count.get(chosen_step, 1)))
                scores = (score_sum / float(score_count)).clone()
                if scores.numel() < total_tokens:
                    padded = torch.zeros(total_tokens, dtype=scores.dtype)
                    padded[: scores.numel()] = scores
                    scores = padded
                else:
                    scores = scores[:total_tokens]
            else:
                scores = global_scores_cpu.clone()

            prog = float(min(step_idx, active - 1)) / float(max(1, active - 1))
            step_quantile = q_hi - (q_hi - q_lo) * prog
            noncore_scores = scores[noncore]
            if noncore_scores.numel() == 0:
                masks.append(core_token_mask.clone())
                continue
            threshold = torch.quantile(noncore_scores, step_quantile)

            candidate = torch.zeros(total_tokens, dtype=torch.bool)
            candidate[noncore] = noncore_scores >= threshold

            base_budget = int(
                max(self.adaptive_min_extra_tokens, int(total_tokens * self.adaptive_max_extra_ratio))
            )
            budget = int(base_budget * (1.0 + 0.5 * prog))
            budget = min(max(1, budget), noncore_count)

            cand_idx = torch.nonzero(candidate & noncore, as_tuple=False).flatten()
            if cand_idx.numel() > budget:
                keep = cand_idx[torch.topk(scores[cand_idx], k=budget).indices]
                candidate.zero_()
                candidate[keep] = True
            elif cand_idx.numel() < min(self.adaptive_min_extra_tokens, noncore_count):
                need = min(self.adaptive_min_extra_tokens, noncore_count)
                noncore_idx = torch.nonzero(noncore, as_tuple=False).flatten()
                keep = noncore_idx[torch.topk(scores[noncore_idx], k=need).indices]
                candidate[keep] = True

            candidate_5d = candidate.view(core_bool.shape).to(device=core_token_mask.device)
            if self.adaptive_locality_radius_tokens > 0:
                r_loc = self.adaptive_locality_radius_tokens
                local_window = F.max_pool3d(
                    core_bool.float(),
                    kernel_size=(1, 2 * r_loc + 1, 2 * r_loc + 1),
                    stride=1,
                    padding=(0, r_loc, r_loc),
                ).to(dtype=torch.bool)
                candidate_5d = candidate_5d & local_window

            assoc = candidate_5d | core_bool
            if self.adaptive_spatial_smooth_radius > 0:
                r = self.adaptive_spatial_smooth_radius
                assoc = F.max_pool3d(
                    assoc.float(),
                    kernel_size=(1, 2 * r + 1, 2 * r + 1),
                    stride=1,
                    padding=(0, r, r),
                ).to(dtype=torch.bool)
            assoc = assoc | core_bool
            masks.append(assoc.to(dtype=core_token_mask.dtype))

        return masks

    def get_stats(self) -> dict[str, object]:
        return {
            "collector_mode": str(self.collector_mode),
            "proposal_grouping_mode": self._proposal_grouping_mode(),
            "call_count": int(self.call_count),
            "total_updates": int(self.total_updates),
            "assoc_updates": int(self.assoc_updates),
            "proposal_step_ids": [int(s) for s in self.proposal_step_ids],
            "adaptive_window_steps": int(self.adaptive_window_steps),
            "adaptive_single_only": bool(self.adaptive_single_only),
            "assoc_mode": str(self.assoc_mode),
            "adaptive_mask_threshold_scale": round(float(self.adaptive_mask_threshold_scale), 6),
            "collected_step_count": int(len(self.step_update_count)),
            "collected_steps": [int(s) for s in sorted(self.step_update_count.keys())],
            "collected_assoc_steps": [int(s) for s in sorted(self.step_assoc_update_count.keys())],
            "collected_cross_steps": [int(s) for s in sorted(self.step_cross_update_count.keys())],
            "query_token_count": int(self.query_token_count),
            "text_query_token_count": int(self.text_query_token_count),
            "text_object_query_token_count": int(self.text_object_query_token_count),
            "text_effect_query_token_count": int(self.text_effect_query_token_count),
            "max_heads": None if self.max_heads is None else int(self.max_heads),
            "max_query_tokens": None if self.max_query_tokens is None else int(self.max_query_tokens),
        }

    def get_visual_diagnostics(self) -> dict[str, object]:
        out = dict(self.last_associated_effect_diagnostics)
        out["adaptive_mask_steps"] = list(self.last_adaptive_mask_diagnostics)
        return out
