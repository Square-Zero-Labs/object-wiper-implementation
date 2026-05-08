import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

import modal
from quality_metrics import compute_quality_from_frames, load_mask_frames, read_video_frames_bgr

APP_NAME = "object-wiper-hunyuan"
DEFAULT_INPUT_VIDEO = "test-materials/penguin_1_1.mp4"
DEFAULT_OUTPUT_DIR = Path("outputs")
RUNNER_TIMEOUT_MINUTES = int(os.getenv("OBJECT_WIPER_RUNNER_TIMEOUT_MINUTES", "60"))

HUNYUAN_REPO_ID = "tencent/HunyuanVideo"
HUNYUAN_DIT_WEIGHT = "hunyuan-video-t2v-720p/transformers/mp_rank_00_model_states.pt"
HUNYUAN_VAE_DIR = "hunyuan-video-t2v-720p/vae"
LLM_REPO_ID = "xtuner/llava-llama-3-8b-v1_1-transformers"
CLIP_REPO_ID = "openai/clip-vit-large-patch14"
SAM2_MODEL_ID = "facebook/sam2-hiera-small"
SAM2_REPO_PACKAGE = "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"
HUNYUAN_INFER_STEPS = 25
OBJECT_WIPER_CONFIG: dict[str, Any] = {
    "inversion_cfg": 1.0,
    "denoise_cfg": 5.0,
    "flow_shift": 7.0,
    "associated_effect_step_ids": (6, 7, 10),
    "use_associated_effect_mask": True,
    "associated_effect_collect_every": 1,
    "associated_effect_max_calls": 1200,
    "associated_effect_max_heads": 0,
    "associated_effect_query_tokens": 0,
    "associated_effect_quantile": 0.985,
    "associated_effect_min_extra_tokens": 16,
    "associated_effect_max_extra_ratio": 0.06,
    "associated_effect_locality_radius_tokens": 0,
    "associated_effect_spatial_smooth_radius": 0,
    "associated_effect_dilate_latent": 1,
    "associated_effect_assoc_mode": "text_or_two_hop",
    "associated_effect_final_threshold_scale": 1.0,
    "restrict_attention_to_core_mask": False,
    "use_direct_attention_scaling": True,
    "inversion_attention_scale_steps": 10,
    "denoise_attention_scale_steps": 10,
    "attention_scale_c": 0.8,
    "attention_scale_b": 1.2,
    "attention_scale_exclude_text_queries": True,
    "use_latent_copyback": False,
    "use_value_feature_copy": True,
    "value_copy_num_layers": 20,
    "value_copy_num_steps": 15,
    "value_copy_blend": 1.0,
    "value_copy_mask_mode": "per_step",
    "value_copy_step_tolerance": 1,
    "value_copy_store_device": "cpu",
    "adaptive_mask_num_steps": 15,
    "adaptive_mask_quantile": 0.985,
    "adaptive_mask_threshold_scale": 1.0,
    "adaptive_mask_min_extra_tokens": 8,
    "adaptive_mask_max_extra_ratio": 0.01,
    "adaptive_mask_locality_radius_tokens": 0,
    "adaptive_mask_spatial_smooth_radius": 0,
    "adaptive_post_connect_to_core": False,
    "adaptive_gate_to_proposal_envelope": False,
    "adaptive_proposal_dilate_tokens": 1,
    "use_union_reinit_mask": True,
    "reinit_random_noise_ratio": 1.0,
    "latent_mask_feather_radius": 0,
    "apply_final_source_blend": False,
    "apply_final_pixel_source_composite": False,
    "final_pixel_component_cleanup_enabled": False,
    "final_pixel_temporal_collapse_enabled": False,
    "copyback_use_per_step_edit_masks": False,
    "preserve_full_edit_region_on_restore": False,
    "copyback_keep_mask_hard": False,
    "value_copy_blend_late_after_step": -1,
    "value_copy_blend_late_local_after_step": -1,
    "value_copy_exclude_ae_only_after_step": -1,
    "core_reinit_ratio": None,
    "ae_reinit_ratio": None,
    "core_context_blend": 0.0,
}


OUTPUT_VOLUME_NAME = "object-wiper-hunyuan-outputs"
MODEL_VOLUME_NAME = "object-wiper-hunyuan-model"
OUTPUTS_PATH = Path("/outputs")
MODEL_PATH = Path("/models")

MINUTES = 60

image = (
    modal.Image.from_registry(
        "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime",
        add_python="3.10",
    )
    .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
    .add_local_file("quality_metrics.py", "/root/quality_metrics.py", copy=True)
    .add_local_dir("hunyuan-video", "/root/hunyuan-video", copy=True)
    .env(
        {
            "PYTHONPATH": "/root/hunyuan-video",
            "HF_HOME": str(MODEL_PATH),
            "MODEL_BASE": str(MODEL_PATH / "ckpts"),
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "SAM2_BUILD_CUDA": "0",
            "SAM2_BUILD_ALLOW_ERRORS": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
        }
    )
    .uv_pip_install(
        "accelerate==1.1.1",
        "diffusers==0.31.0",
        "einops==0.7.0",
        "huggingface-hub==0.36.0",
        "hydra-core>=1.3.2",
        "iopath>=0.1.10",
        "loguru==0.7.2",
        "matplotlib==3.10.0",
        "numpy==1.24.4",
        "opencv-python-headless==4.10.0.84",
        "pillow==11.1.0",
        "safetensors==0.4.3",
        "tqdm==4.66.2",
        "transformers==4.46.3",
        SAM2_REPO_PACKAGE,
    )
    .run_commands(
        "pip install "
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
        "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    )
)

app = modal.App(APP_NAME, secrets=[modal.Secret.from_name("HF_TOKEN")])
outputs = modal.Volume.from_name(OUTPUT_VOLUME_NAME, create_if_missing=True)
model = modal.Volume.from_name(MODEL_VOLUME_NAME, create_if_missing=True)


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")
    return (cleaned or "job")[:120]


def _now_slug() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _get_hf_token() -> str | None:
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    env_path = Path(".env")
    if not env_path.exists():
        return None
    for line in env_path.read_text().splitlines():
        if "=" not in line or line.strip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        if key.strip() == "HF_TOKEN":
            return value.strip().strip('"').strip("'")
    return None


def _parse_points_json(raw: str) -> list[dict[str, int]]:
    parsed: Any = json.loads(raw)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("points file must contain a non-empty JSON list")
    points: list[dict[str, int]] = []
    for idx, item in enumerate(parsed):
        if not isinstance(item, dict):
            raise ValueError(f"Point index {idx} must be an object with x/y")
        if "x" not in item or "y" not in item:
            raise ValueError(f"Point index {idx} missing x or y")
        points.append({"x": int(item["x"]), "y": int(item["y"])})
    return points


def _load_points_file(points_file: str) -> list[dict[str, int]]:
    if not points_file:
        raise ValueError("Missing points file. Use --points-file points-files/<name>.json.")
    path = Path(points_file)
    if not path.exists():
        raise ValueError(f"Points file not found: {path}")
    return _parse_points_json(path.read_text())


def _parse_query_terms(raw: str) -> list[str]:
    if not raw:
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        normalized = re.sub(r"[^a-z0-9]+", "", part.strip().lower())
        if len(normalized) < 3 or normalized in seen:
            continue
        seen.add(normalized)
        terms.append(normalized)
    return terms


def _segment_quality_breakdown(
    *,
    source_frames: list,
    output_frames: list,
    mask_frames: list,
    overall_quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    frame_count = min(len(source_frames), len(output_frames), len(mask_frames))
    if frame_count < 8:
        return {"frame_count": frame_count, "segments": {}, "alerts": []}

    midpoint = frame_count // 2
    segments = {"first_half": (0, midpoint), "second_half": (midpoint, frame_count)}
    segment_metrics: dict[str, dict[str, Any]] = {}
    for name, (start, end) in segments.items():
        q = compute_quality_from_frames(
            source_frames=source_frames[start:end],
            output_frames=output_frames[start:end],
            masks=mask_frames[start:end],
        )
        segment_metrics[name] = {
            "start": int(start),
            "end": int(end),
            "removal_quality_score": q.get("removal_quality_score"),
            "inside_source_resemblance": q.get("inside_source_resemblance"),
            "inside_center_source_resemblance": q.get("inside_center_source_resemblance"),
            "boundary_seam_error": q.get("boundary_seam_error"),
            "temporal_flicker_inside": q.get("temporal_flicker_inside"),
            "temporal_flicker_inside_center": q.get("temporal_flicker_inside_center"),
        }

    alerts: list[str] = []
    first_half = segment_metrics["first_half"]
    second_half = segment_metrics["second_half"]
    first_center = float(first_half.get("inside_center_source_resemblance", 0.0) or 0.0)
    second_center = float(second_half.get("inside_center_source_resemblance", 0.0) or 0.0)
    if second_center > first_center + 0.01:
        alerts.append(f"second_half_center_resemblance_up ({first_center:.4f}->{second_center:.4f})")
    first_full = float(first_half.get("inside_source_resemblance", 0.0) or 0.0)
    second_full = float(second_half.get("inside_source_resemblance", 0.0) or 0.0)
    if second_full > first_full + 0.02:
        alerts.append(f"second_half_inside_resemblance_up ({first_full:.4f}->{second_full:.4f})")
    first_score = float(first_half.get("removal_quality_score", 0.0) or 0.0)
    second_score = float(second_half.get("removal_quality_score", 0.0) or 0.0)
    if second_score < first_score - 0.2:
        alerts.append(f"second_half_removal_score_down ({first_score:.4f}->{second_score:.4f})")
    smooth_flicker = float((overall_quality or {}).get("temporal_flicker_inside", 0.0) or 0.0)
    if smooth_flicker <= 0.02 and any(
        alert.startswith("second_half_center_resemblance_up") or alert.startswith("second_half_inside_resemblance_up")
        for alert in alerts
    ):
        alerts.append(f"second_half_source_return_while_smooth (flicker_in={smooth_flicker:.4f})")
    return {"frame_count": int(frame_count), "segments": segment_metrics, "alerts": alerts}


def _framewise_quality_breakdown(
    *,
    source_frames: list,
    output_frames: list,
    mask_frames: list,
) -> dict[str, Any]:
    frame_count = min(len(source_frames), len(output_frames), len(mask_frames))
    if frame_count <= 0:
        return {"frame_count": 0, "frames": [], "summary": {}}

    rows: list[dict[str, Any]] = []
    for idx in range(frame_count):
        q = compute_quality_from_frames(
            source_frames=[source_frames[idx]],
            output_frames=[output_frames[idx]],
            masks=[mask_frames[idx]],
        )
        mask = mask_frames[idx] > 0
        rows.append(
            {
                "frame": int(idx),
                "mask_coverage": float(mask.astype("float32").mean()),
                "inside_source_resemblance": float(q.get("inside_source_resemblance", 0.0) or 0.0),
                "inside_center_source_resemblance": float(q.get("inside_center_source_resemblance", 0.0) or 0.0),
                "inside_edge_source_resemblance": float(q.get("inside_edge_source_resemblance", 0.0) or 0.0),
            }
        )

    half = frame_count // 2
    second_half = rows[half:] if half < frame_count else rows
    peak_inside = max(rows, key=lambda item: float(item["inside_source_resemblance"]))
    peak_center = max(rows, key=lambda item: float(item["inside_center_source_resemblance"]))
    peak_second_half = max(second_half, key=lambda item: float(item["inside_source_resemblance"])) if second_half else peak_inside
    return {
        "frame_count": int(frame_count),
        "frames": rows,
        "summary": {
            "peak_inside_source_frame": int(peak_inside["frame"]),
            "peak_inside_source_resemblance": float(peak_inside["inside_source_resemblance"]),
            "peak_center_source_frame": int(peak_center["frame"]),
            "peak_center_source_resemblance": float(peak_center["inside_center_source_resemblance"]),
            "peak_second_half_inside_frame": int(peak_second_half["frame"]),
            "peak_second_half_inside_resemblance": float(peak_second_half["inside_source_resemblance"]),
        },
    }


def _extract_first_frame(video_path: Path) -> Any:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError(f"Unable to read first frame from {video_path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _save_points_preview(video_path: Path, points: list[dict[str, int]], output_path: Path) -> Path:
    import cv2

    frame_rgb = _extract_first_frame(video_path)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    height, width = frame_bgr.shape[:2]

    for idx, point in enumerate(points, start=1):
        x = int(max(0, min(width - 1, int(point["x"]))))
        y = int(max(0, min(height - 1, int(point["y"]))))
        cv2.circle(frame_bgr, (x, y), 22, (0, 255, 255), 2)
        cv2.circle(frame_bgr, (x, y), 7, (0, 0, 255), -1)
        cv2.putText(
            frame_bgr,
            str(idx),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(output_path), frame_bgr)
    if not ok:
        raise RuntimeError(f"Failed to write points preview image: {output_path}")
    return output_path


@app.cls(
    image=image,
    volumes={OUTPUTS_PATH: outputs, MODEL_PATH: model},
    gpu="A100-80GB",
    timeout=RUNNER_TIMEOUT_MINUTES * MINUTES,
    scaledown_window=1 * MINUTES,
)
class ObjectWiperRunner:
    @modal.enter()
    def load_models(self):
        from hyvideo.object_wiper import ObjectWiperPipeline
        from sam2.sam2_video_predictor import SAM2VideoPredictor

        self.ckpts_root = MODEL_PATH / "ckpts"
        self.ckpts_root.mkdir(parents=True, exist_ok=True)
        token = _get_hf_token()

        # SAM2 is used in every run, so load it eagerly.
        self.sam2_predictor = SAM2VideoPredictor.from_pretrained(SAM2_MODEL_ID)
        self.sam2_model_id = SAM2_MODEL_ID
        self.object_wiper_pipeline = ObjectWiperPipeline(self.sam2_predictor)
        self.hunyuan_editor = None
        self.hunyuan_editor_infer_steps = None

        # Hunyuan assets are staged to model volume for subsequent RF-Solver integration.
        # Toggle with OBJECT_WIPER_PREFETCH_HUNYUAN=1 to avoid long warm starts during development.
        self.hunyuan_prefetched = False
        if os.getenv("OBJECT_WIPER_PREFETCH_HUNYUAN", "0") == "1":
            self._prefetch_hunyuan_assets(token)
            self.hunyuan_prefetched = True

    def _prefetch_hunyuan_assets(self, token: str | None):
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=HUNYUAN_REPO_ID,
            local_dir=str(self.ckpts_root),
            cache_dir=str(MODEL_PATH),
            token=token,
            allow_patterns=[
                f"{HUNYUAN_DIT_WEIGHT}",
                f"{HUNYUAN_VAE_DIR}/*",
            ],
        )
        llava_dir = self.ckpts_root / "llava-llama-3-8b-v1_1-transformers"
        snapshot_download(
            repo_id=LLM_REPO_ID,
            local_dir=str(llava_dir),
            cache_dir=str(MODEL_PATH),
            token=token,
        )
        text_encoder_dir = self.ckpts_root / "text_encoder"
        text_encoder_config = text_encoder_dir / "config.json"
        needs_preprocess = not text_encoder_config.exists()
        if text_encoder_config.exists():
            try:
                model_type = json.loads(text_encoder_config.read_text()).get("model_type", "")
                if str(model_type).lower() == "llava":
                    needs_preprocess = True
            except Exception:
                needs_preprocess = True

        if needs_preprocess:
            preprocess_cmd = [
                "python3",
                "/root/hunyuan-video/hyvideo/utils/preprocess_text_encoder_tokenizer_utils.py",
                "--input_dir",
                str(llava_dir),
                "--output_dir",
                str(text_encoder_dir),
            ]
            proc = subprocess.run(preprocess_cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    "Failed preprocessing llava text encoder. "
                    f"stderr tail: {proc.stderr[-500:]}"
                )
        snapshot_download(
            repo_id=CLIP_REPO_ID,
            local_dir=str(self.ckpts_root / "text_encoder_2"),
            cache_dir=str(MODEL_PATH),
            token=token,
        )

    def _ensure_hunyuan_editor(self, *, infer_steps: int):
        normalized_steps = max(1, int(infer_steps))
        config_kwargs = dict(OBJECT_WIPER_CONFIG)
        config_flow_shift = float(config_kwargs.get("flow_shift", 7.0))
        if (
            self.hunyuan_editor is not None
            and self.hunyuan_editor_infer_steps == normalized_steps
        ):
            return

        from hyvideo.object_wiper_hunyuan import HunyuanObjectWiperEditor
        from hyvideo.config import parse_args
        from hyvideo.inference import HunyuanVideoSampler

        token = _get_hf_token()
        self._prefetch_hunyuan_assets(token)

        args = parse_args(
            args_list=[
                "--model-base",
                str(self.ckpts_root),
                "--dit-weight",
                str(self.ckpts_root / HUNYUAN_DIT_WEIGHT),
                "--model-resolution",
                "720p",
                "--video-size",
                "848",
                "480",
                "--video-length",
                "81",
                "--infer-steps",
                str(normalized_steps),
                "--flow-shift",
                str(config_flow_shift),
                "--flow-reverse",
                "--precision",
                "bf16",
                "--vae-precision",
                "fp16",
                "--text-encoder-precision",
                "fp16",
                "--text-encoder-precision-2",
                "fp16",
                "--cfg-scale",
                "5.0",
                "--embedded-cfg-scale",
                "6.0",
            ]
        )
        sampler = HunyuanVideoSampler.from_pretrained(
            self.ckpts_root,
            args=args,
            device="cuda",
        )
        self.hunyuan_editor = HunyuanObjectWiperEditor(
            hunyuan_sampler=sampler,
            rf_steps=normalized_steps,
            **config_kwargs,
        )
        self.hunyuan_editor_infer_steps = normalized_steps
        self.object_wiper_pipeline.set_hunyuan_editor(self.hunyuan_editor)

    def _source_has_audio_stream(self, source_video: Path) -> bool:
        probe_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(source_video),
        ]
        proc = subprocess.run(probe_cmd, capture_output=True, text=True)
        return proc.returncode == 0 and bool(proc.stdout.strip())

    def _video_codec_name(self, video_path: Path) -> str:
        probe_cmd = [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ]
        proc = subprocess.run(probe_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip().lower()

    def _package_output_mp4(
        self,
        *,
        source_video: Path,
        no_audio_video: Path,
        final_output: Path,
    ) -> tuple[bool, bool]:
        has_audio = self._source_has_audio_stream(source_video)
        input_codec = self._video_codec_name(no_audio_video)

        if not has_audio and input_codec == "h264":
            shutil.copyfile(no_audio_video, final_output)
            return final_output.exists(), False

        if has_audio:
            if input_codec == "h264":
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(no_audio_video),
                    "-i",
                    str(source_video),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(final_output),
                ]
            else:
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(no_audio_video),
                    "-i",
                    str(source_video),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "18",
                    "-preset",
                    "veryfast",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(final_output),
                ]
        else:
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(no_audio_video),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                "-preset",
                "veryfast",
                "-an",
                str(final_output),
            ]

        proc = subprocess.run(cmd, capture_output=True, text=True)
        ok = proc.returncode == 0 and final_output.exists()
        return ok, has_audio and ok

    def _transcode_h264_no_audio(self, input_video: Path, output_video: Path) -> bool:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(input_video),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-an",
            str(output_video),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return proc.returncode == 0 and output_video.exists()

    def _persist_progress_artifacts(
        self,
        *,
        metadata_name: str,
        metadata: dict[str, Any],
        artifacts: list[tuple[Path, str]] | None = None,
    ) -> None:
        for local_path, remote_name in artifacts or []:
            if not local_path.exists():
                continue
            remote_path = OUTPUTS_PATH / remote_name
            remote_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local_path, remote_path)
        (OUTPUTS_PATH / metadata_name).write_text(json.dumps(metadata, indent=2))
        outputs.commit()

    @modal.method()
    def generate_object_wiper(
        self,
        *,
        input_video_bytes: bytes,
        input_filename: str,
        source_prompt: str,
        target_prompt: str,
        positive_points: list[dict[str, int]],
        mask_dilation: int = 9,
        inpaint_radius: int = 3,
        score_threshold: float = 0.25,
        min_component_pixels: int = 1200,
        seed: int = 42,
        hunyuan_infer_steps: int = HUNYUAN_INFER_STEPS,
        object_query_terms: list[str] | None = None,
        effect_query_terms: list[str] | None = None,
        detailed_diagnostics: bool = False,
    ) -> dict[str, str]:
        if not positive_points:
            raise ValueError("positive_points must not be empty")
        self._ensure_hunyuan_editor(
            infer_steps=max(1, int(hunyuan_infer_steps)),
        )

        start = time.time()
        job_id = uuid.uuid4().hex[:12]
        prompt_slug = _slugify(target_prompt or source_prompt or "object_wiper")
        base_name = f"{_now_slug()}_{job_id}_{prompt_slug}"
        final_name = f"{base_name}.mp4"
        mask_name = f"{base_name}_mask.mp4"
        points_name = f"{base_name}_points.png"
        metadata_name = f"{base_name}.json"
        print(
            "Artifact bundle:",
            json.dumps(
                {
                    "video_name": final_name,
                    "mask_video_name": mask_name,
                    "points_preview_name": points_name,
                    "metadata_name": metadata_name,
                }
            ),
        )

        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            input_video = tmp_dir / (Path(input_filename).name or "input.mp4")
            input_video.write_bytes(input_video_bytes)

            no_audio_video = tmp_dir / "edited_no_audio.mp4"
            raw_mask_video = tmp_dir / "mask_debug_raw.mp4"
            progress_mask_video = tmp_dir / "mask_debug_progress_h264.mp4"
            points_preview = tmp_dir / "points_preview.png"
            _save_points_preview(input_video, positive_points, points_preview)
            progress_metadata: dict[str, Any] = {
                "job_id": job_id,
                "input_filename": Path(input_filename).name,
                "source_prompt": source_prompt,
                "target_prompt": target_prompt,
                "engine": "hunyuan",
                "positive_points": positive_points,
                "mask_dilation": mask_dilation,
                "inpaint_radius": inpaint_radius,
                "score_threshold": score_threshold,
                "min_component_pixels": min_component_pixels,
                "seed": seed,
                "object_query_terms": [str(t) for t in (object_query_terms or [])],
                "effect_query_terms": [str(t) for t in (effect_query_terms or [])],
                "hunyuan_infer_steps": int(hunyuan_infer_steps),
                "sam2_model_id": self.sam2_model_id,
                "hunyuan_prefetched": self.hunyuan_prefetched,
                "detailed_diagnostics": bool(detailed_diagnostics),
                "video_name": final_name,
                "mask_video_name": mask_name,
                "points_preview_name": points_name,
                "status": "running",
                "stage": "starting",
                "mask_video_codec": None,
                "elapsed_seconds": round(time.time() - start, 3),
            }
            self._persist_progress_artifacts(
                metadata_name=metadata_name,
                metadata=progress_metadata,
                artifacts=[(points_preview, points_name)],
            )

            def _publish_mask_debug_artifact() -> None:
                progress_mask_src = raw_mask_video
                progress_mask_codec = "mpeg4"
                if self._transcode_h264_no_audio(raw_mask_video, progress_mask_video):
                    progress_mask_src = progress_mask_video
                    progress_mask_codec = "h264"
                progress_metadata["stage"] = "mask_debug_ready"
                progress_metadata["mask_video_codec"] = progress_mask_codec
                progress_metadata["elapsed_seconds"] = round(time.time() - start, 3)
                self._persist_progress_artifacts(
                    metadata_name=metadata_name,
                    metadata=progress_metadata,
                    artifacts=[
                        (points_preview, points_name),
                        (progress_mask_src, mask_name),
                    ],
                )

            run_stats = self.object_wiper_pipeline.run(
                input_video=input_video,
                output_video_no_audio=no_audio_video,
                output_mask_video=raw_mask_video,
                positive_points=positive_points,
                mask_dilation=mask_dilation,
                inpaint_radius=inpaint_radius,
                score_threshold=score_threshold,
                min_component_pixels=min_component_pixels,
                source_prompt=source_prompt,
                target_prompt=target_prompt,
                seed=seed,
                object_query_terms=object_query_terms,
                effect_query_terms=effect_query_terms,
                after_mask_debug_ready=_publish_mask_debug_artifact,
                detailed_diagnostics=bool(detailed_diagnostics),
            )

            packaged_video = tmp_dir / "edited_packaged.mp4"
            packaging_ok, audio_muxed = self._package_output_mp4(
                source_video=input_video,
                no_audio_video=no_audio_video,
                final_output=packaged_video,
            )
            final_src = packaged_video if packaging_ok else no_audio_video
            intermediate_video_codec = self._video_codec_name(no_audio_video)
            final_video_codec = self._video_codec_name(final_src)

            packaged_mask_video = tmp_dir / "mask_debug_h264.mp4"
            mask_packaging_ok = self._transcode_h264_no_audio(raw_mask_video, packaged_mask_video)
            final_mask_src = packaged_mask_video if mask_packaging_ok else raw_mask_video

            diagnostics = dict(run_stats.diagnostics or {})
            if detailed_diagnostics:
                try:
                    source_frames = read_video_frames_bgr(input_video)
                    output_frames = read_video_frames_bgr(final_src)
                    mask_frames = load_mask_frames(final_mask_src)
                    overall_quality = (diagnostics.get("quality") or {}) if isinstance(diagnostics, dict) else {}
                    diagnostics["quality_segment_breakdown"] = _segment_quality_breakdown(
                        source_frames=source_frames,
                        output_frames=output_frames,
                        mask_frames=mask_frames,
                        overall_quality=overall_quality if isinstance(overall_quality, dict) else {},
                    )
                    diagnostics["quality_framewise_breakdown"] = _framewise_quality_breakdown(
                        source_frames=source_frames,
                        output_frames=output_frames,
                        mask_frames=mask_frames,
                    )
                except Exception as exc:
                    diagnostics["quality_temporal_breakdown_error"] = str(exc)

            metadata = {
                "job_id": job_id,
                "input_filename": Path(input_filename).name,
                "source_prompt": source_prompt,
                "target_prompt": target_prompt,
                "engine": "hunyuan",
                "positive_points": positive_points,
                "mask_dilation": mask_dilation,
                "inpaint_radius": inpaint_radius,
                "score_threshold": score_threshold,
                "min_component_pixels": min_component_pixels,
                "seed": seed,
                "object_query_terms": [str(t) for t in (object_query_terms or [])],
                "effect_query_terms": [str(t) for t in (effect_query_terms or [])],
                "hunyuan_infer_steps": int(hunyuan_infer_steps),
                "object_wiper_config": dict(OBJECT_WIPER_CONFIG),
                "sam2_model_id": self.sam2_model_id,
                "hunyuan_prefetched": self.hunyuan_prefetched,
                "detailed_diagnostics": bool(detailed_diagnostics),
                "video_stats": run_stats.to_dict(),
                "diagnostics": diagnostics,
                "sam2_masks_returned": run_stats.sam2_masks_returned,
                "audio_muxed": audio_muxed,
                "delivery_codec": "h264" if packaging_ok else "mpeg4",
                "intermediate_video_codec": intermediate_video_codec or None,
                "final_video_codec": final_video_codec or None,
                "mask_video_name": mask_name,
                "points_preview_name": points_name,
                "mask_video_codec": "h264" if mask_packaging_ok else "mpeg4",
                "status": "completed",
                "stage": "completed",
                "elapsed_seconds": round(time.time() - start, 3),
                "notes": [
                    "SAM2 provides the object mask track.",
                    "Hunyuan path uses RF inversion, masked latent reinitialization, RF denoise, and attention/value-feature controls.",
                    "Hunyuan path uses text-guided associated-effect localization (cross-attn proposal + self-attn refinement, first pass).",
                    "Hunyuan path uses adaptive per-step masks and direct attention-level Q/K scaling controls (first pass).",
                    "Quality tuning is still ongoing; artifacts can persist in the removed region.",
                    f"Input frames processed: {run_stats.frame_count}",
                    "Mask debug video legend: green=effective SAM2 mask used for inpainting.",
                ],
            }
            self._persist_progress_artifacts(
                metadata_name=metadata_name,
                metadata=metadata,
                artifacts=[
                    (final_src, final_name),
                    (final_mask_src, mask_name),
                    (points_preview, points_name),
                ],
            )

        return {
            "video_name": final_name,
            "mask_video_name": mask_name,
            "points_preview_name": points_name,
            "metadata_name": metadata_name,
        }


def _download_output_file(remote_name: str, local_path: Path):
    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(b"".join(outputs.read_file(remote_name)))


@app.local_entrypoint()
def main(
    action: str = "run",
    input_video: str = DEFAULT_INPUT_VIDEO,
    source_prompt: str = "",
    target_prompt: str = "remove the selected object",
    points_file: str = "",
    mask_dilation: int = 9,
    inpaint_radius: int = 3,
    score_threshold: float = 0.25,
    min_component_pixels: int = 1200,
    seed: int = 42,
    infer_steps: int = HUNYUAN_INFER_STEPS,
    object_query_terms: str = "",
    effect_query_terms: str = "",
    diagnostics: bool = False,
):
    """
    Local actions:
      - action=run: execute the Hunyuan object-removal job.
        You can also pass `--infer-steps <int>` (default: 25).
        Pass `--diagnostics` to include heavy per-step schedules and per-frame quality breakdowns.
    """
    input_path = Path(input_video)
    if not input_path.exists():
        raise ValueError(f"Input video not found: {input_path}")

    if action != "run":
        raise ValueError("action must be 'run'")

    points = _load_points_file(points_file)
    parsed_object_query_terms = _parse_query_terms(object_query_terms)
    parsed_effect_query_terms = _parse_query_terms(effect_query_terms)
    runner = ObjectWiperRunner()

    call = runner.generate_object_wiper.spawn(
        input_video_bytes=input_path.read_bytes(),
        input_filename=input_path.name,
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        positive_points=points,
        mask_dilation=mask_dilation,
        inpaint_radius=inpaint_radius,
        score_threshold=score_threshold,
        min_component_pixels=min_component_pixels,
        seed=seed,
        hunyuan_infer_steps=infer_steps,
        object_query_terms=parsed_object_query_terms,
        effect_query_terms=parsed_effect_query_terms,
        detailed_diagnostics=bool(diagnostics),
    )
    job_id = getattr(call, "object_id", None) or str(call)
    print(f"Modal job id: {job_id}")
    result = call.get()

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    local_video = DEFAULT_OUTPUT_DIR / result["video_name"]
    local_mask_video = DEFAULT_OUTPUT_DIR / result["mask_video_name"]
    local_points_preview = DEFAULT_OUTPUT_DIR / result["points_preview_name"]
    local_metadata = DEFAULT_OUTPUT_DIR / result["metadata_name"]
    _download_output_file(result["video_name"], local_video)
    _download_output_file(result["mask_video_name"], local_mask_video)
    _download_output_file(result["points_preview_name"], local_points_preview)
    _download_output_file(result["metadata_name"], local_metadata)

    print(f"Saved video to {local_video}")
    print(f"Saved mask video to {local_mask_video}")
    print(f"Saved points preview to {local_points_preview}")
    print(f"Saved metadata to {local_metadata}")
