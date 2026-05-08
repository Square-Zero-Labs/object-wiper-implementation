from collections.abc import Sequence
from contextlib import nullcontext

import numpy as np
import torch


def points_to_arrays(positive_points: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    points = np.array([[int(p["x"]), int(p["y"])] for p in positive_points], dtype=np.float32)
    labels = np.ones(len(points), dtype=np.int32)
    return points, labels


class Sam2VideoMaskPropagator:
    def __init__(self, predictor):
        self.predictor = predictor

    def propagate(
        self,
        *,
        frames_dir: str,
        positive_points: Sequence[dict],
        score_threshold: float = 0.25,
        obj_id: int = 1,
    ) -> dict[int, np.ndarray]:
        points, labels = points_to_arrays(positive_points)
        state = self.predictor.init_state(video_path=str(frames_dir))
        autocast_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if torch.cuda.is_available()
            else nullcontext()
        )
        with torch.inference_mode(), autocast_ctx:
            initial = self.predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=0,
                obj_id=obj_id,
                points=points,
                labels=labels,
            )
            masks: dict[int, np.ndarray] = {}
            if initial is not None and len(initial) == 3:
                init_frame_idx, init_obj_ids, init_logits = initial
                for i, out_obj_id in enumerate(init_obj_ids):
                    if int(out_obj_id) != obj_id:
                        continue
                    init_mask = (init_logits[i] > score_threshold).detach().cpu().numpy()
                    masks[int(init_frame_idx)] = init_mask.squeeze().astype(bool)

            for frame_idx, obj_ids, mask_logits in self.predictor.propagate_in_video(state):
                for i, out_obj_id in enumerate(obj_ids):
                    if int(out_obj_id) != obj_id:
                        continue
                    mask = (mask_logits[i] > score_threshold).detach().cpu().numpy()
                    masks[int(frame_idx)] = mask.squeeze().astype(bool)

        self.predictor.reset_state(state)
        return masks
