from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PointPrompt:
    x: int
    y: int


@dataclass
class ObjectWiperRunStats:
    fps: float
    width: int
    height: int
    frame_count: int
    frames_with_mask: int
    sam2_masks_returned: int
    diagnostics: dict[str, Any] | None = None

    def to_dict(self, *, include_diagnostics: bool = False) -> dict:
        data = asdict(self)
        if not include_diagnostics:
            data.pop("diagnostics", None)
        return data
