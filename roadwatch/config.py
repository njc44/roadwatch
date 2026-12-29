"""One JSON file per camera: where the road is, how big it is, and its rules."""
import json
from dataclasses import dataclass
from pathlib import Path

from .events import Lane, Rules


@dataclass
class CameraConfig:
    source_px: list  # road corners in the image: top-left, top-right, bottom-right, bottom-left
    width_m: float
    length_m: float
    lanes: list
    rules: Rules
    calibrated: bool = False  # True once the road size was measured on site

    @classmethod
    def load(cls, path):
        c = json.loads(Path(path).read_text())
        return cls(c["source_px"], c["width_m"], c["length_m"],
                   [Lane(**l) for l in c["lanes"]], Rules(**c.get("rules", {})), c.get("calibrated", False))
