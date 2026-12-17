"""Read the single FLSea depth-range source without importing torch or numpy."""
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class DepthSettings:
    scale_to_m: float
    min_depth: float
    max_depth: float

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.scale_to_m, self.min_depth, self.max_depth)):
            raise ValueError('FLSea depth settings must be finite')
        if self.scale_to_m <= 0 or not 0 <= self.min_depth < self.max_depth:
            raise ValueError('Invalid FLSea scale or depth range')


FLSEA_DEPTH = DepthSettings(**json.loads(Path(__file__).with_suffix('.json').read_text(encoding='utf-8')))
