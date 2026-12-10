from dataclasses import asdict, dataclass
import hashlib
import json
import math


@dataclass(frozen=True)
class DiscretizationConfig:
    dimension_names: tuple[str, str, str, str] = (
        "cart_position",
        "cart_velocity",
        "pole_angle",
        "pole_angular_velocity",
    )
    units: tuple[str, str, str, str] = ("m", "m/s", "rad", "rad/s")
    bins: tuple[int, int, int, int] = (10, 10, 10, 10)
    ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-2.4, 2.4),
        (-3.0, 3.0),
        (-math.pi / 15.0, math.pi / 15.0),
        (-3.5, 3.5),
    )
    index_order: str = "C"
    overflow_strategy: str = "clip_and_report"
    schema_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if len(self.dimension_names) != 4 or len(self.units) != 4 or len(self.bins) != 4 or len(self.ranges) != 4:
            raise ValueError("CartPole discretization requires exactly 4 dimensions")
        for n_bins in self.bins:
            if type(n_bins) is not int or n_bins <= 0:
                raise ValueError("Each bin count must be a positive integer")
        for low, high in self.ranges:
            if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
                raise ValueError("Each range must be finite with low < high")
        if self.index_order != "C":
            raise ValueError("Only C-order indexing is supported")

    def fingerprint(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
