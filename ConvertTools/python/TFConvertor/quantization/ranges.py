"""Model-independent activation calibration, with no SDK or Torch dependency."""

from collections import defaultdict
from dataclasses import dataclass
import math


def merge_sums(parts, expected):
    """Sum per-image extrema across shards, including uneven last shards."""
    names = set(expected)
    if not parts or any(set(part) != names for part in parts):
        raise ValueError("incomplete per-image calibration statistics")
    result = {}
    for name in names:
        lo = hi = 0.0
        for part in parts:
            a, b = part[name]
            if not math.isfinite(a) or not math.isfinite(b) or a > b:
                raise ValueError("invalid sum of calibration extrema: " + name)
            lo += a
            hi += b
        result[name] = (lo, hi)
    return result


@dataclass(frozen=True)
class RangePolicy:
    method: str = "minmax"
    minmax_weight: float = 0.35
    clip_silu: bool = True

    @classmethod
    def from_options(cls, options):
        method = options.get("calibration_method", "minmax")
        weight = options.get("calibration_minmax_weight")
        disabled = options.get("no_silu_clip", False)
        if method not in ("minmax", "mixed"):
            raise ValueError("calibration_method must be minmax or mixed")
        if method != "mixed" and (weight is not None or disabled):
            raise ValueError("range tuning requires --calibration-method mixed")
        if weight is not None and not 0 <= float(weight) <= 1:
            raise ValueError("calibration-minmax-weight must be in [0,1]")
        return cls(method, 0.35 if weight is None else float(weight), not disabled)

    def apply(self, full, sums, samples, operations, protected, stops):
        """Use recorded operator types and data edges, independent of tensor names."""
        if self.method == "minmax":
            return full, dict(method=self.method)
        if samples < 1 or set(full) != set(sums):
            raise ValueError("incomplete per-image calibration statistics")

        parents, producers = {}, {}
        consumers = defaultdict(list)
        for op, inputs, outputs in operations:
            for n in inputs:
                consumers[n].append(op)
            for n in outputs:
                parents[n] = inputs
                producers[n] = op

        locked = set(protected) | set(stops)
        # Preserve prediction layers at manual boundaries, including joined heads.
        for name in stops:
            for parent in parents[name]:
                locked.add(parent)
                if producers.get(parent) == "Concat":
                    locked.update(parents[parent])
        # A final view or probability transform may hide the output logits.
        frontier = list(locked)
        while frontier:
            name = frontier.pop()
            if producers.get(name) in ("Reshape", "Reshape2", "Squeeze", "Flatten",
                                       "Flatten2Matrix", "Transpose", "Softmax", "Sigmoid"):
                for parent in parents[name]:
                    if parent in full and parent not in locked:
                        locked.add(parent)
                        frontier.append(parent)

        result, clipped = {}, []
        w = self.minmax_weight
        for name, (lo, hi) in full.items():
            a, b = (v / samples for v in sums[name])
            if not all(map(math.isfinite, (lo, hi, a, b))) or lo > hi or a > b:
                raise ValueError("invalid calibration statistics: " + name)
            result[name] = (lo, hi)
            if (name in locked or hi - lo < 1.0 or b - a <= 1e-3
                    or producers.get(name) in ("Sigmoid", "Softmax", "HardSigmoid", "HardSigmoid2")):
                continue
            # Test the sample-mean tail before blending. A single outlier
            # must not trigger clipping. Shared activations keep both tails.
            if self.clip_silu and consumers[name] == ["Swish"] and a <= -6.0 < b:
                low = -6.0
                clipped.append(name)
            else:
                low = w * lo + (1 - w) * a
            result[name] = (low, w * hi + (1 - w) * b)
        return result, dict(
            method=self.method, minmax_weight=w, clip_silu=self.clip_silu,
            protected=sorted(locked.intersection(full)), silu_clipped=sorted(clipped),
            changed=sum(result[n] != full[n] for n in full),
        )
