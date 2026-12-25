"""Shared CLI flags for SDK activation range calibration."""

from pathlib import Path


def add_calibration_arguments(parser):
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--quantimgDir", help="directory of calibration images")
    sources.add_argument("--calibration-list", help="one image per line, relative to this file")
    sources.add_argument("--calibration-bin", help="already normalized float32 NCHW samples")
    parser.add_argument("--calibration-method", choices=("minmax", "mixed"),
                        help="global MinMax (default) or blend with mean per-image extrema")
    parser.add_argument("--calibration-minmax-weight", type=float,
                        help="global MinMax weight in mixed calibration, 0 to 1 (default 0.35)")
    parser.add_argument("--no-silu-clip", action="store_true",
                        help="disable the -6 floor for exclusive SiLU inputs in mixed calibration")


def calibration_options(args):
    return dict(calibration_method=getattr(args, "calibration_method", None) or "minmax",
                calibration_minmax_weight=getattr(args, "calibration_minmax_weight", None),
                no_silu_clip=getattr(args, "no_silu_clip", False))


def read_calibration_list(path):
    path = Path(path).expanduser().resolve()
    return [str((path.parent / Path(line.strip()).expanduser()).resolve())
            for line in path.read_text().splitlines() if line.strip()]
