"""Shared form and CLI options without importing Torch or the board runtime."""

IMAGE_SIZES = (320, 416, 512, 640)
DEFAULT_IMGSZ = 320


def add_imgsz(parser):
    parser.add_argument(
        "--imgsz", type=int, choices=IMAGE_SIZES, default=DEFAULT_IMGSZ,
        help="Square input side in pixels (default: %(default)s)",
    )
