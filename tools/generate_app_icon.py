"""Generate the VideoCut Joiner PNG and Windows ICO assets without third-party packages."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
MASTER_SIZE = 256
SUPERSAMPLE = 4


def clamp(value: float) -> int:
    return max(0, min(255, round(value)))


def rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    value = hex_color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16), alpha


def inside_round_rect(x: float, y: float, left: float, top: float, right: float, bottom: float, radius: float) -> bool:
    if left + radius <= x <= right - radius or top + radius <= y <= bottom - radius:
        return left <= x <= right and top <= y <= bottom
    cx = left + radius if x < left + radius else right - radius
    cy = top + radius if y < top + radius else bottom - radius
    return (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2


def point_in_polygon(x: float, y: float, points: list[tuple[float, float]]) -> bool:
    inside = False
    previous_x, previous_y = points[-1]
    for current_x, current_y in points:
        if (current_y > y) != (previous_y > y):
            at_x = (previous_x - current_x) * (y - current_y) / (previous_y - current_y) + current_x
            if x < at_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y
    return inside


def distance_to_segment(x: float, y: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(x - ax, y - ay)
    t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(x - (ax + t * dx), y - (ay + t * dy))


def render_master() -> list[list[tuple[int, int, int, int]]]:
    size = MASTER_SIZE * SUPERSAMPLE
    image: list[list[tuple[int, int, int, int]]] = []
    for y in range(size):
        row = []
        v = y / (size - 1)
        for x in range(size):
            u = x / (size - 1)
            highlight = max(0.0, 1.0 - math.hypot(u - 0.25, v - 0.18) / 0.85)
            row.append((
                clamp(8 + 9 * (1 - v) + 4 * highlight),
                clamp(12 + 14 * (1 - v) + 7 * highlight),
                clamp(22 + 22 * (1 - v) + 11 * highlight),
                0,
            ))
        image.append(row)

    def paint(predicate, color: tuple[int, int, int, int]) -> None:
        for py in range(size):
            y = py / size
            for px in range(size):
                x = px / size
                if predicate(x, y):
                    image[py][px] = color

    def round_rect(box: tuple[float, float, float, float], radius: float, color) -> None:
        paint(lambda x, y: inside_round_rect(x, y, *box, radius), color)

    def circle(cx: float, cy: float, radius: float, color) -> None:
        paint(lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 <= radius ** 2, color)

    def polygon(points: list[tuple[float, float]], color) -> None:
        paint(lambda x, y: point_in_polygon(x, y, points), color)

    def line(points: list[tuple[float, float]], width: float, color) -> None:
        def matches(x: float, y: float) -> bool:
            return any(distance_to_segment(x, y, *a, *b) <= width / 2 for a, b in zip(points, points[1:]))

        paint(matches, color)
        for x, y in (points[0], points[-1]):
            circle(x, y, width / 2, color)

    # Transparent rounded corners make the mark sit naturally on the desktop.
    round_rect((0.04, 0.04, 0.96, 0.96), 0.22, (0, 0, 0, 255))
    # Restore the intended background gradient inside the rounded tile.
    for py in range(size):
        y = py / size
        for px in range(size):
            x = px / size
            if inside_round_rect(x, y, 0.04, 0.04, 0.96, 0.96, 0.22):
                v = y
                highlight = max(0.0, 1.0 - math.hypot(x - 0.25, v - 0.18) / 0.85)
                image[py][px] = (
                    clamp(8 + 9 * (1 - v) + 4 * highlight),
                    clamp(12 + 14 * (1 - v) + 7 * highlight),
                    clamp(22 + 22 * (1 - v) + 11 * highlight),
                    255,
                )

    # Main film body and the dark video window.
    round_rect((0.185, 0.176, 0.815, 0.824), 0.122, rgba("#5b8cff"))
    round_rect((0.245, 0.236, 0.755, 0.764), 0.070, rgba("#101a2c"))

    # Film perforations, aligned to the top and bottom rails.
    for x in (0.309, 0.5, 0.691):
        round_rect((x - 0.047, 0.208, x + 0.047, 0.261), 0.020, rgba("#101a2c"))
        round_rect((x - 0.047, 0.739, x + 0.047, 0.792), 0.020, rgba("#101a2c"))

    # The warm zig-zag seam reads as both a cut and a join at small sizes.
    line([(0.447, 0.275), (0.553, 0.381), (0.447, 0.487), (0.553, 0.593), (0.447, 0.699)], 0.026, rgba("#ffbf5b"))
    polygon([(0.428, 0.375), (0.596, 0.5), (0.428, 0.625)], rgba("#f7f9fc"))
    polygon([(0.428, 0.375), (0.428, 0.625), (0.596, 0.5)], rgba("#35d4a0", 240))
    return image


def downsample(image, target: int) -> list[list[tuple[int, int, int, int]]]:
    source_size = len(image)
    factor = source_size // target
    output = []
    for y in range(target):
        row = []
        for x in range(target):
            pixels = [image[sy][sx] for sy in range(y * factor, (y + 1) * factor) for sx in range(x * factor, (x + 1) * factor)]
            row.append(tuple(sum(pixel[channel] for pixel in pixels) // len(pixels) for channel in range(4)))
        output.append(row)
    return output


def png_bytes(image) -> bytes:
    height, width = len(image), len(image[0])
    raw = b"".join(b"\x00" + bytes(channel for pixel in row for channel in pixel) for row in image)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def ico_bytes(images: dict[int, bytes]) -> bytes:
    header = struct.pack("<HHH", 0, 1, len(images))
    entries = []
    payload = bytearray()
    offset = 6 + 16 * len(images)
    for size, data in images.items():
        dimension = 0 if size == 256 else size
        entries.append(struct.pack("<BBBBHHII", dimension, dimension, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)
    return header + b"".join(entries) + bytes(payload)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    master = render_master()
    (ASSETS / "video_cut_joiner.png").write_bytes(png_bytes(downsample(master, MASTER_SIZE)))
    sizes = (16, 24, 32, 48, 64, 128, 256)
    images = {size: png_bytes(downsample(master, size)) for size in sizes}
    (ASSETS / "video_cut_joiner.ico").write_bytes(ico_bytes(images))
    print(f"Generated {ASSETS / 'video_cut_joiner.png'} and {ASSETS / 'video_cut_joiner.ico'}")


if __name__ == "__main__":
    main()
