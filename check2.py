import json
import math
from bisect import bisect_left
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

import shapely
from shapely.geometry import box
from shapely.ops import unary_union
from shapely.strtree import STRtree

SQRT3 = math.sqrt(3)
HALF_SQRT3 = SQRT3 / 2.0
MAX_SHOTS = 20000


def make_hexes_batch(centers, radius):
    """Builds flat-topped Shapely hexagons for all (x, y) centers at once."""
    if not centers:
        return []

    # 6 corner offsets for a flat-topped hexagon
    offsets = [
        (radius, 0.0),
        (0.5 * radius, HALF_SQRT3 * radius),
        (-0.5 * radius, HALF_SQRT3 * radius),
        (-radius, 0.0),
        (-0.5 * radius, -HALF_SQRT3 * radius),
        (0.5 * radius, -HALF_SQRT3 * radius),
    ]
    rings = [[(cx + dx, cy + dy) for dx, dy in offsets] for cx, cy in centers]
    return shapely.polygons(rings)


def hex_touches_box(cx, cy, radius, x, y, w, h):
    """Fast geometric check to see if a flat-topped hexagon touches a rectangle."""
    dist_x = abs(cx - (x + w / 2.0))
    dist_y = abs(cy - (y + h / 2.0))

    # Check horizontal, vertical, and the two slanted hexagon axes
    if dist_x >= radius + w / 2.0 + 1e-11:
        return False
    if dist_y >= HALF_SQRT3 * radius + h / 2.0 + 1e-11:
        return False
    if dist_x + dist_y / SQRT3 >= radius + w / 2.0 + h / (2.0 * SQRT3) + 1e-11:
        return False
    return True


def find_islands(boxes, size):
    """Groups nearby rectangles into separate islands so each gets its own best grid."""
    if len(boxes) > 2000:
        return [boxes]

    # Expand each box by 2 * size; boxes that don't overlap here cannot share hexagons
    pad = 2.0 * size
    padded_boxes = [box(x - pad, y - pad, x + w + pad, y + h + pad) for x, y, w, h in boxes]
    tree = STRtree(padded_boxes)

    parent = list(range(len(boxes)))

    def find_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Connect overlapping padded boxes using Union-Find
    pairs = tree.query(padded_boxes)
    for i, j in zip(pairs[0], pairs[1]):
        if i < j:
            parent[find_root(int(i))] = find_root(int(j))

    islands = defaultdict(list)
    for idx, rect in enumerate(boxes):
        islands[find_root(idx)].append(rect)

    return list(islands.values())


def find_touching_hexes(boxes, merged_area, safe_size, shift_x, shift_y, jump_dir):
    """Finds all grid hexagons touching the island and calculates each one's covered area."""
    x_gap = 1.5 * safe_size
    y_gap = SQRT3 * safe_size
    half_height = HALF_SQRT3 * safe_size

    cells = set()
    for x, y, w, h in boxes:
        left_col = math.ceil((x - safe_size - shift_x) / x_gap - 1e-10)
        right_col = math.floor((x + w + safe_size - shift_x) / x_gap + 1e-10)

        for col in range(left_col, right_col + 1):
            cx = shift_x + col * x_gap
            col_shift = shift_y + (jump_dir * y_gap / 2.0 if col % 2 != 0 else 0.0)

            bottom_row = math.ceil((y - half_height - col_shift) / y_gap - 1e-10)
            top_row = math.floor((y + h + half_height - col_shift) / y_gap + 1e-10)

            for row in range(bottom_row, top_row + 1):
                cy = col_shift + row * y_gap
                if hex_touches_box(cx, cy, safe_size, x, y, w, h):
                    cells.add((col, row))

    if not cells:
        return [], []

    # Convert grid (col, row) indices into actual (x, y) coordinates
    candidate_centers = []
    for col, row in sorted(cells):
        cx = shift_x + col * x_gap
        cy = shift_y + row * y_gap + (jump_dir * y_gap / 2.0 if col % 2 != 0 else 0.0)
        candidate_centers.append((cx, cy))

    # Compute covered area for all candidates in one fast vectorized batch
    hex_shapes = make_hexes_batch(candidate_centers, safe_size)
    gains = shapely.area(shapely.intersection(hex_shapes, merged_area))

    # Keep only hexagons that cover positive area inside the target
    centers = []
    areas = []
    for center, gain in zip(candidate_centers, gains):
        if gain > 0:
            centers.append(center)
            areas.append(float(gain))

    return centers, areas


def solve_island(island_boxes, safe_size, goal, steps):
    """Finds the optimal hexagon grid for a single connected group of rectangles."""
    # Shift island near (0, 0) locally to preserve floating-point accuracy
    origin_x = min(x for x, _, _, _ in island_boxes)
    origin_y = min(y for _, y, _, _ in island_boxes)
    local_boxes = [(x - origin_x, y - origin_y, w, h) for x, y, w, h in island_boxes]

    rect_shapes = [box(x, y, x + w, y + h) for x, y, w, h in local_boxes]
    merged_area = unary_union(rect_shapes)

    x_gap = 1.5 * safe_size
    y_gap = SQRT3 * safe_size

    # Build grid phase shifts + centroid alignment
    shifts = [(ix * x_gap / steps, iy * y_gap / steps) for ix in range(steps) for iy in range(steps)]
    avg_x = sum(x + w / 2.0 for x, _, w, _ in local_boxes) / len(local_boxes)
    avg_y = sum(y + h / 2.0 for _, y, _, h in local_boxes) / len(local_boxes)
    shifts.append((avg_x % (2.0 * x_gap), avg_y % y_gap))

    best_centers = None
    best_areas = None
    best_score = None

    for jump_dir in (1, -1):
        for shift_x, shift_y in shifts:
            centers, areas = find_touching_hexes(
                local_boxes, merged_area, safe_size, shift_x, shift_y, jump_dir
            )

            if goal >= 100.0:
                # Prefer fewer shots first, then higher total covered area
                score = (len(centers), -sum(areas))
            else:
                # For partial targets, prefer grids with large high-yield hexagons
                score = (-sum(a * a for a in areas), len(centers))

            if best_score is None or score < best_score:
                best_score = score
                best_centers = centers
                best_areas = areas

    # Shift the winning centers back to their real global coordinates
    global_centers = [(cx + origin_x, cy + origin_y) for cx, cy in best_centers]
    return global_centers, best_areas


def func(case, steps=4):
    size = float(case["side"])
    margin = float(case.get("stage_error", 0.0))
    goal = float(case.get("coverage_target", 100.0))
    boxes = case["care_areas"]

    if not boxes:
        return []

    # Effective hexagon radius after shrinking inward by stage_error
    safe_size = size - (margin / HALF_SQRT3)
    if margin > 0:
        safe_size -= 1e-8 * size

    # Solve each disconnected island independently and combine results
    all_centers = []
    all_areas = []
    for island in find_islands(boxes, size):
        centers, areas = solve_island(island, safe_size, goal, steps)
        all_centers.extend(centers)
        all_areas.extend(areas)

    # If partial coverage (< 100%), sort by largest covered area and pick top N
    if goal < 100.0:
        total_target_area = unary_union([box(x, y, x + w, y + h) for x, y, w, h in boxes]).area
        needed_area = total_target_area * (goal / 100.0) + max(1e-10 * size * size, total_target_area * 1e-10)

        # Sort shots from biggest area gain to smallest
        paired = sorted(zip(all_centers, all_areas), key=lambda item: -item[1])
        sorted_centers = [c for c, _ in paired]
        sorted_areas = [a for _, a in paired]

        # Find the exact cutoff index where cumulative area meets needed_area
        cumulative = list(accumulate(sorted_areas))
        cutoff = bisect_left(cumulative, needed_area) + 1
        all_centers = sorted_centers[:min(cutoff, len(sorted_centers))]

    if len(all_centers) > MAX_SHOTS:
        raise ValueError(f"{len(all_centers)} shots exceeds limit of {MAX_SHOTS}")

    return [[round(x, 9), round(y, 9)] for x, y in all_centers]


def main():
    cases = json.loads(Path("data.json").read_text(encoding="utf-8"))
    results = [func(case) for case in cases]
    Path("output.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
