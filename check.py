import json
import math
from bisect import bisect_left
from collections import defaultdict
from itertools import accumulate
from pathlib import Path

import shapely
from shapely.geometry import box
from shapely.ops import unary_union

SQRT3 = math.sqrt(3)
HALF_SQRT3 = SQRT3 / 2.0


def make_hexes(centers, size):
    if not centers:
        return []

    corners = [
        (size, 0.0),
        (0.5 * size, HALF_SQRT3 * size),
        (-0.5 * size, HALF_SQRT3 * size),
        (-size, 0.0),
        (-0.5 * size, -HALF_SQRT3 * size),
        (0.5 * size, -HALF_SQRT3 * size),
    ]
    rings = [[(x + dx, y + dy) for dx, dy in corners] for x, y in centers]
    return shapely.polygons(rings)


def touches_box(hx, hy, size, x, y, w, h):
    dx = abs(hx - (x + w / 2.0))
    dy = abs(hy - (y + h / 2.0))

    if dx >= size + w / 2.0 + 1e-11:
        return False
    if dy >= HALF_SQRT3 * size + h / 2.0 + 1e-11:
        return False
    if dx + dy / SQRT3 >= size + w / 2.0 + h / (2.0 * SQRT3) + 1e-11:
        return False
    return True

def find_connected_components(boxes, size):
    n = len(boxes)
    if n > 2000:
        return [boxes]
    pad = 4.0 * size
    parent = list(range(n))

    def get_root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        x1, y1, w1, h1 = boxes[i]
        for j in range(i + 1, n):
            x2, y2, w2, h2 = boxes[j]
            if (
                x1 <= x2 + w2 + pad
                and x2 <= x1 + w1 + pad
                and y1 <= y2 + h2 + pad
                and y2 <= y1 + h1 + pad
            ):
                root_i, root_j = get_root(i), get_root(j)
                if root_i != root_j:
                    parent[root_i] = root_j

    groups = defaultdict(list)
    for idx, rect in enumerate(boxes):
        groups[get_root(idx)].append(rect)

    return list(groups.values())


def find_touching_hexes(boxes, merged_area, safe_size, shift_x, shift_y, jump_dir):
    x_gap = 1.5 * safe_size
    y_gap = SQRT3 * safe_size
    half_h = HALF_SQRT3 * safe_size
    cells = set()

    for x, y, w, h in boxes:
        left_col = math.ceil((x - safe_size - shift_x) / x_gap - 1e-10)
        right_col = math.floor((x + w + safe_size - shift_x) / x_gap + 1e-10)

        for col in range(left_col, right_col + 1):
            hx = shift_x + col * x_gap
            col_y = shift_y + (jump_dir * y_gap / 2.0 if col % 2 != 0 else 0.0)

            bottom_row = math.ceil((y - half_h - col_y) / y_gap - 1e-10)
            top_row = math.floor((y + h + half_h - col_y) / y_gap + 1e-10)

            for row in range(bottom_row, top_row + 1):
                hy = col_y + row * y_gap
                if touches_box(hx, hy, safe_size, x, y, w, h):
                    cells.add((col, row))

    if not cells:
        return [], []

    raw_centers = []
    for col, row in sorted(cells):
        hx = shift_x + col * x_gap
        hy = shift_y + row * y_gap + (jump_dir * y_gap / 2.0 if col % 2 != 0 else 0.0)
        raw_centers.append((hx, hy))

    shapes = make_hexes(raw_centers, safe_size)
    gains = shapely.area(shapely.intersection(shapes, merged_area))

    centers = []
    areas = []
    for pt, gain in zip(raw_centers, gains):
        if gain > 0:
            centers.append(pt)
            areas.append(float(gain))

    return centers, areas


def compute_params(component, safe_size, goal, steps):
    ox = min(x for x, _, _, _ in component)
    oy = min(y for _, y, _, _ in component)
    local_boxes = [(x - ox, y - oy, w, h) for x, y, w, h in component]
    merged_area = unary_union([box(x, y, x + w, y + h) for x, y, w, h in local_boxes])

    x_gap = 1.5 * safe_size
    y_gap = SQRT3 * safe_size
    shifts = [(ix * x_gap / steps, iy * y_gap / steps) for ix in range(steps) for iy in range(steps)]

    mid_x = sum(x + w / 2.0 for x, _, w, _ in local_boxes) / len(local_boxes)
    mid_y = sum(y + h / 2.0 for _, y, _, h in local_boxes) / len(local_boxes)
    shifts.append((mid_x % (2.0 * x_gap), mid_y % y_gap))

    best_centers = []
    best_areas = []
    best_score = None

    for jump_dir in (1, -1):
        for shift_x, shift_y in shifts:
            centers, areas = find_touching_hexes(
                local_boxes, merged_area, safe_size, shift_x, shift_y, jump_dir
            )

            if goal >= 100.0:
                score = (len(centers), -sum(areas))
            else:
                score = (-sum(a * a for a in areas), len(centers))

            if best_score is None or score < best_score:
                best_score = score
                best_centers = centers
                best_areas = areas

    global_centers = [(x + ox, y + oy) for x, y in best_centers]
    return global_centers, best_areas
def func(case, steps=4):
    size = float(case["side"])
    margin = float(case.get("stage_error", 0.0))
    goal = float(case.get("coverage_target", 100.0))
    boxes = case["care_areas"]

    if not boxes or size <= 0:
        return []

    safe_size = size - (margin / HALF_SQRT3)
    if margin > 0:
        safe_size -= 1e-8 * size

    if safe_size <= 0:
        return []

    all_centers = []
    all_areas = []

    for island in find_connected_components(boxes, size):
        centers, areas = compute_params(island, safe_size, goal, steps)
        all_centers.extend(centers)
        all_areas.extend(areas)
    if goal < 100.0 and all_centers:
        total_area = unary_union([box(x, y, x + w, y + h) for x, y, w, h in boxes]).area
        goal_area = total_area * (goal / 100.0) + max(1e-10 * size * size, total_area * 1e-10)
        paired = sorted(zip(all_centers, all_areas), key=lambda item: -item[1])
        sorted_centers = [pt for pt, _ in paired]
        sorted_areas = [a for _, a in paired]

        running_total = list(accumulate(sorted_areas))
        cutoff = bisect_left(running_total, goal_area) + 1
        all_centers = sorted_centers[: min(cutoff, len(sorted_centers))]

    return [[round(x, 9), round(y, 9)] for x, y in all_centers]


def main():
    cases = json.loads(Path("data.json").read_text(encoding="utf-8"))
    results = [func(case) for case in cases]
    Path("output.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
