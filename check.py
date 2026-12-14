import json
import math
from pathlib import Path
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def make_hex(x, y, size, margin=0.0):
    # Build the 6 corners of a flat-topped hexagon around (x, y)
    corners = []
    for i in range(6):
        angle = math.radians(60 * i)
        px = x + size * math.cos(angle)
        py = y + size * math.sin(angle)
        corners.append((px, py))

    hex_shape = Polygon(corners)
    
    # Shrink the hexagon inward to account for worst-case stage error
    if margin > 0:
        hex_shape = hex_shape.buffer(-margin)

    return hex_shape


def find_touching_hexes(boxes, merged_area, size, margin, shift_x, shift_y, jump_dir):
    # Reduce spacing so hexagons still overlap even if the stage shifts by margin
    safe_size = size - (2 * margin / math.sqrt(3))
    x_gap = 1.5 * safe_size
    y_gap = math.sqrt(3) * safe_size

    # get teh neighbors of the care area rectnagles 
    cells = set()
    for x, y, w, h in boxes:
        left_col = math.floor((x - size - shift_x) / x_gap)
        right_col = math.ceil((x + w + size - shift_x) / x_gap)
        bottom_row = math.floor((y - size - shift_y) / y_gap) - 1
        top_row = math.ceil((y + h + size - shift_y) / y_gap) + 1

        for col in range(left_col, right_col + 1):
            for row in range(bottom_row, top_row + 1):
                cells.add((col, row))

    #only the hexagons that actuallyoverlap the inside ofour target area
    centers = []
    shapes = []
    inner_area = merged_area.buffer(-1e-9)

    for col, row in cells:
        hx = shift_x + col * x_gap
                                
        hy = shift_y + row * y_gap + (jump_dir * y_gap / 2 if col % 2 != 0 else 0)

        hex_shape = make_hex(hx, hy, size, margin)
        if inner_area.intersects(hex_shape):
            centers.append((hx, hy))
            shapes.append(hex_shape)

    return centers, shapes


def best_subset(centers, shapes, merged_area, goal_percent):
    
    goal_area = merged_area.area * (goal_percent / 100.0) - 1e-9    #required area to get the coverage area
    uncovered = merged_area
    covered_area = 0.0

    picked = []
    pool = list(zip(centers, shapes))

    #if the hexagon covers a  big portion, first add that
    while covered_area < goal_area and pool and len(picked) < 20000:
        best_idx = -1
        best_gain = 0.0
        best_piece = None

        for i, (dot, hex_shape) in enumerate(pool):
            piece = uncovered.intersection(hex_shape)
            if piece.area >= best_gain:
                best_gain = piece.area
                best_idx = i
                best_piece = piece

        if best_idx == -1 or best_gain <= 1e-12:
            break

        best_dot, _ = pool.pop(best_idx)
        picked.append(best_dot)
        covered_area += best_gain
        uncovered = uncovered.difference(best_piece)

    if covered_area >= goal_area:
        return picked
    return None


def func(case, steps=5):
    size = float(case["side"])
    margin = float(case.get("stage_error", 0.0))
    goal = float(case.get("coverage_target", 100.0))
    boxes = case["care_areas"]

    if not boxes:
        return []

    # combine all the neighboring rectangular care areas into a single area
    rect_shapes = [box(x, y, x + w, y + h) for x, y, w, h in boxes]
    merged_area = unary_union(rect_shapes)

    safe_size = size - (2 * margin / math.sqrt(3))
    x_gap = 1.5 * safe_size
    y_gap = math.sqrt(3) * safe_size

    best_centers = None
    for jump_dir in (1, -1):
        for ix in range(steps):
            for iy in range(steps):
                shift_x = -(ix / steps) * x_gap
                shift_y = -(iy / steps) * y_gap

                centers, shapes = find_touching_hexes(
                    boxes, merged_area, size, margin, shift_x, shift_y, jump_dir
                )

                if goal >= 100.0:
                    # For 100% coverage, make sure zero gaps remain
                    if len(centers) <= 20000:
                        all_covered = unary_union(shapes)
                        if merged_area.buffer(-1e-9).difference(all_covered).is_empty:
                            if best_centers is None or len(centers) < len(best_centers):
                                best_centers = centers
                else:
                    # For partial coverage, pick just enough hexagons to reach the goal
                    subset = best_subset(centers, shapes, merged_area, goal)
                    if subset and (best_centers is None or len(subset) < len(best_centers)):
                        best_centers = subset

    if not best_centers:
        return []

    return [[round(x, 6), round(y, 6)] for x, y in best_centers]


def main():
    cases = json.loads(Path("data.json").read_text(encoding="utf-8"))
    results = [func(case) for case in cases]
    Path("output.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
