import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path

import cv2 as cv
import numpy as np


COLORS = {
    "present": (77, 210, 89),
    "absent": (60, 70, 250),
    "uncertain": (58, 200, 255),
}
CSV_FIELDS = ("id", "part", "status", "score", "evidence")


@dataclass(frozen=True)
class Region:
    outline: np.ndarray
    bounds: tuple[int, int, int, int]
    pixels: np.ndarray


def read_image(path, flags):
    image = cv.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def read_parts(path):
    groups = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(groups, dict) or len(groups) != 1:
        raise ValueError("Expected one mask group in the part map.")
    entries = next(iter(groups.values()))
    if not isinstance(entries, list) or not entries:
        raise ValueError("The part map must contain at least one entry.")
    parts = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each part entry must be a JSON object.")
        part_id, name = entry.get("StencilValue"), entry.get("Name")
        if type(part_id) is not int or not 1 <= part_id <= 255 or part_id in parts:
            raise ValueError(f"Invalid or repeated stencil ID: {part_id}")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Missing name for stencil ID {part_id}.")
        parts[part_id] = name
    return parts


def extract_region(stencil, part_id, size):
    binary = cv.inRange(stencil, part_id, part_id)
    # The supplied masks contain thin intermediate values at rendered boundaries.
    core = cv.erode(binary, np.ones((5, 5), dtype=np.uint8))
    core = cv.resize(core, size, interpolation=cv.INTER_NEAREST)
    contours, _ = cv.findContours(core, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    outline = max(contours, key=cv.contourArea, default=None)
    if outline is None or cv.contourArea(outline) < 8:
        return None
    x, y, width, height = cv.boundingRect(outline)
    return Region(outline, (x, y, width, height), core[y:y + height, x:x + width])


def gradient(gray):
    blurred = cv.GaussianBlur(gray, (5, 5), 0.9)
    return cv.magnitude(
        cv.Sobel(blurred, cv.CV_32F, 1, 0),
        cv.Sobel(blurred, cv.CV_32F, 0, 1),
    )


def compare_template(search, template, use):
    expected = cv.norm(template, cv.NORM_L2, use)
    count = np.count_nonzero(use)
    if not count or expected / np.sqrt(count) < 8:
        return 0.0, None, (0, 0)
    matches = cv.matchTemplate(search, template, cv.TM_CCORR_NORMED, mask=use)
    matches[~np.isfinite(matches)] = 0
    _, score, _, (x, y) = cv.minMaxLoc(matches)
    height, width = template.shape
    patch = search[y:y + height, x:x + width]
    return min(1.0, score), cv.norm(patch, cv.NORM_L2, use) / expected, (x, y)


def template_evidence(region, observed, reference, rotatable):
    x, y, width, height = region.bounds
    image_height, image_width = observed.shape
    pad = min(max(width, height) // 4, x, y, image_width - x - width,
              image_height - y - height) if rotatable else 0
    left, top = x - pad, y - pad
    right, bottom = x + width + pad, y + height + pad
    template = reference[top:bottom, left:right]
    bitmap = cv.copyMakeBorder(region.pixels, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=0)
    use = cv.dilate(bitmap, np.ones((5, 5), dtype=np.uint8))
    margin = min(12, max(3, max(width, height) // 9))
    search_left, search_top = max(0, left - margin), max(0, top - margin)
    search = observed[search_top:min(image_height, bottom + margin),
                      search_left:min(image_width, right + margin)]
    local_outline = region.outline - np.array([left, top], dtype=np.int32)
    search_origin = np.array([search_left, search_top], dtype=np.int32)

    score, strength, match = compare_template(search, template, use)
    if strength is None:
        return ("uncertain", None, "Reference region has weak edges."), region.outline
    if score >= 0.72 and strength >= 0.40:
        return ("present", score, "Matched edges in the reference photo."), (
            local_outline + search_origin + np.asarray(match, dtype=np.int32)
        )
    if strength <= 0.24:
        return ("absent", score, "Expected part edges are missing."), region.outline

    if pad:
        center = (template.shape[1] / 2, template.shape[0] / 2)
        best_score = 0.0
        best_outline = region.outline
        for angle in range(15, 360, 15):
            rotation = cv.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv.warpAffine(template, rotation, template.shape[::-1])
            rotated_use = cv.warpAffine(use, rotation, use.shape[::-1], flags=cv.INTER_NEAREST)
            rotated_score, rotated_strength, match = compare_template(search, rotated, rotated_use)
            if rotated_strength is not None and rotated_strength >= 0.40 and rotated_score > best_score:
                best_score = rotated_score
                rotated_outline = cv.transform(local_outline.astype(np.float32), rotation)
                best_outline = np.rint(rotated_outline + search_origin + match).astype(np.int32)
        if best_score >= 0.78:
            return ("present", best_score, "Matched a rotated reference template."), best_outline
        score = max(score, best_score)
    return ("uncertain", score, "Photo edges differ from the reference."), region.outline


def exposed_surface(region, gray, reference_gray):
    x, y, width, height = region.bounds
    margin = max(4, max(width, height) // 3)
    top, left = max(0, y - margin), max(0, x - margin)
    surround = reference_gray[top:y + height + margin, left:x + width + margin]
    border = np.ones(surround.shape, dtype=bool)
    border[y - top:y - top + height, x - left:x - left + width] = False
    expected_level = float(np.median(surround[border]))
    observed = gray[y:y + height, x:x + width]
    observed_level = float(np.median(observed[region.pixels != 0]))
    # Reject a dark or bright cover that looks unlike the exposed panel.
    return abs(observed_level - expected_level) <= 32


def fastener_features(region, gray):
    x, y, width, height = region.bounds
    left, top = x - width // 2, y - height // 2
    right, bottom = left + 2 * width, top + 2 * height
    if left < 0 or top < 0 or right > gray.shape[1] or bottom > gray.shape[0]:
        return None

    chip = cv.resize(gray[top:bottom, left:right], (128, 128), interpolation=cv.INTER_LINEAR)
    chip = cv.GaussianBlur(chip, (5, 5), 0.85)
    yy, xx = np.ogrid[:128, :128]
    radius = np.hypot(xx - 63.5, yy - 63.5) / 32
    center = float(np.median(chip[radius < 0.35]))
    inner = chip[radius < 0.70]
    ring = chip[(radius >= 0.85) & (radius < 1.15)]
    nearby = chip[(radius >= 1.35) & (radius < 1.8)]
    highlight = np.percentile(ring, 90) - np.percentile(nearby, 90)
    recess = float(np.median(ring)) - center
    texture = np.percentile(inner, 90) - np.percentile(inner, 10)
    return np.array([highlight, recess, texture])


def classify_fastener(features, model):
    normalized = (features - model["mean"]) / model["scale"]
    score = float(normalized @ model["weights"] + model["bias"])
    if score > model["margin"]:
        return "present", score
    highlight, recess, texture = features
    exposed = recess >= 4 or (highlight <= -7 and texture <= 6)
    if score < -model["margin"] and exposed:
        return "absent", score
    return "uncertain", score


def metal_fastener_evidence(region, gray, model):
    features = fastener_features(region, gray)
    if features is None:
        return "uncertain", None, "The fastener neighborhood is outside the frame."
    status, score = classify_fastener(features, model)
    evidence = {
        "present": "Trained crop classifier found fastener features.",
        "absent": "Trained crop classifier found a visible empty slot.",
        "uncertain": "The crop does not clearly show a fastener or a visible empty slot.",
    }
    return status, score, evidence[status]


def contour_evidence(region, distances):
    perimeter = np.zeros(distances.shape, dtype=np.uint8)
    cv.drawContours(perimeter, [region.outline], -1, 255, 1)
    tolerance = max(3, round(distances.shape[1] * 0.004))
    coverage = float(np.mean(distances[perimeter != 0] <= tolerance))
    if coverage >= 0.70:
        return "present", coverage, "CAD perimeter supported by photo edges."
    return "uncertain", coverage, "Insufficient support for the CAD perimeter."


def side_fastener_evidence(region, body, photo):
    _, y, width, height = region.bounds
    body_x, body_y, _, body_height = body.bounds
    top = max(body_y, y - height // 2)
    bottom = min(body_y + body_height, y + height + height // 2)
    rows = np.arange(top, bottom)
    wall = body_x + np.argmax(body.pixels[rows - body_y] > 0, axis=1)
    flanks = (rows < y - height // 7) | (rows >= y + height + height // 7)
    if not flanks.any() or wall.min() < 8 or wall.max() + 8 >= photo.shape[1]:
        return ("uncertain", None, "The side silhouette is out of view."), region.outline

    width = max(width, 6)
    left = max(0, int(wall.min()) - 3 * width - 8)
    right = min(photo.shape[1], int(wall.max()) + 2 * width + 8)
    crop = photo[top:bottom, left:right]
    lab = cv.cvtColor(crop, cv.COLOR_BGR2LAB)
    gradient_x = cv.Sobel(cv.GaussianBlur(lab, (5, 5), 0.9), cv.CV_32F, 1, 0)
    offsets = np.arange(-8, 9)
    edge_strength = np.linalg.norm(
        gradient_x[np.arange(len(rows))[:, None], wall[:, None] - left + offsets], axis=2
    )
    flank_strength = edge_strength[flanks].max(axis=1)
    if np.median(flank_strength) < 35:
        return ("uncertain", None, "The exposed enclosure edge is too weak."), region.outline
    shift = round(float(np.median(offsets[np.argmax(edge_strength[flanks], axis=1)])))
    wall += shift

    dx = np.arange(left, right)[None, :] - wall[:, None]
    near_slot = (rows[:, None] >= y - height // 6) & (rows[:, None] < y + height + height // 6)
    seeds = np.where(dx >= -width, cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
    seeds[dx >= max(4, width // 2)] = cv.GC_FGD
    seeds[(dx <= -2 * width) | (~near_slot & (dx <= -3))] = cv.GC_BGD
    if np.count_nonzero(seeds == cv.GC_FGD) < 5 or np.count_nonzero(seeds == cv.GC_BGD) < 5:
        return ("uncertain", None, "Too little foreground or background for silhouette fitting."), region.outline

    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros((1, 65), dtype=np.float64)
    cv.setRNGSeed(13)
    cv.grabCut(crop, seeds, None, background, foreground, 3, cv.GC_INIT_WITH_MASK)

    expected_outline = region.outline + np.array([shift, 0], dtype=np.int32)
    expected = np.zeros(seeds.shape, dtype=np.uint8)
    cv.drawContours(expected, [expected_outline - np.array([left, top])], -1, 1, cv.FILLED)
    tip = (expected != 0) & (dx <= -3)
    if np.count_nonzero(tip) < 8:
        return ("uncertain", None, "Too little of the CAD side projection is exposed."), expected_outline

    foreground_pixels = seeds % 2 != 0
    _, components = cv.connectedComponents((foreground_pixels & near_slot).astype(np.uint8))
    tip_labels = np.bincount(components[tip])
    coverage = 0.0
    if tip_labels.size > 1:
        component = 1 + np.argmax(tip_labels[1:])
        coverage = float(tip_labels[component] / tip_labels.sum())
        if coverage >= 0.55:
            member = components == component
            if not np.any(member & (seeds == cv.GC_FGD)):
                return ("uncertain", coverage, "Foreground at the slot is detached from the wall."), expected_outline
            protrusion = (member & (dx <= -2)).astype(np.uint8)
            contours = cv.findContours(protrusion, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
            outline = max(contours, key=cv.contourArea)
            return ("present", coverage, "A connected photo silhouette protrudes from the wall."), (
                outline + np.array([left, top], dtype=np.int32)
            )
    foreground_fraction = float(np.mean(foreground_pixels[tip]))
    if foreground_fraction <= 0.12:
        return ("absent", foreground_fraction, "Visible background fills the projected side slot."), expected_outline
    return ("uncertain", coverage, "The side projection has insufficient silhouette evidence."), expected_outline


def inspect_case(case_dir, photo_path, output):
    parts = read_parts(case_dir / "0000.json")
    profile = json.loads((case_dir / "inspection.json").read_text(encoding="utf-8-sig"))
    methods = {}
    for method, ids in profile["methods"].items():
        if method not in {"reference", "metal_fastener", "contour", "side_fastener"}:
            raise ValueError(f"Unknown inspection method: {method}")
        for part_id in ids:
            if part_id not in parts or part_id in methods:
                raise ValueError(f"Invalid or repeated profile ID: {part_id}")
            methods[part_id] = method

    mask = read_image(case_dir / "Mask_00_00.bmp", cv.IMREAD_COLOR)
    cad = read_image(case_dir / "FG_00.png", cv.IMREAD_COLOR)
    photo = read_image(photo_path, cv.IMREAD_COLOR)
    if mask.shape != cad.shape or cad.shape != photo.shape:
        raise ValueError("CAD, mask, and photo must have the same native resolution.")
    height, width = photo.shape[:2]
    scale = min(1.0, 1300 / width)
    size = (round(width * scale), round(height * scale))
    cad_view = cv.resize(cad, size, interpolation=cv.INTER_AREA)
    photo_view = cv.resize(photo, size, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(photo_view, cv.COLOR_BGR2GRAY)
    if "metal_fastener" in methods.values():
        model_path = Path(__file__).with_name("fastener_model.json")
        fastener_model = json.loads(model_path.read_text(encoding="utf-8"))

    if "reference" in methods.values():
        reference = read_image(case_dir / profile["reference"], cv.IMREAD_GRAYSCALE)
        if reference.shape != (height, width):
            raise ValueError("Reference photo must have the same native resolution.")
        reference_gray = cv.resize(reference, size, interpolation=cv.INTER_AREA)
        reference_gradient = gradient(reference_gray)
        observed_gradient = gradient(gray)
    edges = cv.Canny(cv.GaussianBlur(gray, (5, 5), 0.9), 20, 65)
    distance_to_edge = cv.distanceTransform(cv.bitwise_not(edges), cv.DIST_L2, 5)
    stencil = mask[:, :, 2]
    pixel_counts = cv.calcHist([mask], [2], None, [256], [0, 256]).ravel()
    regions = {part_id: extract_region(stencil, part_id, size) for part_id in parts}
    anchor = regions.get(profile["alignment_anchor"])
    if anchor is None:
        raise ValueError("The alignment anchor has no reliable CAD region.")
    aligned = contour_evidence(anchor, distance_to_edge)[0] == "present"
    rotatable = set(profile.get("rotatable", []))

    rows = []
    marks = []
    for part_id, name in sorted(parts.items()):
        region = regions[part_id]
        method = methods.get(part_id)
        photo_outline = region.outline if region is not None else None
        if region is None:
            evidence = ("The mask has no pixels for this ID in this view."
                        if pixel_counts[part_id] == 0
                        else "Only boundary pixels or fragments are available for this ID.")
            result = ("not inspectable", None, evidence)
        elif not aligned:
            result = ("uncertain", None, "Assembly outline does not align with this CAD view.")
        elif method == "reference":
            result, photo_outline = template_evidence(
                region, observed_gradient, reference_gradient, part_id in rotatable
            )
            if result[0] == "absent" and not exposed_surface(region, gray, reference_gray):
                result = ("uncertain", result[1], "The expected mounting surface may be obscured.")
        elif method == "metal_fastener":
            result = metal_fastener_evidence(region, gray, fastener_model)
        elif method == "side_fastener":
            result, photo_outline = side_fastener_evidence(region, anchor, photo_view)
        elif method == "contour":
            result = contour_evidence(region, distance_to_edge)
        else:
            result = ("uncertain", None, "Visible CAD region has no validated detector.")
        status, score, evidence = result
        rows.append((part_id, name, status, "" if score is None else f"{score:.3f}", evidence))
        if region is not None:
            marks.append((part_id, status, region.outline, photo_outline))

    render(cad_view, photo_view, marks, aligned, output)
    with (output / "parts.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(CSV_FIELDS)
        writer.writerows(rows)
    return Counter(row[2] for row in rows)


def draw_dashed_contour(image, contour, color):
    points = np.concatenate((contour[:, 0, :], contour[:1, 0, :]))
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    offsets = np.concatenate(([0.0], np.cumsum(lengths)))
    samples = np.union1d(np.arange(0.0, offsets[-1], 6.0), offsets)
    xs = np.rint(np.interp(samples, offsets, points[:, 0])).astype(int)
    ys = np.rint(np.interp(samples, offsets, points[:, 1])).astype(int)
    for index in np.flatnonzero((samples[:-1] // 6) % 2 == 0):
        cv.line(image, (xs[index], ys[index]), (xs[index + 1], ys[index + 1]),
                color, 2, cv.LINE_AA)


def paint_marks(image, marks, is_photo):
    for _, status, outline in marks:
        color = COLORS[status]
        if is_photo and status == "absent":
            draw_dashed_contour(image, outline, color)
        else:
            cv.drawContours(image, [outline], -1, color, 2, cv.LINE_AA)

    occupied = []
    for part_id, status, outline in marks:
        x, y, width, height = cv.boundingRect(outline)
        label = str(part_id)
        (text_width, text_height), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.53, 1)
        center = (x + width // 2, y + height // 2)
        label_x = min(image.shape[1] - text_width - 5, x + width + 7)
        label_y = max(text_height + 5, center[1])
        while any(abs(label_y - used_y) < 19 and abs(label_x - used_x) < 32
                  for used_x, used_y in occupied):
            label_y += 19
        label_y = min(image.shape[0] - 5, label_y)
        occupied.append((label_x, label_y))
        color = COLORS[status]
        cv.line(image, (x + width, center[1]), (label_x, label_y - 4), color, 1, cv.LINE_AA)
        cv.rectangle(image, (label_x - 2, label_y - text_height - 3),
                     (label_x + text_width + 3, label_y + 4), (23, 23, 23), cv.FILLED)
        cv.putText(image, label, (label_x, label_y), cv.FONT_HERSHEY_SIMPLEX, 0.53, color, 1, cv.LINE_AA)


def render(cad, photo, marks, aligned, output):
    paint_marks(cad, [(part_id, status, cad_outline) for part_id, status, cad_outline, _ in marks],
                is_photo=False)
    if aligned:
        paint_marks(photo, [(part_id, status, photo_outline) for part_id, status, _, photo_outline in marks],
                    is_photo=True)
    height, width = photo.shape[:2]
    canvas = np.full((height + 100, 2 * width + 8, 3), 25, dtype=np.uint8)
    canvas[50:50 + height, :width] = cad
    canvas[50:50 + height, width + 8:] = photo
    font = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(canvas, "CAD reference", (14, 33), font, 0.83, (235, 235, 235), 2, cv.LINE_AA)
    title = "Real inspection photo" if aligned else "Real inspection photo | alignment failed"
    cv.putText(canvas, title, (width + 22, 33), font, 0.83,
               (235, 235, 235), 2, cv.LINE_AA)
    label_x = 14
    for status, text in [
        ("present", "Present"),
        ("absent", "Absent at expected location"),
        ("uncertain", "Uncertain"),
    ]:
        cv.putText(canvas, text, (label_x, height + 81), font, 0.62, COLORS[status], 1, cv.LINE_AA)
        label_x += cv.getTextSize(text, font, 0.62, 1)[0][0] + 30
    cv.putText(canvas, "Labels are stencil IDs from parts.csv", (label_x, height + 81),
               font, 0.62, (235, 235, 235), 1, cv.LINE_AA)
    output.mkdir(parents=True, exist_ok=True)
    encoded, jpeg = cv.imencode(".jpg", canvas, [cv.IMWRITE_JPEG_QUALITY, 92])
    if not encoded:
        raise ValueError("Could not encode the inspection overlay.")
    (output / "overlay.jpg").write_bytes(jpeg.tobytes())


def main():
    parser = argparse.ArgumentParser(description="Inspect expected CAD parts in a same-view photo.")
    parser.add_argument("case", type=Path, help="Directory with the CAD, mask, JSON map, and profile.")
    parser.add_argument("--photo", type=Path, default=Path("BG_00.png"),
                        help="Photo path, relative to the case directory unless absolute.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the overlay and CSV.")
    args = parser.parse_args()
    try:
        counts = inspect_case(args.case, args.case / args.photo, args.output)
    except (OSError, ValueError, KeyError, TypeError, cv.error) as error:
        parser.exit(1, f"Inspection failed: {error}\n")
    print(", ".join(f"{counts[status]} {status}" for status in (
        "present", "absent", "uncertain", "not inspectable"
    )))
    print(f"Reports saved to {args.output}")


if __name__ == "__main__":
    main()
