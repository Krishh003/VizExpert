import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from inspect_parts import classify_fastener, extract_region, fastener_features, read_image


def load_examples(data):
    manifest = json.loads((data / "training_examples.json").read_text(encoding="utf-8"))
    features, labels, groups = [], [], []
    for case_name, photos in manifest.items():
        directory = data / case_name
        stencil = read_image(directory / "Mask_00_00.bmp", cv.IMREAD_COLOR)[:, :, 2]
        height, width = stencil.shape
        scale = min(1.0, 1300 / width)
        size = (round(width * scale), round(height * scale))
        for filename, selections in photos.items():
            photo = read_image(directory / filename, cv.IMREAD_COLOR)
            if photo.shape[:2] != stencil.shape:
                raise ValueError(f"Training photo dimensions differ from the stencil: {filename}")
            gray = cv.cvtColor(cv.resize(photo, size, interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY)
            for status, ids in selections.items():
                if status not in {"present", "absent"}:
                    raise ValueError(f"Unexpected training label: {status}")
                for part_id in ids:
                    region = extract_region(stencil, part_id, size)
                    sample = fastener_features(region, gray) if region is not None else None
                    if sample is None:
                        raise ValueError(f"Missing training crop: {case_name}, {filename}, ID {part_id}")
                    features.append(sample)
                    labels.append(status)
                    groups.append(f"{case_name}/{part_id}")
    return np.asarray(features), np.asarray(labels), np.asarray(groups)


def fit(features, labels):
    if set(labels) != {"present", "absent"}:
        raise ValueError("Training requires present and absent crops.")
    mean = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0), 1.0)
    design = np.column_stack((np.ones(len(features)), (features - mean) / scale))
    target = np.where(labels == "present", 1.0, -1.0)
    penalty = np.diag([0.0, 1.0, 1.0, 1.0])
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    return {
        "feature_names": ["rim_highlight", "recess_contrast", "interior_texture"],
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": coefficients[1:].tolist(),
        "bias": float(coefficients[0]),
        "margin": 0.12,
    }


def validate(features, labels, groups, description):
    print(f"{description}:")
    correct = 0
    for group in sorted(set(groups)):
        selected = groups == group
        model = fit(features[~selected], labels[~selected])
        for sample, expected in zip(features[selected], labels[selected]):
            predicted, score = classify_fastener(sample, model)
            correct += predicted == expected
            print(f"{group:>8}  {expected:>7}  ->  {predicted:<9}  {score:+.3f}")
    print(f"{description} agreement: {correct}/{len(labels)} crops.")
    return correct


def main():
    parser = argparse.ArgumentParser(description="Calibrate the front-fastener classifier from reviewed crops.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("fastener_model.json"))
    args = parser.parse_args()

    features, labels, groups = load_examples(args.data)
    slot_correct = validate(features, labels, groups, "Leave-one-slot-out")
    cases = np.asarray([group.split("/")[0] for group in groups])
    case_correct = validate(features, labels, cases, "Leave-one-case-out")

    model = fit(features, labels)
    model["training_crops"] = len(labels)
    model["holdout_mounting_slots"] = len(set(groups))
    model["holdout_correct"] = slot_correct
    model["case_holdout_correct"] = case_correct
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
