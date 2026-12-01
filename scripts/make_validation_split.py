#!/usr/bin/env python3
"""Freeze a grouped 80/20 split of the public analog-gauge images."""

import argparse
import csv
import hashlib
import math
import random
import shutil
import tempfile
from collections import defaultdict
from itertools import chain
from pathlib import Path

from score import FIELDS, read_labels

PROJECT = Path(__file__).resolve().parents[1]
REVIEWED_GROUPS = Path(__file__).with_name("validation_groups.csv")
SEED = 42
VALIDATION_FRACTION = 0.20


def group_photos(fingerprints):
    """Put exact duplicates and visually reviewed variants in the same group."""
    by_hash = defaultdict(list)
    for name, fingerprint in fingerprints.items():
        by_hash[fingerprint].append(name)

    by_scene = defaultdict(list)
    with REVIEWED_GROUPS.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            name = row["filename"]
            if name not in fingerprints:
                raise ValueError(f"Reviewed group refers to a missing photo: {name}")
            by_scene[row["group"]].append(name)

    # Link each group to its first photo. Walking these links also handles
    # overlaps, such as one variant with a byte-identical copy elsewhere.
    neighbors = {name: set() for name in fingerprints}
    for first, *related in chain(by_hash.values(), by_scene.values()):
        neighbors[first].update(related)
        for name in related:
            neighbors[name].add(first)

    groups = []
    seen = set()
    for name in sorted(neighbors):
        if name in seen:
            continue
        pending = [name]
        seen.add(name)
        group = []
        while pending:
            current = pending.pop()
            group.append(current)
            unseen = neighbors[current] - seen
            seen.update(unseen)
            pending.extend(unseen)
        groups.append(sorted(group))
    return groups


def validation_names(groups, photo_count):
    """Shuffle whole groups, then fill the target without breaking any group."""
    target = round(photo_count * VALIDATION_FRACTION)
    shuffled = groups.copy()
    random.Random(SEED).shuffle(shuffled)
    selected = set()
    for group in shuffled:
        if len(selected) + len(group) <= target:
            selected.update(group)
        if len(selected) == target:
            break
    if not selected:
        raise ValueError("Could not select a whole group for validation.")
    return selected


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        writer.writerows(rows)


def prepare_split(data_dir, output_dir):
    photos = {
        path.name: path
        for path in (data_dir / "사진").iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg"}
    }
    labels = read_labels(data_dir / "라벨링.csv")
    if photos.keys() != labels.keys():
        missing_photos = sorted(labels.keys() - photos.keys())[:5]
        missing_labels = sorted(photos.keys() - labels.keys())[:5]
        raise ValueError(
            f"Photos and labels do not match. Missing photos: {missing_photos}. "
            f"Missing labels: {missing_labels}."
        )
    for name, (low, high, value) in labels.items():
        if not all(map(math.isfinite, (low, high, value))) or high <= low:
            raise ValueError(f"Invalid label or scale span for {name}.")

    fingerprints = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in photos.items()
    }
    groups = group_photos(fingerprints)
    validation = validation_names(groups, len(photos))
    group_ids = {name: group[0] for group in groups for name in group}
    training = sorted(photos.keys() - validation)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Stage the files so an interrupted copy cannot leave a partial split.
    with tempfile.TemporaryDirectory(prefix=".validation-", dir=output_dir.parent) as temp:
        staged = Path(temp) / "split"
        images = staged / "val_images"
        images.mkdir(parents=True)
        for name in sorted(validation):
            shutil.copyfile(photos[name], images / name)

        write_csv(
            staged / "split.csv",
            ("filename", "split", "group", "sha256"),
            (
                (name, "val" if name in validation else "train", group_ids[name], fingerprints[name])
                for name in sorted(photos)
            ),
        )
        for filename, names in (
            ("train_labels.csv", training),
            ("val_labels.csv", sorted(validation)),
        ):
            write_csv(staged / filename, ("filename", *FIELDS), ((name, *labels[name]) for name in names))

        staged.rename(output_dir)

    validation_groups = {group_ids[name] for name in validation}
    print(f"Seed {SEED}. Target validation share {VALIDATION_FRACTION:.0%}.")
    print(f"Training: {len(training)} photos in {len(groups) - len(validation_groups)} groups.")
    print(f"Validation: {len(validation)} photos in {len(validation_groups)} groups.")
    print(f"Frozen split: {output_dir / 'split.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT.parent / "아날로그계기_ver3",
        help="Public dataset directory containing 사진/ and 라벨링.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT / "dataset" / "validation",
        help="Directory for the frozen manifest, split labels, and validation photos.",
    )
    args = parser.parse_args()

    if (args.output_dir / "split.csv").is_file():
        print(f"Split already frozen at {args.output_dir / 'split.csv'}. Reusing it.")
        return
    if args.output_dir.exists():
        parser.error(f"Choose a new output directory. This one already exists: {args.output_dir}")
    try:
        prepare_split(args.data_dir, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
