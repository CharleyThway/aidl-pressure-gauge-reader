"""Locate a dial, normalize its ellipse, and estimate its needle direction."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

DIAL_SIZE = 512
CENTER = DIAL_SIZE / 2
RADIUS = 236
ANGLES = np.arange(720, dtype=np.float32) / 2
RADII = np.linspace(0.16, 0.88, 73, dtype=np.float32)
PHASE = np.deg2rad(ANGLES + 90)
DIRECTIONS = np.column_stack((np.cos(PHASE), np.sin(PHASE)))
RAY_X = CENTER + RADIUS * DIRECTIONS[:, 0, None] * RADII
RAY_Y = CENTER + RADIUS * DIRECTIONS[:, 1, None] * RADII

DIAL_Y, DIAL_X = np.indices((DIAL_SIZE, DIAL_SIZE), dtype=np.float32)
DIAL_X = (DIAL_X - CENTER) / RADIUS
DIAL_Y = (DIAL_Y - CENTER) / RADIUS
DIAL_DISTANCE = np.hypot(DIAL_X, DIAL_Y)


@dataclass(frozen=True)
class Ellipse:
    x: float
    y: float
    rx: float
    ry: float
    tilt: float

    def transform(self):
        cosine, sine = math.cos(self.tilt), math.sin(self.tilt)
        basis = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float32)
        return (basis * [self.rx, self.ry]) @ basis.T


def angle_at(x, y):
    """Clockwise angle in degrees with 0 at 6 o'clock."""
    return (math.degrees(math.atan2(y - CENTER, x - CENTER)) - 90) % 360


def point_at(angle, radius):
    phase = math.radians(angle + 90)
    return (
        round(CENTER + RADIUS * radius * math.cos(phase)),
        round(CENTER + RADIUS * radius * math.sin(phase)),
    )


def ellipse_candidates(gray, edges):
    short_side = min(gray.shape)
    min_radius = max(15, round(short_side * 0.105))
    max_radius = round(short_side * 0.60)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if len(contour) < 16 or cv2.arcLength(contour, True) < 3 * min_radius:
            continue
        (cx, cy), (width, height), degrees = cv2.fitEllipse(contour)
        rx, ry = width / 2, height / 2
        if min(rx, ry) >= min_radius and max(rx, ry) <= max_radius and min(rx, ry) >= 0.56 * max(rx, ry):
            yield Ellipse(cx, cy, rx, ry, math.radians(degrees))

    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.25, minDist=short_side * 0.14,
        param1=120, param2=28, minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is not None:
        for cx, cy, radius in circles[0]:
            yield Ellipse(float(cx), float(cy), float(radius), float(radius), 0.0)


def dial_crop(photo):
    """Estimate the rim on a small image and sample the original into a circle."""
    height, width = photo.shape[:2]
    shrink = min(1.0, 640 / max(height, width))
    small = cv2.resize(photo, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    gray = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 5)
    edges = cv2.Canny(gray, 55, 125)
    edge_mask = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8))
    height, width = gray.shape
    short_side = min(height, width)
    directions = DIRECTIONS[::5]
    best, best_score = None, 0.0

    for candidate in ellipse_candidates(gray, edges):
        rim = directions @ candidate.transform()
        xs = np.rint(candidate.x + rim[:, 0]).astype(int)
        ys = np.rint(candidate.y + rim[:, 1]).astype(int)
        visible = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
        if visible.mean() < 0.72:
            continue
        covered = np.zeros(len(directions), dtype=bool)
        covered[visible] = edge_mask[ys[visible], xs[visible]] != 0
        coverage = covered.mean()
        if coverage < 0.24:
            continue
        # Resist small round lettering and prefer a rim with evidence on all sides.
        weakest_quarter = covered.reshape(4, -1).mean(axis=1).min()
        size = min(candidate.rx, candidate.ry) / short_side
        eccentricity = 1 - min(candidate.rx, candidate.ry) / max(candidate.rx, candidate.ry)
        offset = math.hypot(candidate.x / width - 0.5, candidate.y / height - 0.5)
        score = coverage + 0.30 * weakest_quarter + 0.55 * size - 0.18 * eccentricity - 0.38 * offset
        if score > best_score:
            best, best_score = candidate, score

    if best is None:
        radius = short_side * 0.46
        best = Ellipse(width / 2, height / 2, radius, radius, 0.0)
    matrix = best.transform()
    map_x = (best.x + matrix[0, 0] * DIAL_X + matrix[0, 1] * DIAL_Y) / shrink
    map_y = (best.y + matrix[1, 0] * DIAL_X + matrix[1, 1] * DIAL_Y) / shrink
    return cv2.remap(
        photo, map_x.astype(np.float32), map_y.astype(np.float32),
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )


def needle_angle(dial):
    """Look for contrast that persists from the hub toward the tick marks."""
    gray = cv2.cvtColor(dial, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if np.median(gray[DIAL_DISTANCE < 0.70]) < 95:
        gray = 255 - gray

    blue, green, red = np.moveaxis(dial.astype(np.float32), -1, 0)
    # A red pointer can be distinct even when its luminance matches the face.
    red_ink = np.maximum(0, red - np.maximum(green, blue))
    signal = cv2.remap(gray - 0.28 * red_ink, RAY_X, RAY_Y, cv2.INTER_LINEAR)
    shoulder = sum(np.roll(signal, offset, axis=0) for offset in (-18, -11, 11, 18)) / 4
    contrast = np.clip(shoulder - signal, 0, 100)

    # A pointer crosses consecutive bands. A printed number only covers one band.
    inner = contrast[:, (RADII >= 0.23) & (RADII < 0.43)].mean(axis=1)
    middle = contrast[:, (RADII >= 0.43) & (RADII < 0.63)].mean(axis=1)
    outer = contrast[:, (RADII >= 0.63) & (RADII < 0.79)].mean(axis=1)
    quality = 0.20 * inner + 0.36 * middle + 0.20 * outer + 0.24 * np.minimum(middle, outer)
    quality = (np.roll(quality, -1) + 2 * quality + np.roll(quality, 1)) / 4
    best = int(quality.argmax())
    if quality[best] < 7 or middle[best] < 7:
        return None
    return float(ANGLES[best])
