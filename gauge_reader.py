"""Offline OCR and needle geometry for an analog pressure gauge."""

import csv
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from gauge_geometry import CENTER, DIAL_DISTANCE, RADIUS, angle_at, dial_crop, needle_angle, point_at

PA_PER_UNIT = {
    "bar": 100_000.0,
    "mbar": 100.0,
    "Pa": 1.0,
    "kPa": 1_000.0,
    "MPa": 1_000_000.0,
    "psi": 6_894.757293,
    "kgf/cm2": 98_066.5,
    "mmHg": 133.322,
    "cmHg": 1_333.22,
    "inHg": 3_386.389,
    "cmH2O": 98.0665,
    "mH2O": 9_806.65,
}
UNIT_PATTERNS = {
    "bar": r"\bbar\b",
    "mbar": r"\bm\s*bar\b",
    "Pa": r"\bpa\b",
    "kPa": r"\bk\s*pa\b",
    "MPa": r"\bm\s*pa\b",
    "psi": r"\bpsi\b|\blbf?\s*/\s*(?:sq\.?\s*)?in\b",
    "kgf/cm2": r"\bkgf?\s*[/·]?\s*cm\s*(?:\^?2|²)?",
    "mmHg": r"\bmm\s*hg\b",
    "cmHg": r"\bcm\s*hg\b",
    "inHg": r"\bin\s*hg\b",
    "cmH2O": r"\bcm\s*h[2₂]o\b",
    "mH2O": r"\bm\s*h[2₂]o\b",
}
STANDARD_PRESSURES = {
    0.1, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 1, 1.6, 2, 2.5, 3, 4, 5, 6,
    10, 12, 16, 20, 25, 30, 40, 50, 60, 100, 120, 160, 200, 250, 300, 400, 600,
    1_000, 1_600, 2_500, 4_000, 6_000,
}
PSI_PRESSURES = {
    2, 3, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 120, 150, 160, 200, 250, 300, 400,
    500, 600, 750, 800, 1_000, 1_500, 1_600, 2_000, 2_500, 3_000, 4_000, 5_000, 6_000,
    10_000, 15_000,
}
FALLBACK_MAX = {
    "bar": 10.0, "psi": 100.0, "MPa": 1.6, "kgf/cm2": 10.0, "mbar": 250.0,
}
NUMBER = re.compile(r"^[+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+)$")
STARTS, STOPS = [array.ravel() for array in np.meshgrid(
    np.arange(25, 66, 10), np.arange(295, 336, 10),
)]
ANGLE_PENALTY = (np.abs(STARTS - 45) + np.abs(STOPS - 315)) * 0.008


@dataclass(frozen=True)
class Word:
    text: str
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class Scale:
    low: float
    high: float
    unit: str
    start: float = 45.0
    stop: float = 315.0
    evidence: float = 0.0
    fallback: bool = False

    def pascals(self, angle):
        fraction = 0.0
        if angle is not None:
            # Take the nearest endpoint when the pointer sits outside the arc.
            midpoint = (self.start + self.stop) / 2
            unwrapped = midpoint + (angle - midpoint + 180) % 360 - 180
            fraction = min(1.0, max(0.0, (unwrapped - self.start) / (self.stop - self.start)))
        factor = PA_PER_UNIT[self.unit]
        reading = self.low + fraction * (self.high - self.low)
        return self.low * factor, self.high * factor, reading * factor


def parse_words(tsv):
    words = []
    for row in csv.DictReader(tsv.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        text = (row.get("text") or "").strip()
        if row["level"] == "5" and text:
            words.append(Word(
                text, int(row["left"]) + int(row["width"]) / 2,
                int(row["top"]) + int(row["height"]) / 2, float(row["conf"]),
            ))
    return words


def find_units(words):
    central = [
        word for word in words
        if word.confidence >= 18 and math.hypot(word.x - CENTER, word.y - CENTER) <= 0.78 * RADIUS
    ]
    text = " ".join(word.text for word in central)
    units = [unit for unit, pattern in UNIT_PATTERNS.items() if re.search(pattern, text, re.IGNORECASE)]
    # A split prefix such as "M Pa" also matches the standalone Pa rule.
    if "Pa" in units and ("MPa" in units or "kPa" in units):
        units.remove("Pa")
    if "mbar" in units and "bar" in units:
        units.remove("bar")
    return units


def scale_marks(words):
    marks = []
    for word in words:
        radius = math.hypot(word.x - CENTER, word.y - CENTER) / RADIUS
        angle = angle_at(word.x, word.y)
        text = word.text.strip("()[]:;\"'’“”").rstrip("°.,=+").replace("−", "-")
        if word.confidence >= 19 and 0.40 <= radius <= 0.94 and 12 <= angle <= 348 and NUMBER.fullmatch(text):
            # OCR often drops the decimal point from markings such as 0.4.
            if text.startswith("0") and len(text) > 1 and text[1:].isdigit():
                text = "0." + text[1:]
            value = float(text.replace(",", "."))
            if math.isfinite(value) and abs(value) <= 100_000_000:
                marks.append((value, angle, (0.42 + 0.0058 * word.confidence)))
    return marks


def pressure_ranges(marks, unit):
    if unit == "psi":
        maxima = PSI_PRESSURES.copy()
    elif unit == "MPa":
        maxima = {value for value in STANDARD_PRESSURES if value <= 600}
    else:
        maxima = STANDARD_PRESSURES.copy()
    if unit in {"Pa", "kPa", "mbar"}:
        maxima.update(value * 10 for value in STANDARD_PRESSURES)
    for value, angle, weight in marks:
        if value > 0 and 300 <= angle <= 330 and weight >= 0.83:
            maxima.add(value)
    ranges = [(0.0, high) for high in sorted(maxima)]
    for value, angle, _ in marks:
        if value < 0 and angle < 85:
            ranges.extend((value, high) for high in (0.0, *sorted(maxima)))
        if value > 0 and angle < 80:
            # Some dial faces display a positive offset at the start of the arc.
            ranges.extend((value, high) for high in sorted(maxima) if high > value)
    return ranges


def estimate_scale(words):
    units = find_units(words)
    marks = scale_marks(words)
    default_unit = units[0] if units else "bar"
    fallback = Scale(0.0, FALLBACK_MAX.get(default_unit, 100.0), default_unit, fallback=True)
    if not marks:
        return fallback

    numbers, angles, weights = np.asarray(marks).T
    unique_numbers = np.unique(numbers)
    best = fallback
    for unit in units or ["bar"]:
        for low, high in pressure_ranges(marks, unit):
            fractions = (numbers - low) / (high - low)
            valid = (fractions >= 0) & (fractions <= 1)
            predicted = STARTS[:, None] + (STOPS - STARTS)[:, None] * fractions
            error = np.abs(predicted - angles)
            agreement = np.maximum(0.0, 1.0 - (error / 21) ** 2)
            evidence = agreement * weights * valid
            # A zero alone cannot identify the range. Endpoints carry more weight.
            evidence *= 0.30 + 0.70 * fractions.clip(0, 1)
            deduplicated = [evidence[:, numbers == number].max(axis=1) for number in unique_numbers]
            score = np.sum(deduplicated, axis=0) - ANGLE_PENALTY
            if low != 0:
                score -= 0.33
                # An offset needs support at the lower endpoint and farther around the scale.
                lower_support = (evidence[:, numbers == low] > 0).any(axis=1)
                upper_support = (evidence[:, fractions >= 0.4] > 0).any(axis=1)
                score[~(lower_support & upper_support)] = 0
            if unit == "psi" and len(units) > 1:
                score -= 0.12
            if not units:
                score -= 0.21
            index = int(np.argmax(score))
            if score[index] > max(best.evidence, 0.49):
                best = Scale(low, high, unit, float(STARTS[index]), float(STOPS[index]), float(score[index]))
    return best


class GaugeReader:
    def __init__(self):
        tesseract = os.environ.get("TESSERACT_BIN", "tesseract")
        self.tesseract = shutil.which(tesseract)
        if self.tesseract is None:
            raise SystemExit("Tesseract was not found. Install Tesseract or set TESSERACT_BIN.")
        self.ocr_environment = {**os.environ, "OMP_THREAD_LIMIT": "1"}
        languages = subprocess.run(
            [self.tesseract, "--list-langs"], capture_output=True, text=True,
            env=self.ocr_environment, timeout=10, check=False,
        )
        if languages.returncode or "eng" not in languages.stdout.splitlines():
            raise SystemExit("Tesseract cannot find eng.traineddata. Check TESSDATA_PREFIX.")
        debug = os.environ.get("GAUGE_DEBUG_DIR")
        self.debug = Path(debug) if debug else None
        if self.debug:
            self.debug.mkdir(parents=True, exist_ok=True)
        cv2.setNumThreads(1)

    def ocr(self, gray):
        ok, encoded = cv2.imencode(".png", gray)
        if not ok:
            raise ValueError("Could not encode the dial crop for OCR.")
        result = subprocess.run(
            [self.tesseract, "stdin", "stdout", "-l", "eng", "--dpi", "200", "--psm", "11", "tsv"],
            input=encoded.tobytes(), capture_output=True, env=self.ocr_environment, timeout=8, check=False,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip())
        return parse_words(result.stdout.decode("utf-8", errors="replace"))

    def read(self, path):
        photo = cv2.imread(str(path))
        if photo is None or min(photo.shape[:2]) < 32:
            raise ValueError("Image is unreadable or too small.")
        dial = dial_crop(photo)
        gray = cv2.cvtColor(dial, cv2.COLOR_BGR2GRAY)
        if np.median(gray[DIAL_DISTANCE < 0.70]) < 95:
            gray = 255 - gray
        background = cv2.GaussianBlur(gray, (0, 0), 13)
        normalized = cv2.divide(gray, background, scale=230)
        normalized[DIAL_DISTANCE > 0.87] = 255
        words = self.ocr(normalized)
        scale = estimate_scale(words)
        if scale.fallback or not find_units(words):
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 39, 13,
            )
            binary[DIAL_DISTANCE > 0.87] = 255
            words += self.ocr(binary)
            scale = estimate_scale(words)
        angle = needle_angle(dial)
        values = scale.pascals(angle)
        if self.debug:
            self.save_debug(path, dial, words, scale, angle, values)
        return values

    def save_debug(self, path, dial, words, scale, angle, values):
        center = (int(CENTER), int(CENTER))
        cv2.circle(dial, center, RADIUS, (80, 190, 75), 1)
        for word in words:
            if word.confidence >= 20 and word.text.isascii():
                location = (int(word.x), int(word.y))
                cv2.circle(dial, location, 2, (255, 220, 0), -1)
                cv2.putText(dial, word.text, location, cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 0), 1)
        cv2.line(dial, center, point_at(scale.start, 0.94), (255, 150, 40), 2)
        cv2.line(dial, center, point_at(scale.stop, 0.94), (255, 150, 40), 2)
        if angle is not None:
            cv2.arrowedLine(dial, center, point_at(angle, 0.79), (30, 45, 250), 2, tipLength=0.12)
        cv2.rectangle(dial, (0, 0), (dial.shape[1], 47), (22, 22, 22), -1)
        reading = values[2] / PA_PER_UNIT[scale.unit]
        tag = " fallback" if scale.fallback else ""
        headline = f"{scale.low:g}..{scale.high:g} {scale.unit}{tag} | reading {reading:.3g}"
        cv2.putText(dial, headline, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (250, 250, 250), 1)
        angle_label = "missing" if angle is None else f"{angle:.1f} deg"
        cv2.putText(dial, f"Needle {angle_label} | scale evidence {scale.evidence:.2f}", (8, 39),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (250, 250, 250), 1)
        cv2.imwrite(str(self.debug / f"{path.stem}.jpg"), dial)
