from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CircleCandidate:
    x: int
    y: int
    radius: int


def detect_coin_candidates(image: np.ndarray) -> list[CircleCandidate]:
    if image.size == 0:
        raise ValueError("입력 이미지가 비어 있습니다.")

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("입력 이미지는 grayscale 또는 BGR 컬러 이미지여야 합니다.")

    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    blurred = cv2.GaussianBlur(enhanced, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=80,
        param1=100,
        param2=40,
        minRadius=45,
        maxRadius=135,
    )
    if circles is None:
        return []

    return [
        CircleCandidate(x=round(x), y=round(y), radius=round(radius))
        for x, y, radius in circles[0]
    ]


def classify_coin(image: np.ndarray, candidate: CircleCandidate) -> int | None:
    half_size = round(candidate.radius * 0.55)
    left = max(0, candidate.x - half_size)
    right = min(image.shape[1], candidate.x + half_size)
    top = max(0, candidate.y - half_size)
    bottom = min(image.shape[0], candidate.y + half_size)
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        return None

    hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    center_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    center = (candidate.x - left, candidate.y - top)
    cv2.circle(center_mask, center, max(1, round(candidate.radius * 0.35)), 255, -1)
    if np.median(hsv_crop[:, :, 1][center_mask > 0]) >= 60:
        return 10

    gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
    glyphs = sorted(
        (stat for stat in stats[1:] if stat[4] > candidate.radius * candidate.radius * 0.004),
        key=lambda stat: stat[0],
    )
    if len(glyphs) == 2:
        return 50
    if len(glyphs) != 3:
        return None

    first_glyph = glyphs[0]
    fill_ratio = first_glyph[4] / (first_glyph[2] * first_glyph[3])
    if fill_ratio < 0.54:
        return 100
    if fill_ratio > 0.57:
        return 500
    return None