import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
DIFF_ANSWERS_CSV = PROJECT_ROOT / "sample_images" / "diff" / "answers.csv"
MIN_COMPONENT_AREA = 300
MIN_BOX_IOU = 0.5


@dataclass(frozen=True)
class DifferenceBox:
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class DifferenceExample:
    pair: str
    image_a_path: Path
    image_b_path: Path
    expected_count: int
    expected_boxes: tuple[DifferenceBox, ...]
    note: str


def _parse_boxes(value: str, pair: str) -> tuple[DifferenceBox, ...]:
    boxes = []
    try:
        for item in value.split(";"):
            x, y, width, height = (int(part) for part in item.split(","))
            if min(x, y, width, height) < 0 or width == 0 or height == 0:
                raise ValueError
            boxes.append(DifferenceBox(x, y, width, height))
    except ValueError as error:
        raise ValueError(f"{pair}의 boxes 값 형식이 올바르지 않습니다.") from error
    return tuple(boxes)


def load_difference_examples(csv_path: Path = DIFF_ANSWERS_CSV) -> list[DifferenceExample]:
    csv_path = Path(csv_path)
    examples = []
    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required_fields = {"pair", "n_diff", "boxes", "note"}
        missing_fields = required_fields - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(f"diff answers.csv에 필요한 열이 없습니다: {', '.join(sorted(missing_fields))}")

        for row_number, row in enumerate(reader, start=2):
            pair = row["pair"]
            try:
                expected_count = int(row["n_diff"])
            except ValueError as error:
                raise ValueError(f"answers.csv {row_number}행의 n_diff 값이 정수가 아닙니다.") from error
            if expected_count < 0:
                raise ValueError(f"answers.csv {row_number}행의 n_diff 값은 음수일 수 없습니다.")

            image_a_path = csv_path.parent / f"{pair}_a.png"
            image_b_path = csv_path.parent / f"{pair}_b.png"
            for image_path in (image_a_path, image_b_path):
                if not image_path.is_file():
                    raise FileNotFoundError(f"answers.csv {row_number}행의 이미지가 없습니다: {image_path}")

            expected_boxes = _parse_boxes(row["boxes"], pair)
            if len(expected_boxes) != expected_count:
                raise ValueError(f"{pair}의 n_diff와 boxes 개수가 다릅니다.")
            examples.append(
                DifferenceExample(
                    pair=pair,
                    image_a_path=image_a_path,
                    image_b_path=image_b_path,
                    expected_count=expected_count,
                    expected_boxes=expected_boxes,
                    note=row["note"],
                )
            )

    if not examples:
        raise ValueError("diff answers.csv에 예제 행이 없습니다.")
    return examples


def _align_if_needed(image_a: np.ndarray, image_b: np.ndarray) -> np.ndarray:
    if image_a.shape != image_b.shape:
        raise ValueError("비교할 두 이미지의 크기가 다릅니다.")

    gray_a = cv2.cvtColor(image_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(image_b, cv2.COLOR_BGR2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cv2.findTransformECC(
            gray_a.astype(np.float32) / 255,
            gray_b.astype(np.float32) / 255,
            warp,
            cv2.MOTION_EUCLIDEAN,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 500, 1e-8),
            None,
            5,
        )
    except cv2.error:
        return image_b

    aligned = cv2.warpAffine(
        image_b,
        warp,
        (image_a.shape[1], image_a.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    before_error = float(cv2.absdiff(gray_a, gray_b).mean())
    after_error = float(cv2.absdiff(gray_a, cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)).mean())
    return aligned if after_error < before_error * 0.98 else image_b


def detect_difference_boxes(image_a: np.ndarray, image_b: np.ndarray) -> list[DifferenceBox]:
    if image_a is None or image_b is None:
        raise ValueError("비교할 이미지를 읽지 못했습니다.")
    aligned_b = _align_if_needed(image_a, image_b)
    color_difference = np.max(cv2.absdiff(image_a, aligned_b), axis=2).astype(np.uint8)
    _, mask = cv2.threshold(color_difference, 24, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = [
        DifferenceBox(x=int(x), y=int(y), width=int(width), height=int(height))
        for x, y, width, height, area in stats[1:component_count]
        if area >= MIN_COMPONENT_AREA
    ]
    return sorted(boxes, key=lambda box: (box.y, box.x))


def box_iou(first: DifferenceBox, second: DifferenceBox) -> float:
    left = max(first.x, second.x)
    top = max(first.y, second.y)
    right = min(first.x + first.width, second.x + second.width)
    bottom = min(first.y + first.height, second.y + second.height)
    intersection = max(0, right - left) * max(0, bottom - top)
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / union if union else 0.0


def find_difference_at(x: int, y: int, boxes: list[DifferenceBox]) -> int | None:
    for index, box in enumerate(boxes):
        if box.x <= x < box.x + box.width and box.y <= y < box.y + box.height:
            return index
    return None


def draw_difference_circles(
    image: np.ndarray,
    boxes: list[DifferenceBox],
    found: set[int],
    reveal_unfound: bool = False,
) -> np.ndarray:
    annotated = image.copy()
    for index, box in enumerate(boxes):
        is_found = index in found
        if not is_found and not reveal_unfound:
            continue
        center = (box.x + box.width // 2, box.y + box.height // 2)
        radius = math.ceil(math.hypot(box.width / 2, box.height / 2)) + 5
        color = (0, 180, 0) if is_found else (0, 0, 220)
        cv2.circle(annotated, center, radius, color, 3)
    return annotated


def remaining_game_seconds(
    started_at: float,
    now: float,
    duration: int,
    finished_at: float | None = None,
) -> int:
    clock_now = finished_at if finished_at is not None else now
    return max(0, duration - math.floor(clock_now - started_at))


def evaluate_difference_boxes(
    expected_boxes: tuple[DifferenceBox, ...],
    detected_boxes: list[DifferenceBox],
) -> tuple[bool, tuple[tuple[DifferenceBox, DifferenceBox, float], ...]]:
    if len(expected_boxes) != len(detected_boxes):
        return False, ()

    remaining = list(detected_boxes)
    matches = []
    for expected in expected_boxes:
        if not remaining:
            return False, tuple(matches)
        best_index = max(range(len(remaining)), key=lambda index: box_iou(expected, remaining[index]))
        detected = remaining.pop(best_index)
        matches.append((expected, detected, box_iou(expected, detected)))
    passed = all(overlap >= MIN_BOX_IOU for _, _, overlap in matches)
    return passed, tuple(matches)


def main() -> int:
    all_passed = True
    for example in load_difference_examples():
        image_a = cv2.imread(str(example.image_a_path))
        image_b = cv2.imread(str(example.image_b_path))
        detected_boxes = detect_difference_boxes(image_a, image_b)
        passed, overlaps = evaluate_difference_boxes(example.expected_boxes, detected_boxes)
        state = "통과" if passed else "실패"
        print(f"{state} {example.pair}: 차이 {len(detected_boxes)}/{example.expected_count}개")
        for expected, detected, overlap in overlaps:
            print(
                f"  검출=({detected.x},{detected.y},{detected.width},{detected.height}), "
                f"정답=({expected.x},{expected.y},{expected.width},{expected.height}), "
                f"IoU={overlap:.2f}"
            )
        all_passed = all_passed and passed
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())