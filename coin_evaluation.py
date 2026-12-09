import sys
from collections import Counter
from dataclasses import dataclass

import cv2

from coin_data import CoinExample, load_coin_examples
from coin_detector import classify_coin, detect_coin_candidates


DENOMINATIONS = (10, 50, 100, 500)


@dataclass(frozen=True)
class CoinEvaluation:
    passed: bool
    actual_counts: tuple[int, int, int, int]
    detected_count: int
    detected_total: int
    unknown_count: int
    issues: tuple[str, ...]


def evaluate_coin_result(example: CoinExample, denominations: list[int | None]) -> CoinEvaluation:
    valid_values = set(DENOMINATIONS)
    valid_predictions = [value for value in denominations if value in valid_values]
    counts = Counter(valid_predictions)
    actual_counts = tuple(counts[value] for value in DENOMINATIONS)
    expected_counts = (example.n_10, example.n_50, example.n_100, example.n_500)
    unknown_count = len(denominations) - len(valid_predictions)
    detected_total = sum(valid_predictions)
    issues = []

    for denomination, expected, actual in zip(DENOMINATIONS, expected_counts, actual_counts):
        if expected != actual:
            issues.append(f"{denomination}원: 기대 {expected}개, 결과 {actual}개")
    if len(denominations) != example.count:
        issues.append(f"검출 동전 수: 기대 {example.count}개, 결과 {len(denominations)}개")
    if unknown_count:
        issues.append(f"분류 불확실: {unknown_count}개 후보")
    if detected_total != example.total_won:
        issues.append(f"합계 금액: 기대 {example.total_won}원, 결과 {detected_total}원")

    return CoinEvaluation(
        passed=not issues,
        actual_counts=actual_counts,
        detected_count=len(denominations),
        detected_total=detected_total,
        unknown_count=unknown_count,
        issues=tuple(issues),
    )


def evaluate_image(example: CoinExample) -> CoinEvaluation:
    image = cv2.imread(str(example.image_path))
    if image is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {example.image_path}")
    candidates = detect_coin_candidates(image)
    denominations = [classify_coin(image, candidate) for candidate in candidates]
    return evaluate_coin_result(example, denominations)


def main() -> int:
    all_passed = True
    for example in load_coin_examples():
        result = evaluate_image(example)
        state = "통과" if result.passed else "실패"
        print(
            f"{state} {example.filename}: "
            f"10·50·100·500원={result.actual_counts}, "
            f"동전 수={result.detected_count}, 합계={result.detected_total}원"
        )
        for issue in result.issues:
            print(f"  - {issue}")
        all_passed = all_passed and result.passed
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())