import pytest
import numpy as np

from coin_data import load_coin_examples
from coin_evaluation import evaluate_coin_result, evaluate_image
from diff_finder import (
	MIN_BOX_IOU,
	DifferenceBox,
	draw_difference_circles,
	evaluate_difference_boxes,
	find_difference_at,
	load_difference_examples,
	remaining_game_seconds,
)


@pytest.mark.parametrize("example", load_coin_examples(), ids=lambda example: example.filename)
def test_coin_example_matches_answers(example):
	result = evaluate_image(example)

	assert result.passed, "; ".join(result.issues)
	assert result.actual_counts == (example.n_10, example.n_50, example.n_100, example.n_500)
	assert result.detected_count == example.count
	assert result.detected_total == example.total_won


def test_coin_evaluator_rejects_wrong_denominations():
	example = load_coin_examples()[0]
	result = evaluate_coin_result(example, [10] * example.count)

	assert not result.passed
	assert result.actual_counts != (example.n_10, example.n_50, example.n_100, example.n_500)
	assert result.detected_total != example.total_won


@pytest.mark.parametrize("example", load_difference_examples(), ids=lambda example: example.pair)
def test_difference_pair_matches_answer_boxes(example):
	import cv2

	image_a = cv2.imread(str(example.image_a_path))
	image_b = cv2.imread(str(example.image_b_path))
	from diff_finder import detect_difference_boxes

	detected_boxes = detect_difference_boxes(image_a, image_b)
	passed, matches = evaluate_difference_boxes(example.expected_boxes, detected_boxes)

	assert len(detected_boxes) == example.expected_count
	assert passed
	assert len(matches) == example.expected_count
	assert all(overlap >= MIN_BOX_IOU for _, _, overlap in matches)


def test_difference_evaluator_rejects_missing_region():
	expected = (DifferenceBox(10, 10, 20, 20), DifferenceBox(50, 50, 20, 20))
	passed, matches = evaluate_difference_boxes(expected, [expected[0]])

	assert not passed
	assert matches == ()


def test_click_hit_testing_uses_half_open_box_edges():
	box = DifferenceBox(10, 10, 20, 20)

	assert find_difference_at(10, 10, [box]) == 0
	assert find_difference_at(29, 29, [box]) == 0
	assert find_difference_at(30, 30, [box]) is None
	assert find_difference_at(9, 10, [box]) is None


def test_found_difference_is_marked_with_green_circle():
	image = np.zeros((80, 80, 3), dtype=np.uint8)
	box = DifferenceBox(20, 20, 20, 20)

	annotated = draw_difference_circles(image, [box], {0})

	assert tuple(annotated[30, 50]) == (0, 180, 0)
	assert not np.any(image)


def test_timeout_reveals_unfound_difference_with_red_circle():
	image = np.zeros((80, 80, 3), dtype=np.uint8)
	box = DifferenceBox(20, 20, 20, 20)

	annotated = draw_difference_circles(image, [box], set(), reveal_unfound=True)

	assert tuple(annotated[30, 50]) == (0, 0, 220)


def test_game_countdown_runs_and_freezes_at_finish():
	assert remaining_game_seconds(100.0, 112.0, 60) == 48
	assert remaining_game_seconds(100.0, 130.0, 60, finished_at=112.0) == 48
	assert remaining_game_seconds(100.0, 170.0, 60, finished_at=160.0) == 0