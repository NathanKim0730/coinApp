from collections import Counter
import math
import time

import cv2
import numpy as np
import streamlit as st
from coin_data import load_coin_examples
from coin_detector import classify_coin, detect_coin_candidates
from coin_evaluation import evaluate_coin_result
from diff_finder import DifferenceBox, detect_difference_boxes, find_difference_at, load_difference_examples
from streamlit_image_coordinates import streamlit_image_coordinates


GAME_DURATION_SECONDS = 60
GAME_IMAGE_WIDTH = 320
GAME_IMAGE_HEIGHT = 240

st.set_page_config(page_title="한국 동전 합계")
st.title("한국 동전 합계")


def _draw_difference_circles(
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


def _render_coin_counter() -> None:
	input_mode = st.radio("사진 입력", ("예제", "파일 업로드", "카메라"), horizontal=True)
	selected_example = None

	if input_mode == "예제":
		examples = load_coin_examples()
		selected_example = st.selectbox(
			"예제 사진",
			examples,
			format_func=lambda example: example.filename,
		)
		image_bgr = cv2.imread(str(selected_example.image_path))
	elif input_mode == "파일 업로드":
		uploaded_file = st.file_uploader("동전 사진", type=("jpg", "jpeg", "png"))
		if uploaded_file is None:
			st.info("분석할 동전 사진을 선택하세요.")
			return
		image_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
		image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
	else:
		camera_photo = st.camera_input("동전 사진 촬영")
		if camera_photo is None:
			st.info("카메라로 동전 사진을 촬영하세요.")
			return
		image_bytes = np.frombuffer(camera_photo.getvalue(), dtype=np.uint8)
		image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

	if image_bgr is None:
		st.error("이미지를 읽을 수 없습니다. JPG 또는 PNG 사진을 선택해 주세요.")
		return

	candidates = detect_coin_candidates(image_bgr)
	denominations = [classify_coin(image_bgr, candidate) for candidate in candidates]
	detected_counts = Counter(denomination for denomination in denominations if denomination is not None)
	evaluation = evaluate_coin_result(selected_example, denominations) if selected_example else None
	annotated_image = image_bgr.copy()

	for candidate, denomination in zip(candidates, denominations):
		color = (0, 255, 0) if denomination is not None else (0, 165, 255)
		cv2.circle(annotated_image, (candidate.x, candidate.y), candidate.radius, color, 3)
		cv2.putText(
			annotated_image,
			f"{denomination or '?'}",
			(candidate.x - candidate.radius // 2, candidate.y - candidate.radius - 8),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.8,
			(0, 0, 255),
			2,
		)

	st.image(
		cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB),
		caption=(
			f"{selected_example.note} | 원 후보 {len(candidates)}개"
			if selected_example
			else f"원 후보 {len(candidates)}개"
		),
	)
	columns = st.columns(4)
	expected_counts = (
		(selected_example.n_10, selected_example.n_50, selected_example.n_100, selected_example.n_500)
		if selected_example
		else (None, None, None, None)
	)
	for column, denomination, expected, actual in zip(
		columns,
		("10원", "50원", "100원", "500원"),
		expected_counts,
		(detected_counts[d] for d in (10, 50, 100, 500)),
	):
		delta = f"정답 {expected}개" if expected is not None else None
		column.metric(denomination, f"{actual}개", delta=delta, delta_color="off")

	detected_total = sum(denomination * count for denomination, count in detected_counts.items())
	expected_count = selected_example.count if selected_example else None
	expected_total = selected_example.total_won if selected_example else None
	st.metric(
		"검출 동전 수",
		f"{len(candidates)}개",
		delta=f"정답 {expected_count}개" if expected_count is not None else None,
		delta_color="off",
	)
	st.metric(
		"예상 합계",
		f"{detected_total:,}원",
		delta=f"정답 {expected_total:,}원" if expected_total is not None else None,
		delta_color="off",
	)

	unknown_count = sum(denomination is None for denomination in denominations)
	if unknown_count:
		st.warning(f"권종을 분류하지 못한 후보가 {unknown_count}개 있습니다.")
	if evaluation is None:
		st.caption("사진은 이 로컬 앱의 메모리에서 처리하며 저장하지 않습니다. 사용자 사진은 정답 데이터가 없어 자동 채점되지 않습니다.")
	elif evaluation.passed:
		st.success("이 예제의 검출 결과가 정답과 일치합니다.")
	else:
		st.warning("검출 결과가 정답과 다릅니다.")
		for issue in evaluation.issues:
			st.caption(issue)


@st.fragment(run_every="1s")
def _render_difference_round(
	pair: str,
	image_a: np.ndarray,
	image_b: np.ndarray,
	detected_boxes: list[DifferenceBox],
	round_id: int,
) -> None:
	started_at = st.session_state.get("diff_game_started_at")
	finished = st.session_state.get("diff_game_finished", False)
	found = st.session_state.get("diff_game_found", set())
	feedback = st.session_state.get("diff_game_feedback")

	if not detected_boxes:
		st.warning("차이 후보를 찾지 못해 이 쌍은 게임을 시작할 수 없습니다.")
		return

	if started_at is not None and not finished:
		elapsed = time.monotonic() - started_at
		if elapsed >= GAME_DURATION_SECONDS:
			finished = True
			st.session_state.diff_game_finished = True
			st.session_state.diff_game_finished_at = started_at + GAME_DURATION_SECONDS
			st.session_state.diff_game_feedback = ("warning", "시간이 끝났습니다.")
			st.rerun()

	columns = st.columns(2)
	if finished:
		reveal = _draw_difference_circles(image_a, detected_boxes, found, reveal_unfound=True)
		columns[0].image(
			cv2.cvtColor(reveal, cv2.COLOR_BGR2RGB),
			caption=f"A 사진 | 검출 영역 {len(detected_boxes)}개",
			width=GAME_IMAGE_WIDTH,
		)
	else:
		annotated_a = _draw_difference_circles(image_a, detected_boxes, found)
		with columns[0]:
			click = streamlit_image_coordinates(
				cv2.cvtColor(annotated_a, cv2.COLOR_BGR2RGB),
				width=GAME_IMAGE_WIDTH,
				height=GAME_IMAGE_HEIGHT,
				key=f"diff-game-{pair}-{round_id}",
				cursor="crosshair",
			)
			st.caption("A 사진 | 차이가 있는 곳을 클릭")
		if click and started_at is not None and not finished:
			event_time = click.get("unix_time")
			if event_time != st.session_state.get("diff_game_last_event"):
				st.session_state.diff_game_last_event = event_time
				image_width = click.get("width") or GAME_IMAGE_WIDTH
				image_height = click.get("height") or GAME_IMAGE_HEIGHT
				x = round(click["x"] * image_a.shape[1] / image_width)
				y = round(click["y"] * image_a.shape[0] / image_height)
				box_index = find_difference_at(x, y, detected_boxes)
				if box_index is None:
					st.session_state.diff_game_feedback = ("error", "여기는 다른 곳이 아닙니다.")
				elif box_index in found:
					st.session_state.diff_game_feedback = ("info", "이미 찾은 차이입니다.")
				else:
					found.add(box_index)
					st.session_state.diff_game_found = found
					if len(found) == len(detected_boxes):
						st.session_state.diff_game_finished = True
						st.session_state.diff_game_finished_at = time.monotonic()
						st.session_state.diff_game_feedback = ("success", "모든 차이를 찾았습니다!")
						st.rerun()
					else:
						st.session_state.diff_game_feedback = ("success", "맞았습니다!")
				feedback = st.session_state.diff_game_feedback

	with columns[1]:
		st.image(
			cv2.cvtColor(image_b, cv2.COLOR_BGR2RGB),
			caption="B 사진",
			width=GAME_IMAGE_WIDTH,
		)

	if started_at is None:
		st.info("게임 시작을 눌러 60초 안에 차이를 찾아보세요.")
	else:
		finished_at = st.session_state.get("diff_game_finished_at")
		clock_now = finished_at if finished and finished_at is not None else time.monotonic()
		elapsed = clock_now - started_at
		remaining = max(0, GAME_DURATION_SECONDS - math.floor(elapsed))
		st.progress(remaining / GAME_DURATION_SECONDS, text=f"남은 시간 {remaining}초")
		st.metric("찾은 차이", f"{len(found)}/{len(detected_boxes)}")
	if feedback:
		getattr(st, feedback[0])(feedback[1])


coin_tab, game_tab = st.tabs(("동전 합계", "틀린 그림 찾기"))
with coin_tab:
	_render_coin_counter()

with game_tab:
	game_examples = load_difference_examples()
	st.session_state.setdefault("diff_game_started_at", None)
	st.session_state.setdefault("diff_game_finished", False)
	st.session_state.setdefault("diff_game_found", set())
	st.session_state.setdefault("diff_game_feedback", None)
	st.session_state.setdefault("diff_game_finished_at", None)
	st.session_state.setdefault("diff_game_last_event", None)
	st.session_state.setdefault("diff_game_round_id", 0)

	active_game = (
		st.session_state.diff_game_started_at is not None
		and not st.session_state.diff_game_finished
		and time.monotonic() - st.session_state.diff_game_started_at < GAME_DURATION_SECONDS
	)
	selected_game = st.selectbox(
		"그림 쌍",
		game_examples,
		format_func=lambda example: example.pair,
		disabled=active_game,
	)

	if st.button("60초 게임 시작" if not active_game else "게임 진행 중", disabled=active_game):
		st.session_state.diff_game_started_at = time.monotonic()
		st.session_state.diff_game_finished = False
		st.session_state.diff_game_found = set()
		st.session_state.diff_game_feedback = None
		st.session_state.diff_game_finished_at = None
		st.session_state.diff_game_last_event = None
		st.session_state.diff_game_round_id += 1

	image_a = cv2.imread(str(selected_game.image_a_path))
	image_b = cv2.imread(str(selected_game.image_b_path))
	detected_boxes = detect_difference_boxes(image_a, image_b)
	_render_difference_round(
		selected_game.pair,
		image_a,
		image_b,
		detected_boxes,
		st.session_state.diff_game_round_id,
	)