import csv
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
ANSWERS_CSV = PROJECT_ROOT / "sample_images" / "coins" / "answers.csv"


@dataclass(frozen=True)
class CoinExample:
    filename: str
    image_path: Path
    n_10: int
    n_50: int
    n_100: int
    n_500: int
    count: int
    total_won: int
    note: str

    @property
    def calculated_count(self) -> int:
        return self.n_10 + self.n_50 + self.n_100 + self.n_500

    @property
    def calculated_total(self) -> int:
        return self.n_10 * 10 + self.n_50 * 50 + self.n_100 * 100 + self.n_500 * 500


def _read_integer(row: dict[str, str], field: str, row_number: int) -> int:
    try:
        value = int(row[field])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"answers.csv {row_number}행의 {field} 값이 정수가 아닙니다.") from error
    if value < 0:
        raise ValueError(f"answers.csv {row_number}행의 {field} 값은 음수일 수 없습니다.")
    return value


def load_coin_examples(csv_path: Path = ANSWERS_CSV) -> list[CoinExample]:
    csv_path = Path(csv_path)
    required_fields = {
        "file",
        "n_10",
        "n_50",
        "n_100",
        "n_500",
        "count",
        "total_won",
        "note",
    }
    examples = []

    with csv_path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        missing_fields = required_fields - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(f"answers.csv에 필요한 열이 없습니다: {', '.join(sorted(missing_fields))}")

        for row_number, row in enumerate(reader, start=2):
            filename = row["file"]
            image_path = csv_path.parent / filename
            if not image_path.is_file():
                raise FileNotFoundError(f"answers.csv {row_number}행의 이미지가 없습니다: {image_path}")

            example = CoinExample(
                filename=filename,
                image_path=image_path,
                n_10=_read_integer(row, "n_10", row_number),
                n_50=_read_integer(row, "n_50", row_number),
                n_100=_read_integer(row, "n_100", row_number),
                n_500=_read_integer(row, "n_500", row_number),
                count=_read_integer(row, "count", row_number),
                total_won=_read_integer(row, "total_won", row_number),
                note=row["note"],
            )
            if example.calculated_count != example.count:
                raise ValueError(f"answers.csv {row_number}행의 count가 권종별 개수 합과 다릅니다.")
            if example.calculated_total != example.total_won:
                raise ValueError(f"answers.csv {row_number}행의 total_won이 계산 결과와 다릅니다.")
            examples.append(example)

    if not examples:
        raise ValueError("answers.csv에 예제 행이 없습니다.")
    return examples


def main() -> None:
    examples = load_coin_examples()
    for example in examples:
        print(
            f"{example.filename}: "
            f"10원={example.n_10}, 50원={example.n_50}, "
            f"100원={example.n_100}, 500원={example.n_500}, "
            f"개수={example.count}, 합계={example.total_won}원"
        )
    print(f"검증 완료: {len(examples)}개 이미지 파일과 정답 데이터가 일치합니다.")


if __name__ == "__main__":
    main()