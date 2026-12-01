#!/usr/bin/env python
"""predictions.csv 를 공개 데이터 라벨과 비교한다. 채점 서버 (리더보드) 와 같은 규칙 · 같은 계산이다.

    python3 scripts/score.py predictions.csv [--labels 아날로그계기/라벨링.csv] [--seconds 4100]

- 오차 = |예측 - 라벨| / (라벨 최댓값 - 라벨 최솟값)  (최솟값 · 최댓값 · 현재값 각각)
- 정확도 = 세 오차가 모두 5% 이하인 사진 수 / 라벨이 있는 사진 수. 빠진 사진은 틀린 것으로 센다.
- --seconds 를 주면 사진당 시간 (= 처리 시간 / 사진 수) 도 보여 준다.
"""
import argparse
import csv
import io
import math
import posixpath
import statistics

FIELDS = ("min_pa", "max_pa", "value_pa")
TOLERANCE = 0.05


# 라벨 파일의 열 이름: 배포한 라벨링.csv 는 한글 (최솟값 · 최댓값 · 현재값), predictions.csv 와 같은 영문 이름도 받는다
LABEL_COLUMNS = {"min_pa": ("min_pa", "최솟값"), "max_pa": ("max_pa", "최댓값"), "value_pa": ("value_pa", "현재값")}


def read_labels(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = {h.strip(): h for h in reader.fieldnames or []}
        column = {}
        for field, choices in LABEL_COLUMNS.items():
            found = next((names[c] for c in choices if c in names), None)
            if found is None:
                raise SystemExit(f"{path}: {' 또는 '.join(choices)} 열이 없습니다")
            column[field] = found
        return {row[names["filename"]].strip(): tuple(float(row[column[c]]) for c in FIELDS) for row in reader}


def parse(text, labels):
    """-> (예측 {파일 이름: 세 값}, 행 수, 형식이 틀린 행, 라벨에 없는 파일). 첫 줄 열 이름이 틀리면 종료."""
    reader = csv.reader(io.StringIO(text.removeprefix("\ufeff")))
    header = [h.strip().lower() for h in next(reader, [])]
    missing = [c for c in ("filename", *FIELDS) if c not in header]
    if missing:
        raise SystemExit("CSV 첫 줄에 " + ", ".join(missing) + " 열이 없습니다 (채점 서버에서는 실패로 처리)")
    col = {c: header.index(c) for c in ("filename", *FIELDS)}
    predicted, rows, invalid, unknown = {}, 0, 0, 0
    for row in reader:
        if not row or not any(cell.strip() for cell in row):
            continue
        rows += 1
        try:
            name = posixpath.basename(row[col["filename"]].strip())
            values = tuple(float(row[col[c]]) for c in FIELDS)
        except (IndexError, ValueError):
            invalid += 1
            continue
        if not all(math.isfinite(v) for v in values):
            invalid += 1
        elif name not in labels:
            unknown += 1
        else:
            predicted.setdefault(name, values)          # 같은 사진이 여러 줄이면 첫 줄만
    return predicted, rows, invalid, unknown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("--labels", default="아날로그계기/라벨링.csv")
    ap.add_argument("--seconds", type=float, help="처리 시간 (초): 사진당 시간을 함께 계산")
    a = ap.parse_args()
    labels = read_labels(a.labels)
    with open(a.predictions, encoding="utf-8", newline="") as handle:
        predicted, rows, invalid, unknown = parse(handle.read(), labels)
    n = len(labels)
    errors = {c: [] for c in FIELDS}
    hits = 0
    for name, truth in labels.items():
        span = truth[1] - truth[0]
        got = predicted.get(name)
        each = [math.inf if got is None else abs(got[i] - truth[i]) / span for i in range(3)]
        for c, e in zip(FIELDS, each):
            errors[c].append(e)
        hits += max(each) <= TOLERANCE

    print(f"정확도 {100 * hits / n:.2f}%  (세 값 모두 오차 {TOLERANCE:.0%} 이내 {hits} / {n}장)")
    if a.seconds:
        print(f"사진당 시간 {a.seconds / n:.4f}초  (처리 시간 {a.seconds:.1f}초 / {n}장)")
    print(f"CSV {rows}행: 맞춘 사진 {len(predicted)}장, 빠진 사진 {n - len(predicted)}장, "
          f"형식이 틀린 행 {invalid}개, 라벨에 없는 파일 {unknown}개")
    print("참고 (화면에는 보이지 않음):")
    for c, title in zip(FIELDS, ("최솟값", "최댓값", "현재값")):
        e = errors[c]
        finite = [x for x in e if math.isfinite(x)]
        median = f"{100 * statistics.median(finite):.2f}%" if finite else "—"
        print(f"  {title}: 2% 이내 {100 * sum(x <= .02 for x in e) / n:5.1f}%   "
              f"5% 이내 {100 * sum(x <= .05 for x in e) / n:5.1f}%   오차 중앙값 {median}")


if __name__ == "__main__":
    main()
