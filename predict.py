#!/usr/bin/env python
"""제출 진입점: INPUT_DIR 의 사진을 모두 읽어 OUTPUT_CSV 에 최솟값, 최댓값, 현재값(Pa)을 쓴다.

    INPUT_DIR=아날로그계기/사진 OUTPUT_CSV=predictions.csv python predict.py

채점 서버는 Docker 컨테이너 안에서 INPUT_DIR=/data/images, OUTPUT_CSV=/out/predictions.csv 로 이 파일을 실행한다
(Dockerfile 의 CMD). read_gauge() 에서 OCR과 바늘 각도 추정을 실행한다.
언어 · 라이브러리는 자유이며, 이 파일을 다른 프로그램으로 바꿔도 된다 (Dockerfile 의 CMD 만 맞추면 됨).

출력 형식 (사진마다 한 줄, 읽지 못한 사진도 반드시 한 줄):
    filename,min_pa,max_pa,value_pa
"""
import csv
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

from gauge_reader import GaugeReader

DEFAULT = (0.0, 1_000_000.0, 0.0)          # 가장 흔한 범위 (0~10 bar) 의 0


@lru_cache(maxsize=1)
def gauge_reader() -> GaugeReader:
    return GaugeReader()


def read_gauge(path: Path) -> tuple[float, float, float]:
    """사진 한 장 -> (최솟값, 최댓값, 현재값), 단위 Pa (게이지압)."""
    return gauge_reader().read(path)


def main():
    source = Path(os.environ.get("INPUT_DIR", "/data/images"))
    output = Path(os.environ.get("OUTPUT_CSV", "/out/predictions.csv"))
    files = sorted(p for p in source.iterdir() if p.is_file())
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # 사진마다 바로 한 줄씩 쓴다: 채점 서버가 실행 중에도 이 파일로 중간 정확도를 보여 준다
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["filename", "min_pa", "max_pa", "value_pa"])
        for k, path in enumerate(files, 1):
            try:
                low, high, value = read_gauge(path)
            except Exception as error:          # noqa: BLE001 — 한 장이 실패해도 나머지는 계속
                print(f"{path.name}: {type(error).__name__}: {error}", file=sys.stderr)
                low, high, value = DEFAULT
            writer.writerow([path.name, f"{low:.10g}", f"{high:.10g}", f"{value:.10g}"])
            handle.flush()
            if k % 10 == 0 or k == len(files):  # "처리한 수/전체" 줄: 제출 페이지가 진행률로 읽는다
                print(f"{k}/{len(files)}  {time.time() - started:.0f}s", flush=True)
    print(f"{len(files)}장, {time.time() - started:.1f}초 -> {output}")


if __name__ == "__main__":
    main()
