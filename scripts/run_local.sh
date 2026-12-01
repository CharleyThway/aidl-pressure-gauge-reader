#!/bin/sh
# 채점 서버와 같은 조건으로 내 컴퓨터에서 빌드 · 실행하고 공개 데이터로 채점한다.
#
#   sh scripts/run_local.sh [사진 폴더] [라벨 CSV]
#
# Raspberry Pi 5 는 linux/arm64 다. Apple Silicon 맥, Pi, ARM 서버에서는 그대로 돌고,
# x86 PC 에서는 에뮬레이션(QEMU)으로 돌아 매우 느리다 (결과 확인용).
# 처리 시간은 기기마다 다르다. 실제 시간은 제출 페이지에서 Pi 5 결과로 확인한다.
set -eu
cd "$(dirname "$0")/.."
IMAGES=$(cd "${1:-아날로그계기/사진}" && pwd)
LABELS=${2:-아날로그계기/라벨링.csv}
OUT=$(mktemp -d)
chmod 777 "$OUT"
docker build --platform linux/arm64 -t aidl-final-local .
start=$(date +%s)
docker run --rm --platform linux/arm64 --network none --cpus 4 --memory 8g --memory-swap 8g --pids-limit 4096 \
  --cap-drop ALL --security-opt no-new-privileges \
  -v "$IMAGES":/data/images:ro -v "$OUT":/out \
  -e INPUT_DIR=/data/images -e OUTPUT_CSV=/out/predictions.csv aidl-final-local
echo "실행 시간 $(( $(date +%s) - start ))초 (이 기기 기준)"
cp "$OUT/predictions.csv" predictions.csv
python3 scripts/score.py predictions.csv --labels "$LABELS"
