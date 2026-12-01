#!/bin/sh
# 제출 파일(submission.tar.gz)을 만든다. 아날로그계기/ (공개 데이터) · dataset/ (직접 모은 학습 데이터 등) · .git · 캐시는 넣지 않는다 (사진은 채점 서버가 넣어 준다).
#
#   sh scripts/pack.sh            ->  submission.tar.gz  (이 파일을 리더보드의 '기말 프로젝트' 페이지에 올린다)
set -eu
cd "$(dirname "$0")/.."
[ -f Dockerfile ] || { echo "Dockerfile 이 없습니다" >&2; exit 1; }
COPYFILE_DISABLE=1 tar -czf submission.tar.gz \
  --exclude ./submission.tar.gz --exclude ./.git --exclude ./아날로그계기 --exclude ./dataset \
  --exclude '*.zip' --exclude '__pycache__' --exclude '.DS_Store' --exclude ./predictions.csv .
ls -lh submission.tar.gz
