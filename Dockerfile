# 제출 이미지. 채점 서버는 이 폴더에서 Raspberry Pi 5 (linux/arm64) 로 `docker build` 를 하고 (빌드할 때만 네트워크 사용 가능),
#   docker run --network none --cpus 4 --memory 8g \
#     -v <사진>:/data/images:ro -v <출력>:/out -e INPUT_DIR=/data/images -e OUTPUT_CSV=/out/predictions.csv <이미지>
# 로 CMD 를 실행한다. 실행 중에는 인터넷이 없으므로 패키지 · 모델은 모두 빌드할 때 이미지 안에 넣는다.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

# 모델 가중치 등은 여기서 받거나 COPY 한다. 예) RUN python -c "다운로드 코드"
COPY predict.py gauge_geometry.py gauge_reader.py ./

CMD ["python", "predict.py"]
