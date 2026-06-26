FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    transformers \
    numpy==1.26.4 \
    pandas \
    tqdm \
    onnxruntime -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple

COPY . /app/model/
COPY predict.py entrypoint.py /app/

ENV ARENA_INPUT_DIR=/arena/input
ENV ARENA_TASK=/arena/input/task.json
ENV ARENA_DATASET=/arena/input/dataset.jsonl
ENV ARENA_OUTPUT_DIR=/arena/output

CMD ["python", "entrypoint.py"]