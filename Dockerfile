FROM python:3.10-slim

WORKDIR /app
COPY . /app

ENV PYTHONPATH=/app

RUN pip install --no-cache-dir -U pip setuptools wheel
RUN pip install --no-cache-dir \
    numpy \
    pandas \
    scipy \
    scikit-learn \
    click \
    tqdm

ENTRYPOINT ["python", "-m", "train.cli", "tfidf"]