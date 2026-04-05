FROM python:3.10-slim

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir -U pip setuptools wheel

# 只装你当前 TF-IDF 提交真正需要的依赖
RUN pip install --no-cache-dir \
    numpy \
    pandas \
    scipy \
    scikit-learn \
    click \
    tqdm

# 运行 TIRA 时，调用现有 CLI 的 tfidf 子命令
ENTRYPOINT ["python", "/app/train/cli.py", "tfidf"]