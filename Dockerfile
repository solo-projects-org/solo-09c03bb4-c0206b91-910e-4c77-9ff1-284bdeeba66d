FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app

COPY app ./app
COPY requirements.txt ./requirements.txt

# 当前无第三方依赖（标准库实现），保留安装步骤以便扩展。
RUN pip install --no-cache-dir -r requirements.txt || true

EXPOSE 8000

# 容器内做一次导入自检，失败即阻止启动。
RUN python -c "import app.server"

CMD ["python", "-m", "app.server"]
