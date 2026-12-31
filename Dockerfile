FROM python:3.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NO_ALBUMENTATIONS_UPDATE=1 OMP_NUM_THREADS=4
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /project
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY configs configs
COPY src src
COPY tests tests
COPY notebooks notebooks
COPY scripts scripts
COPY app app
COPY pyproject.toml README.md ./
RUN pip install --no-cache-dir --no-deps -e .
RUN useradd --create-home detector && chown detector /project
USER detector
EXPOSE 8000 8501
CMD ["python","-m","uvicorn","app.api:app","--host","0.0.0.0","--port","8000"]
