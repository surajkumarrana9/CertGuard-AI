# Lightweight CPU-only container ready for Hugging Face Spaces deployment
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    EASYOCR_MODULE_PATH=/home/user/.EasyOCR \
    TORCH_HOME=/home/user/.cache/torch

# System libraries for OpenCV, EasyOCR, and DejaVu TrueType fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt /app/requirements.txt

# Install CPU-only PyTorch wheels first to keep image lean, then remaining deps
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.6.0 torchvision==0.21.0 && \
    pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user . /app

# Pre-generate demo certificates inside container
RUN python generate_samples.py && chown -R user:user /app

USER user

EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
