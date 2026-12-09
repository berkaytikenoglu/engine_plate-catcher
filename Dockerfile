FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 OPENCV_IO_MAX_IMAGE_PIXELS=50000000
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
# Keep dependency installation independent of source code and model changes.
# The pip cache mount keeps downloaded wheels between builds (also interrupted ones), so a rebuild after a
# dependency change or a cancelled build does not download everything again. It is not part of the image.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -c "import tomllib; from pathlib import Path; config = tomllib.loads(Path('pyproject.toml').read_text()); Path('/tmp/plaka-requirements.txt').write_text('\n'.join(config['project']['dependencies'] + config['build-system']['requires'] + ['wheel']))" \
    && python -m pip install --prefer-binary --timeout 120 --retries 10 -r /tmp/plaka-requirements.txt \
    && rm /tmp/plaka-requirements.txt

RUN useradd --create-home appuser
COPY src ./src
# Install only this small local package; dependencies are already cached above.
RUN python -m pip install --no-cache-dir --no-index --no-deps --no-build-isolation .

COPY models ./models
ENV PLAKA_DETECTOR_MODEL=/app/models/plate-detector.onnx

USER appuser
EXPOSE 8000
CMD ["uvicorn", "plaka.api:app", "--host", "0.0.0.0", "--port", "8000"]
