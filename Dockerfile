FROM nvcr.io/nvidia/tritonserver:24.11-py3

# Install VietOCR and dependencies
RUN pip install --no-cache-dir \
    vietocr \
    torch \
    torchvision \
    Pillow \
    opencv-python \
    pyyaml \
    scikit-image

# Copy models directory
COPY model_repository /models

EXPOSE 8000 8001 8002

CMD ["tritonserver", "--model-repository=/models"]
