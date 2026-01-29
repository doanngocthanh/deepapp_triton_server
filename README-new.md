# VietOCR Triton Server

Deploy VietOCR model on NVIDIA Triton Inference Server for high-performance OCR inference.

## Project Structure

```
.
├── docker-compose.yml          # CPU version
├── docker-compose-gpu.yml      # GPU version (recommended)
├── Dockerfile                  # Build Triton with VietOCR
├── model_repository/
│   └── vietocr/
│       ├── config.pbtxt        # Model configuration
│       └── 1/
│           └── model.py        # VietOCR inference backend
├── test_vietocr.py            # Test script
└── requirements.txt            # Python dependencies
```

## Prerequisites

- Docker & Docker Compose
- NVIDIA Docker (for GPU support)
- NVIDIA GPU (optional but recommended)

## Installation & Setup

### 1. Build and Run with Docker

#### GPU Version (Recommended)
```bash
docker-compose -f docker-compose-gpu.yml up -d
```

#### CPU Version
```bash
docker-compose up -d
```

### 2. Verify Triton Server is Running

Check server status:
```bash
curl -v http://localhost:8000/v2/health/ready
```

Expected response: HTTP 200 OK

Check available models:
```bash
curl http://localhost:8000/v2/models
```

## Usage

### Running Inference

#### Using the Test Script

```bash
# Test with local image
python test_vietocr.py --image-path /path/to/image.jpg

# Test with URL
python test_vietocr.py --image-url https://example.com/image.jpg
```

#### Using Python Client

```python
import tritonclient.http as httpclient
import numpy as np
from PIL import Image

# Load image
image = Image.open("image.jpg").convert('RGB')
image_np = np.array(image, dtype=np.uint8)

# Connect to Triton
client = httpclient.InferenceServerClient(url="localhost:8000")

# Create input
input_tensor = httpclient.InferInput("image", image_np.shape, "UINT8")
input_tensor.set_data_from_numpy(image_np)

# Run inference
response = client.infer(model_name="vietocr", inputs=[input_tensor])
result_text = response.get_output_tensor_by_name("text").as_numpy()[0].decode('utf-8')

print(f"OCR Result: {result_text}")
```

### API Endpoints

- **HTTP**: `http://localhost:8000` (Port 8000)
- **gRPC**: `localhost:8001` (Port 8001)
- **Metrics**: `http://localhost:8002` (Port 8002)

## Model Configuration Details

The model is configured in `model_repository/vietocr/config.pbtxt`:

- **Input**: `image` (UINT8 tensor, shape: [-1, -1, 3] for RGB images)
- **Output**: `text` (STRING tensor containing OCR result)
- **Batching**: Supports up to 32 images per batch
- **Device**: GPU (can be changed to CPU in config)

## Customization

### Adjust VietOCR Config

Edit `model_repository/vietocr/1/model.py` to customize:

```python
config = Cfg.get_default_config()
config['device'] = 'cuda:0'  # or 'cpu'
# Add other configurations as needed
```

### Change Batch Size

In `model_repository/vietocr/config.pbtxt`:

```
max_batch_size: 64  # Increase for higher throughput
```

## Troubleshooting

### Model not loading
1. Check logs: `docker logs tritonserver-vietocr`
2. Verify model directory structure
3. Ensure Python backend is enabled in Triton

### Out of memory
- Reduce `max_batch_size` in config.pbtxt
- Use smaller input images

### GPU not detected
- Install nvidia-docker2
- Restart Docker daemon
- Use GPU compose file

## Performance Tips

1. **Batch Processing**: Send multiple images for better throughput
2. **Keep Aspect Ratio**: VietOCR works best with images close to 1024x256
3. **Enable GPU**: GPU inference is significantly faster than CPU
4. **Monitor Metrics**: Check Triton metrics at `http://localhost:8002/metrics`

## References

- [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server)
- [VietOCR Documentation](https://github.com/pbcquoc/vietocr)
- [Triton Python Backend](https://github.com/triton-inference-server/python_backend)
