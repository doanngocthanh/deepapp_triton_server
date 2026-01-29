#!/usr/bin/env python3
"""Test script for VietOCR Triton inference"""

import tritonclient.http as httpclient
import numpy as np
from PIL import Image
import requests
from io import BytesIO
import argparse


def download_image(url):
    """Download image from URL"""
    response = requests.get(url)
    return Image.open(BytesIO(response.content))


def test_vietocr_triton(image_path=None, image_url=None, server_url="localhost:8000"):
    """Test VietOCR model on Triton server"""
    
    # Load or download image
    if image_path:
        image = Image.open(image_path)
        print(f"Loaded image from: {image_path}")
    elif image_url:
        image = download_image(image_url)
        print(f"Downloaded image from: {image_url}")
    else:
        print("No image provided. Please use --image-path or --image-url")
        return
    
    # Convert to RGB if necessary
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize image (you may need to adjust based on your requirements)
    # image = image.resize((1024, 256))
    
    # Convert to numpy array
    image_np = np.array(image, dtype=np.uint8)
    print(f"Image shape: {image_np.shape}")
    
    # Initialize Triton client
    try:
        client = httpclient.InferenceServerClient(url=server_url)
        print(f"Connected to Triton server at {server_url}")
    except Exception as e:
        print(f"Failed to connect to Triton server: {e}")
        return
    
    # Create input
    input_tensor = httpclient.InferInput("image", image_np.shape, "UINT8")
    input_tensor.set_data_from_numpy(image_np)
    
    # Run inference
    try:
        response = client.infer(model_name="vietocr", inputs=[input_tensor])
        output = response.get_output_tensor_by_name("text")
        result_text = output.as_numpy()[0].decode('utf-8')
        
        print(f"\n✓ OCR Result: {result_text}")
        
    except Exception as e:
        print(f"✗ Inference failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test VietOCR Triton inference")
    parser.add_argument("--image-path", type=str, help="Path to local image file")
    parser.add_argument("--image-url", type=str, help="URL of image to download")
    parser.add_argument("--server-url", type=str, default="localhost:8000", 
                       help="Triton server URL (default: localhost:8000)")
    
    args = parser.parse_args()
    test_vietocr_triton(image_path=args.image_path, 
                       image_url=args.image_url,
                       server_url=args.server_url)
