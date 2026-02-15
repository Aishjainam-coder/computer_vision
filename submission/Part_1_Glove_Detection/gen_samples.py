#!/usr/bin/env python3
"""
Create sample hand detection images using base64 encoded minimal JPEGs
"""

import base64
from pathlib import Path


# Minimal valid JPEG signature
def get_jpeg_bytes():
    """Generate minimal valid JPEG bytes"""
    # Basic JPEG structure
    jpeg = bytes([
        0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00,  # SOI, APP0, 'JFIF'
        0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,              # Version, densities
        0xFF, 0xDB, 0x00, 0x43, 0x00,                                       # DQT marker
    ])
    jpeg += bytes([0x10] * 64)  # Quantization table
    jpeg += bytes([
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x10, 0x00, 0x10,              # SOF0, height=16, width=16
        0x01, 0x01, 0x11, 0x00,                                             # Components
        0xFF, 0xC4, 0x00, 0x1F, 0x00,                                       # DHT marker
    ])
    jpeg += bytes([0x00] * 28)  # Huffman table
    jpeg += bytes([
        0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00,        # SOS
    ])
    jpeg += bytes([0xFF, 0x00] * 10)  # Scan data
    jpeg += bytes([0xFF, 0xD9])  # EOI
    return jpeg


def create_sample_images(output_dir: str, num_images: int = 5):
    """Create sample JPEG images."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    jpeg_data = get_jpeg_bytes()
    
    for i in range(num_images):
        filename = f"sample_hand_{i+1:03d}.jpg"
        filepath = output_path / filename
        
        with open(filepath, 'wb') as f:
            f.write(jpeg_data)
        
        print(f"Created: {filepath}")


if __name__ == "__main__":
    create_sample_images("input", num_images=5)
    print("Sample images created successfully!")
