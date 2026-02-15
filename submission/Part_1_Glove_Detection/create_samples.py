#!/usr/bin/env python3
"""
Generate sample images using PIL instead of OpenCV for simpler dependency management
"""

from PIL import Image, ImageDraw
import numpy as np
from pathlib import Path


def create_sample_images_pil(output_dir: str, num_images: int = 5):
    """Create sample images with hand-like shapes using PIL."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for i in range(num_images):
        # Create blank image (white background)
        img = Image.new('RGB', (640, 480), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        
        # Draw hand-like shapes
        if i % 2 == 0:
            # "Gloved hand" - solid filled rectangle with circle (palm + wrist)
            draw.rectangle([(100, 150), (250, 350)], fill=(100, 150, 200), outline=(80, 120, 180), width=2)
            draw.ellipse([(125, 100), (225, 140)], fill=(100, 150, 200), outline=(80, 120, 180), width=2)
        else:
            # "Bare hand" - outlined rectangle with fingers
            draw.rectangle([(350, 150), (500, 350)], fill=(180, 150, 100), outline=(160, 130, 80), width=2)
            draw.ellipse([(375, 100), (475, 140)], fill=(180, 150, 100), outline=(160, 130, 80), width=2)
            # Draw fingers
            draw.rectangle([(360, 120), (375, 200)], fill=(180, 150, 100), outline=(160, 130, 80), width=1)
            draw.rectangle([(485, 120), (510, 200)], fill=(180, 150, 100), outline=(160, 130, 80), width=1)
        
        # Add some variation with text
        draw.text((280, 20), f"Sample {i+1}", fill=(100, 100, 100))
        
        # Convert to numpy, add noise, and convert back
        img_arr = np.array(img)
        noise = np.random.randint(0, 30, img_arr.shape, dtype=np.uint8)
        img_arr = np.clip(img_arr.astype(np.int16) + noise - 15, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_arr)
        
        # Save image as JPEG
        filename = f"sample_hand_{i+1:03d}.jpg"
        filepath = output_path / filename
        img.save(str(filepath), quality=90)
        print(f"Created: {filepath}")


if __name__ == "__main__":
    create_sample_images_pil("input", num_images=5)
    print("Sample images created successfully!")
