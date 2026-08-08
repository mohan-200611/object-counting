"""
Sample Image Generator for OpenCV Object Counter
------------------------------------------------
This script generates synthetic test images (coins, buttons, geometric shapes, empty image)
and saves them to the 'samples/' directory. These can be used immediately by beginners
to test object counting without needing external images.
"""

import os
import cv2
import numpy as np


def ensure_samples_dir():
    """Create the samples directory if it doesn't exist."""
    samples_dir = os.path.join(os.path.dirname(__file__), "samples")
    os.makedirs(samples_dir, exist_ok=True)
    return samples_dir


def create_coins_image(output_path):
    """Generate an image containing 6 circular 'coins' on a light background."""
    # 600x600 light grayish-blue background
    img = np.full((600, 600, 3), (240, 240, 245), dtype=np.uint8)

    # Coin positions and radii (x, y, radius, color)
    coins = [
        (120, 140, 45, (80, 80, 90)),    # Dark grey coin 1
        (350, 120, 50, (60, 60, 70)),    # Dark grey coin 2
        (500, 220, 40, (70, 70, 80)),    # Dark grey coin 3
        (150, 380, 55, (50, 50, 60)),    # Dark grey coin 4
        (380, 360, 42, (80, 80, 90)),    # Dark grey coin 5
        (250, 500, 48, (60, 60, 70)),    # Dark grey coin 6
    ]

    for x, y, r, color in coins:
        # Outer coin ring
        cv2.circle(img, (x, y), r, color, -1)
        # Inner coin accent detail
        cv2.circle(img, (x, y), int(r * 0.75), (color[0] + 30, color[1] + 30, color[2] + 30), 2)

    cv2.imwrite(output_path, img)
    print(f"Created: {output_path}")


def create_shapes_image(output_path):
    """Generate an image containing 5 distinct geometric shapes."""
    img = np.full((600, 600, 3), (250, 250, 250), dtype=np.uint8)

    # 1. Solid Circle
    cv2.circle(img, (150, 150), 50, (40, 40, 180), -1)

    # 2. Filled Rectangle
    cv2.rectangle(img, (320, 100), (480, 220), (180, 40, 40), -1)

    # 3. Triangle
    pts_triangle = np.array([[150, 480], [80, 350], [220, 350]], np.int32)
    cv2.fillPoly(img, [pts_triangle], (40, 160, 40))

    # 4. Square
    cv2.rectangle(img, (350, 340), (470, 460), (160, 40, 160), -1)

    # 5. Small Oval
    cv2.ellipse(img, (270, 270), (45, 25), 30, 0, 360, (20, 120, 200), -1)

    cv2.imwrite(output_path, img)
    print(f"Created: {output_path}")


def create_buttons_image(output_path):
    """Generate an image with 4 bright buttons on a dark background."""
    img = np.full((600, 600, 3), (30, 30, 35), dtype=np.uint8)

    buttons = [
        (150, 180, 60, (220, 220, 240)),  # Light button 1
        (420, 160, 50, (200, 240, 200)),  # Light button 2
        (200, 420, 55, (240, 200, 200)),  # Light button 3
        (430, 410, 65, (240, 240, 200)),  # Light button 4
    ]

    for x, y, r, color in buttons:
        # Button body
        cv2.circle(img, (x, y), r, color, -1)
        # Button center holes
        offset = 12
        cv2.circle(img, (x - offset, y - offset), 5, (50, 50, 50), -1)
        cv2.circle(img, (x + offset, y - offset), 5, (50, 50, 50), -1)
        cv2.circle(img, (x - offset, y + offset), 5, (50, 50, 50), -1)
        cv2.circle(img, (x + offset, y + offset), 5, (50, 50, 50), -1)

    cv2.imwrite(output_path, img)
    print(f"Created: {output_path}")


def create_empty_image(output_path):
    """Generate a clean image without any objects to test zero-count logic."""
    img = np.full((600, 600, 3), (245, 245, 245), dtype=np.uint8)
    cv2.imwrite(output_path, img)
    print(f"Created: {output_path}")


def main():
    samples_dir = ensure_samples_dir()
    create_coins_image(os.path.join(samples_dir, "coins.png"))
    create_shapes_image(os.path.join(samples_dir, "shapes.png"))
    create_buttons_image(os.path.join(samples_dir, "buttons.png"))
    create_empty_image(os.path.join(samples_dir, "empty.png"))
    print("\nAll sample images created successfully!")


if __name__ == "__main__":
    main()
