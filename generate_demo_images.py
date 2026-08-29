"""
generate_demo_images.py
------------------------
Creates SYNTHETIC fruit photos for Day 1..Day 5 with progressively
increasing "spoilage" spots (dark/brown blotches), so the main
spoilage_estimator.py pipeline can be tested immediately.

Once you have REAL daily photos of a fruit, just put them in the
`fruit_images/` folder named day1.jpg, day2.jpg, day3.jpg ... and
skip this script entirely.
"""

import cv2
import numpy as np
import os

OUT_DIR = "fruit_images"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 400
NUM_DAYS = 5

rng = np.random.default_rng(42)


def draw_fruit_base(img_size):
    """Draws a simple round 'apple-like' fruit on a plain background."""
    img = np.full((img_size, img_size, 3), (235, 235, 235), dtype=np.uint8)  # light background
    center = (img_size // 2, img_size // 2)
    radius = int(img_size * 0.38)

    # Base apple color (BGR) - healthy red/orange
    base_color = (40, 60, 200)
    cv2.circle(img, center, radius, base_color, -1, lineType=cv2.LINE_AA)

    # Add a little shading/gradient for realism
    overlay = img.copy()
    cv2.ellipse(overlay, (center[0] - 30, center[1] - 30), (radius, radius),
                0, 0, 360, (60, 90, 230), -1, lineType=cv2.LINE_AA)
    img = cv2.addWeighted(overlay, 0.35, img, 0.65, 0)

    # Stem
    cv2.rectangle(img, (center[0] - 4, center[1] - radius - 15),
                  (center[0] + 4, center[1] - radius + 5), (20, 50, 60), -1)

    return img, center, radius


def add_spoilage_spots(img, center, radius, num_spots, max_spot_radius):
    """Adds dark brown irregular spots to simulate mold/bruising."""
    mask = np.zeros(img.shape[:2], dtype=np.uint8)

    for _ in range(num_spots):
        # random point inside the fruit circle
        while True:
            x = rng.integers(center[0] - radius, center[0] + radius)
            y = rng.integers(center[1] - radius, center[1] + radius)
            if (x - center[0]) ** 2 + (y - center[1]) ** 2 < (radius * 0.85) ** 2:
                break

        spot_r = rng.integers(4, max_spot_radius)
        brown = (int(rng.integers(10, 40)), int(rng.integers(30, 60)), int(rng.integers(40, 90)))

        cv2.circle(img, (x, y), spot_r, brown, -1, lineType=cv2.LINE_AA)
        cv2.circle(mask, (x, y), spot_r, 255, -1)

    # slight blur so spots look organic, not perfectly round
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return img, mask


def main():
    for day in range(1, NUM_DAYS + 1):
        img, center, radius = draw_fruit_base(IMG_SIZE)

        # spoilage worsens each day: more spots, bigger spots
        num_spots = (day - 1) * 3
        max_spot_radius = 6 + (day - 1) * 4

        if num_spots > 0:
            img, _ = add_spoilage_spots(img, center, radius, num_spots, max_spot_radius)

        # mild sensor noise for realism
        noise = rng.normal(0, 4, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        path = os.path.join(OUT_DIR, f"day{day}.jpg")
        cv2.imwrite(path, img)
        print(f"Saved {path}  (spots={num_spots}, max_spot_radius={max_spot_radius})")


if __name__ == "__main__":
    main()
