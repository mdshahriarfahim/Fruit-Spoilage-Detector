"""
spoilage_estimator.py
----------------------
Project 3: Spoilage Estimator for Fruits Using Image Filtering

Pipeline (matches the project spec exactly):
  1. Color Image Processing   -> detect spoilage-colored regions (dark/brown/black spots)
  2. Spatial Filtering        -> denoise + sharpen/clean up the spot mask
  3. Histogram Comparison     -> compare color histograms across days to track change
  4. Distance Transform       -> estimate how far spoilage has "spread" from spot centers

INPUT:
  A folder `fruit_images/` containing dayN.jpg files (day1.jpg, day2.jpg, ...).
  Run generate_demo_images.py first if you don't have real photos yet.

OUTPUT (saved into `output/`):
  - dayN_analysis.jpg      : side-by-side visual (original | spoilage mask | distance map)
  - histogram_trend.png    : how the color histogram shifts day over day
  - spoilage_report.csv    : numeric spoilage score per day
  - console summary        : printed verdict per day
"""

import cv2
import numpy as np
import os
import glob
import csv
import matplotlib
matplotlib.use("Agg")  # so it works without a display
import matplotlib.pyplot as plt

INPUT_DIR = "fruit_images"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# MODULE 1: COLOR IMAGE PROCESSING
# ---------------------------------------------------------------------------
def get_spoilage_color_mask(img_bgr):
    """
    Converts to HSV and thresholds for spoilage-like colors:
    dark brown / black spots (mold, bruising, decay) and low-saturation
    dull patches. Returns a binary mask (255 = suspected spoilage).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Spoilage tends to be DARK (low V) regardless of hue, and often
    # brownish (low-mid saturation with low value).
    dark_mask = cv2.inRange(v, 0, 90)

    # Also catch brown/mold hue range specifically (helps separate spots
    # from normal shadows on the fruit's healthy-colored skin)
    brown_mask = cv2.inRange(hsv, (5, 40, 20), (30, 255, 120))

    combined = cv2.bitwise_or(dark_mask, brown_mask)
    return combined


# ---------------------------------------------------------------------------
# MODULE 2: SPATIAL FILTERING
# ---------------------------------------------------------------------------
def clean_mask_with_spatial_filters(mask):
    """
    Raw color-threshold masks are noisy (salt-and-pepper pixels, jagged
    edges). We use spatial filtering to clean this up:
      - Median blur   : removes isolated noise pixels
      - Morphological opening  : removes tiny false-positive specks
      - Morphological closing  : fills small holes inside real spots
    """
    # Median filter kills salt-and-pepper noise without blurring edges much
    denoised = cv2.medianBlur(mask, 5)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel, iterations=1)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)

    return closed


# ---------------------------------------------------------------------------
# MODULE 3: HISTOGRAM COMPARISON OVER DAYS
# ---------------------------------------------------------------------------
def compute_hs_histogram(img_bgr):
    """Hue-Saturation 2D histogram, normalized, used to compare color
    distribution of the fruit across days (spoilage shifts the color
    distribution toward browns/darks)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def compare_histograms(hist_day1, hist_current):
    """
    Compares current day's histogram against Day 1 (the 'fresh' baseline).
    Returns:
      correlation   -> 1.0 = identical, lower = more different
      chi_square    -> 0.0 = identical, higher = more different
    """
    correlation = cv2.compareHist(hist_day1, hist_current, cv2.HISTCMP_CORREL)
    chi_square = cv2.compareHist(hist_day1, hist_current, cv2.HISTCMP_CHISQR)
    return correlation, chi_square


# ---------------------------------------------------------------------------
# MODULE 4: DISTANCE TRANSFORM (spread estimation)
# ---------------------------------------------------------------------------
def compute_distance_transform(mask):
    """
    Runs a distance transform on the CLEAN spot mask. Each spoiled pixel
    gets a value = distance to the nearest non-spoiled (background) pixel.
    This tells us how "deep"/thick each spoilage patch is - a good proxy
    for how far decay has spread into the fruit, not just spot count.
    """
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    max_depth = dist.max()  # deepest point of spoilage spread (pixels)
    return dist_norm, max_depth


# ---------------------------------------------------------------------------
# SCORING: combine everything into one spoilage score per day
# ---------------------------------------------------------------------------
def spoilage_score(mask, max_depth, total_pixels):
    """
    Simple interpretable score (0-100):
      - 60% weight: % of fruit surface area covered by spoilage
      - 40% weight: how deep/spread the worst patch is (normalized)
    """
    area_pct = (np.count_nonzero(mask) / total_pixels) * 100
    depth_pct = min(max_depth / 25.0, 1.0) * 100  # 25px depth ~ treated as "fully spread"
    score = 0.6 * area_pct + 0.4 * depth_pct
    return round(score, 2), round(area_pct, 2)


def verdict_from_score(score):
    if score < 3:
        return "Fresh"
    elif score < 10:
        return "Early signs of spoilage"
    elif score < 25:
        return "Moderate spoilage"
    else:
        return "Heavily spoiled - discard"


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------
def main():
    paths = sorted(glob.glob(os.path.join(INPUT_DIR, "day*.jpg")),
                    key=lambda p: int(''.join(filter(str.isdigit, os.path.basename(p)))))

    if not paths:
        print(f"No images found in '{INPUT_DIR}/'. Add day1.jpg, day2.jpg, ... "
              f"or run generate_demo_images.py first.")
        return

    baseline_hist = None
    report_rows = []
    corr_trend, chi_trend, score_trend, days = [], [], [], []

    for path in paths:
        day_label = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        if img is None:
            print(f"Could not read {path}, skipping.")
            continue

        total_pixels = img.shape[0] * img.shape[1]

        # 1. Color processing
        raw_mask = get_spoilage_color_mask(img)

        # 2. Spatial filtering
        clean_mask = clean_mask_with_spatial_filters(raw_mask)

        # 3. Histogram comparison (Day 1 = baseline)
        hist = compute_hs_histogram(img)
        if baseline_hist is None:
            baseline_hist = hist
        correlation, chi_square = compare_histograms(baseline_hist, hist)

        # 4. Distance transform
        dist_vis, max_depth = compute_distance_transform(clean_mask)

        # Score + verdict
        score, area_pct = spoilage_score(clean_mask, max_depth, total_pixels)
        verdict = verdict_from_score(score)

        # --- save visual panel: original | mask | distance map ---
        mask_bgr = cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR)
        dist_bgr = cv2.applyColorMap(dist_vis, cv2.COLORMAP_JET)
        panel = np.hstack([img, mask_bgr, dist_bgr])
        cv2.putText(panel, f"{day_label} | score={score} | {verdict}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"{day_label}_analysis.jpg"), panel)

        # collect for trend plot / csv
        days.append(day_label)
        corr_trend.append(correlation)
        chi_trend.append(chi_square)
        score_trend.append(score)
        report_rows.append([day_label, area_pct, round(max_depth, 2), correlation,
                             round(chi_square, 2), score, verdict])

        print(f"[{day_label}] spoilage_area={area_pct}%  max_spread_depth={max_depth:.1f}px  "
              f"hist_correlation_vs_day1={correlation:.3f}  score={score}  -> {verdict}")

    # --- histogram trend plot ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(days, corr_trend, marker='o', color='green')
    ax[0].set_title("Histogram Correlation vs Day 1\n(1.0 = same color profile as fresh)")
    ax[0].set_ylabel("Correlation")
    ax[0].grid(alpha=0.3)

    ax[1].plot(days, score_trend, marker='o', color='red')
    ax[1].set_title("Spoilage Score Over Time")
    ax[1].set_ylabel("Score (0-100)")
    ax[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "histogram_trend.png"), dpi=130)
    plt.close()

    # --- CSV report ---
    csv_path = os.path.join(OUTPUT_DIR, "spoilage_report.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["day", "spoilage_area_pct", "max_spread_depth_px",
                          "hist_correlation_vs_day1", "hist_chi_square_vs_day1",
                          "spoilage_score", "verdict"])
        writer.writerows(report_rows)

    print(f"\nDone. Results saved in '{OUTPUT_DIR}/':")
    print("  - dayN_analysis.jpg (original | spoilage mask | distance map)")
    print("  - histogram_trend.png")
    print("  - spoilage_report.csv")


if __name__ == "__main__":
    main()
