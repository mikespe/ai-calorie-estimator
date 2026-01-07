"""Download sample images from Nutrition5k dataset."""
import csv
import json
import os
import urllib.request
from pathlib import Path

# Configuration
NUM_SAMPLES = 100
DATA_DIR = Path(__file__).parent.parent / "data"
NUTRITION5K_DIR = DATA_DIR / "nutrition5k"
IMAGES_DIR = DATA_DIR / "meals"
LABELS_FILE = DATA_DIR / "labels.json"

GCS_BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"


def parse_dish_metadata(csv_path: Path) -> list[dict]:
    """Parse dish metadata CSV and extract dish_id and calories."""
    dishes = []
    with open(csv_path, "r") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) >= 3:
                dish_id = parts[0]
                try:
                    calories = float(parts[2])  # 3rd column is total calories
                    dishes.append({
                        "dish_id": dish_id,
                        "calories": round(calories),
                        "mass": round(float(parts[1]), 1),
                        "fat": round(float(parts[3]), 1),
                        "carbs": round(float(parts[4]), 1),
                        "protein": round(float(parts[5]), 1),
                    })
                except (ValueError, IndexError):
                    continue
    return dishes


def download_image(dish_id: str, output_path: Path) -> bool:
    """Download RGB image for a dish."""
    url = f"{GCS_BASE}/imagery/realsense_overhead/{dish_id}/rgb.png"
    try:
        urllib.request.urlretrieve(url, output_path)
        return True
    except Exception as e:
        print(f"  Failed to download {dish_id}: {e}")
        return False


def main():
    # Ensure directories exist
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    # Parse both cafe CSVs
    all_dishes = []
    for csv_name in ["dish_metadata_cafe1.csv", "dish_metadata_cafe2.csv"]:
        csv_path = NUTRITION5K_DIR / csv_name
        if csv_path.exists():
            dishes = parse_dish_metadata(csv_path)
            all_dishes.extend(dishes)
            print(f"Parsed {len(dishes)} dishes from {csv_name}")

    print(f"Total dishes available: {len(all_dishes)}")

    # Filter to dishes with reasonable calorie counts (100-2000)
    valid_dishes = [d for d in all_dishes if 100 <= d["calories"] <= 2000]
    print(f"Dishes with 100-2000 calories: {len(valid_dishes)}")

    # Take first N samples
    samples = valid_dishes[:NUM_SAMPLES]

    # Download images and build labels
    meals = []
    for i, dish in enumerate(samples):
        dish_id = dish["dish_id"]
        image_filename = f"{dish_id}.png"
        image_path = IMAGES_DIR / image_filename

        print(f"[{i+1}/{NUM_SAMPLES}] Downloading {dish_id}...", end=" ")

        if download_image(dish_id, image_path):
            meals.append({
                "image": f"meals/{image_filename}",
                "calories": dish["calories"],
                "mass_grams": dish["mass"],
                "fat_grams": dish["fat"],
                "carbs_grams": dish["carbs"],
                "protein_grams": dish["protein"],
                "source": "nutrition5k",
                "verified": True
            })
            print(f"OK ({dish['calories']} cal)")
        else:
            print("FAILED")

    # Save labels
    labels_data = {
        "$schema": "Training data for calorie estimation",
        "source": "Nutrition5k dataset (Google Research)",
        "meals": meals
    }

    with open(LABELS_FILE, "w") as f:
        json.dump(labels_data, f, indent=2)

    print(f"\nDownloaded {len(meals)} images")
    print(f"Labels saved to {LABELS_FILE}")


if __name__ == "__main__":
    main()
