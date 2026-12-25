import os
import pandas as pd
from torchvision.datasets import EuroSAT
from tqdm import tqdm

DATA_DIR = "data"
THUMB_DIR = os.path.join(DATA_DIR, "thumbnails")
META_PATH = os.path.join(DATA_DIR, "metadata.csv")

def main():
    os.makedirs(THUMB_DIR, exist_ok=True)
    print("Downloading/Loading EuroSAT dataset...")
    dataset = EuroSAT(root=DATA_DIR, download=True)
    classes = dataset.classes

    records = []
    print(f"Processing {len(dataset)} images into thumbnails and metadata...")
    for idx in tqdm(range(len(dataset))):
        img, label_idx = dataset[idx]
        class_name = classes[label_idx]
        item_id = f"eurosat_{idx:05d}"
        full_path = os.path.join(THUMB_DIR, f"{item_id}.jpg")

        if not os.path.exists(full_path):
            img.save(full_path, format="JPEG", quality=92)

        r, g, b = img.split()
        mean_r = sum(r.getdata()) / (img.width * img.height)
        mean_g = sum(g.getdata()) / (img.width * img.height)
        mean_b = sum(b.getdata()) / (img.width * img.height)

        records.append({
            "id": item_id,
            "index": idx,
            "class_name": class_name,
            "label_idx": label_idx,
            "image_path": full_path,
            "mean_r": round(mean_r, 2),
            "mean_g": round(mean_g, 2),
            "mean_b": round(mean_b, 2),
            "ndvi_proxy": round((mean_g - mean_r) / (mean_g + mean_r + 1e-5), 4)
        })

    df = pd.DataFrame(records)
    df.to_csv(META_PATH, index=False)
    print(f"Saved {len(df)} records to {META_PATH}")

if __name__ == "__main__":
    main()
