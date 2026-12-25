import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import open_clip
import umap

DATA_DIR = "data"
META_PATH = os.path.join(DATA_DIR, "metadata.csv")
HIST_PATH = os.path.join(DATA_DIR, "features_hsv.npy")
CLIP_PATH = os.path.join(DATA_DIR, "features_clip.npy")
UMAP_PATH = os.path.join(DATA_DIR, "umap_coords.npy")

def compute_hsv_histogram(img: Image.Image, bins=(8, 8, 8)) -> np.ndarray:
    hsv = np.array(img.convert("HSV"))
    hist, _ = np.histogramdd(
        hsv.reshape(-1, 3),
        bins=bins,
        range=[(0, 256), (0, 256), (0, 256)]
    )
    hist = hist.flatten().astype(np.float32)
    return hist / (np.linalg.norm(hist) + 1e-8)

def main():
    df = pd.read_csv(META_PATH)
    n = len(df)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Extracting features for {n} items on device: {device}")

    hsv_feats = np.zeros((n, 512), dtype=np.float32)
    for i, path in enumerate(tqdm(df["image_path"], desc="HSV Histograms")):
        with Image.open(path) as img:
            hsv_feats[i] = compute_hsv_histogram(img)
    np.save(HIST_PATH, hsv_feats)

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model = model.to(device).eval()

    batch_size = 256 if device == "cuda" else 64
    clip_feats = []
    with torch.no_grad():
        for start in tqdm(range(0, n, batch_size), desc="CLIP Embeddings"):
            batch_paths = df["image_path"].iloc[start:start + batch_size]
            imgs = torch.stack([preprocess(Image.open(p)) for p in batch_paths]).to(device)
            emb = model.encode_image(imgs)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            clip_feats.append(emb.cpu().numpy().astype(np.float32))

    clip_feats = np.vstack(clip_feats)
    np.save(CLIP_PATH, clip_feats)

    print("Computing 2D UMAP projection...")
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=42)
    coords = reducer.fit_transform(clip_feats).astype(np.float32)
    np.save(UMAP_PATH, coords)
    print("All features cached successfully!")

if __name__ == "__main__":
    main()
