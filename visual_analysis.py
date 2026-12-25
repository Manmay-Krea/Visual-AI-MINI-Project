import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

class VisualExplorerEngine:
    def __init__(self, data_dir="data"):
        self.df = pd.read_csv(f"{data_dir}/metadata.csv")
        self.feats = {
            "CLIP (Deep Semantic)": np.load(f"{data_dir}/features_clip.npy"),
            "HSV Histogram (Color/Texture)": np.load(f"{data_dir}/features_hsv.npy"),
        }
        self.umap_coords = np.load(f"{data_dir}/umap_coords.npy")

    def get_classes(self):
        return ["All Classes"] + sorted(self.df["class_name"].unique().tolist())

    def filter_indices(self, class_filter="All Classes", max_items=100, seed=42):
        if class_filter == "All Classes":
            per_class = max(1, max_items // 10)
            sampled = (
                self.df.groupby("class_name", group_keys=False)
                .apply(lambda g: g.sample(min(len(g), per_class), random_state=seed))
            )
            return sampled.index.to_numpy()[:max_items]
        else:
            sub = self.df[self.df["class_name"] == class_filter]
            return sub.sample(min(len(sub), max_items), random_state=seed).index.to_numpy()

    def compute_similarity(self, query_idx: int, feature_type: str, metric: str = "cosine"):
        F = self.feats[feature_type]
        q_vec = F[query_idx:query_idx + 1]
        if metric == "cosine":
            return 1.0 - cdist(q_vec, F, metric="cosine")[0]
        else:
            return 1.0 / (1.0 + cdist(q_vec, F, metric="euclidean")[0])

    def arrange_indices(self, indices: np.ndarray, arrangement: str, feature_type: str,
                        query_idx: int = None, cols: int = 10, seed: int = 42) -> np.ndarray:
        n = len(indices)
        if arrangement == "Original / Raster":
            return np.sort(indices)
        elif arrangement == "Random":
            rng = np.random.default_rng(seed)
            shuffled = indices.copy()
            rng.shuffle(shuffled)
            return shuffled
        elif arrangement == "Similarity Order (to Anchor)":
            anchor = query_idx if (query_idx is not None and query_idx in indices) else indices[0]
            sims = self.compute_similarity(anchor, feature_type, metric="cosine")
            return indices[np.argsort(-sims[indices])]
        elif arrangement == "Spiral (Most Similar at Center)":
            anchor = query_idx if (query_idx is not None and query_idx in indices) else indices[0]
            sims = self.compute_similarity(anchor, feature_type, metric="cosine")
            sorted_idx = indices[np.argsort(-sims[indices])]
            rows = int(np.ceil(n / cols))
            grid = np.full((rows, cols), -1, dtype=int)
            r, c = rows // 2, cols // 2
            dr, dc = [0, 1, 0, -1], [1, 0, -1, 0]
            step_len, d, ptr = 1, 0, 0
            while ptr < n:
                for _ in range(2):
                    for _ in range(step_len):
                        if 0 <= r < rows and 0 <= c < cols and ptr < n:
                            grid[r, c] = sorted_idx[ptr]
                            ptr += 1
                        r += dr[d]
                        c += dc[d]
                    d = (d + 1) % 4
                step_len += 1
            flat = grid.flatten()
            return flat[flat != -1]
        elif arrangement == "2D UMAP Cluster Grid":
            rows = int(np.ceil(n / cols))
            pts = self.umap_coords[indices]
            pts_norm = (pts - pts.min(axis=0)) / (np.ptp(pts, axis=0) + 1e-8)
            gy, gx = np.divmod(np.arange(rows * cols), cols)
            grid_pts = np.stack([gx / max(1, cols - 1), gy / max(1, rows - 1)], axis=1)[:n]
            cost = cdist(grid_pts, pts_norm, metric="sqeuclidean")
            _, col_ind = linear_sum_assignment(cost)
            return indices[col_ind]
        return indices

    def render_grid_image(self, arranged_indices: np.ndarray, cols: int = 10,
                          tile_size: int = 72, highlight_map: dict = None) -> Image.Image:
        highlight_map = highlight_map or {}
        n = len(arranged_indices)
        rows = int(np.ceil(n / cols))
        pad = 4
        canvas = Image.new("RGB", (cols * (tile_size + pad) + pad, rows * (tile_size + pad) + pad), (24, 26, 32))
        draw = ImageDraw.Draw(canvas)
        for pos, idx in enumerate(arranged_indices):
            r, c = divmod(pos, cols)
            x0, y0 = pad + c * (tile_size + pad), pad + r * (tile_size + pad)
            with Image.open(self.df.loc[idx, "image_path"]) as im:
                canvas.paste(im.resize((tile_size, tile_size), Image.Resampling.BILINEAR), (x0, y0))
            if idx in highlight_map:
                draw.rectangle([x0 - 2, y0 - 2, x0 + tile_size + 1, y0 + tile_size + 1],
                               outline=highlight_map[idx], width=3)
        return canvas
