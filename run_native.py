import os
import argparse
from visual_analysis import VisualExplorerEngine

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--class_filter", type=str, default="All Classes")
    parser.add_argument("--num_items", type=int, default=100)
    parser.add_argument("--cols", type=int, default=10)
    parser.add_argument("--feature", type=str, default="CLIP (Deep Semantic)")
    parser.add_argument("--query_idx", type=int, default=0)
    parser.add_argument("--top_k", type=int, default=8)
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)
    engine = VisualExplorerEngine()
    indices = engine.filter_indices(args.class_filter, max_items=args.num_items)
    if args.query_idx not in indices:
        indices[0] = args.query_idx

    sims = engine.compute_similarity(args.query_idx, args.feature, metric="cosine")
    top_k_idx = sims.argsort()[::-1][1:args.top_k + 1]

    print(f"\nAnchor [{args.query_idx}]: {engine.df.loc[args.query_idx]['class_name']}")
    for rank, idx in enumerate(top_k_idx, 1):
        row = engine.df.loc[idx]
        print(f"  {rank}. {row['id']} | {row['class_name']} | Sim={sims[idx]:.4f}")

    highlight = {args.query_idx: (255, 65, 54)}
    for idx in top_k_idx:
        highlight[int(idx)] = (46, 204, 64)

    for arr in ["Original / Raster", "Random", "Similarity Order (to Anchor)",
                "Spiral (Most Similar at Center)", "2D UMAP Cluster Grid"]:
        arranged = engine.arrange_indices(indices, arr, args.feature, query_idx=args.query_idx, cols=args.cols)
        img = engine.render_grid_image(arranged, cols=args.cols, highlight_map=highlight)
        out_path = f"outputs/grid_{arr.split()[0].lower().replace('/', '_')}.png"
        img.save(out_path)
        print(f"Saved -> {out_path}")

if __name__ == "__main__":
    main()
