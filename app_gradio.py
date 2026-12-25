import gradio as gr
from visual_analysis import VisualExplorerEngine

engine = VisualExplorerEngine()

def update_explorer(class_filter, num_items, cols, arrangement, feature_type, metric, anchor_idx, top_k):
    indices = engine.filter_indices(class_filter, max_items=int(num_items))
    anchor_idx = max(0, min(len(engine.df) - 1, int(anchor_idx)))
    if anchor_idx not in indices:
        indices[0] = anchor_idx

    sims = engine.compute_similarity(anchor_idx, feature_type, metric=metric)
    top_k_idx = sims.argsort()[::-1][1:int(top_k) + 1]

    highlight = {anchor_idx: (255, 65, 54)}
    for idx in top_k_idx:
        highlight[int(idx)] = (46, 204, 64)

    arranged = engine.arrange_indices(indices, arrangement, feature_type, query_idx=anchor_idx, cols=int(cols))
    grid_img = engine.render_grid_image(arranged, cols=int(cols), highlight_map=highlight)

    r = engine.df.loc[anchor_idx]
    info = f"**Anchor:** `{r['id']}` (Idx: `{anchor_idx}`) | **Class:** `{r['class_name']}` | **NDVI Proxy:** `{r['ndvi_proxy']}`"
    gallery = [(engine.df.loc[i, "image_path"], f"#{i} {engine.df.loc[i, 'class_name']} ({sims[i]:.3f})") for i in top_k_idx]
    return grid_img, info, gallery

with gr.Blocks(theme=gr.themes.Soft(), title="Visual Intelligence Studio") as demo:
    gr.Markdown("# 🛰️ Visual Intelligence Studio — EuroSAT Explorer (27,000 Images)")
    with gr.Row():
        with gr.Column(scale=1):
            class_filter = gr.Dropdown(engine.get_classes(), value="All Classes", label="Category Filter")
            num_items = gr.Slider(25, 200, value=100, step=25, label="Grid Item Count")
            cols = gr.Slider(5, 16, value=10, step=1, label="Grid Columns")
            arrangement = gr.Dropdown([
                "2D UMAP Cluster Grid", "Similarity Order (to Anchor)",
                "Spiral (Most Similar at Center)", "Original / Raster", "Random"
            ], value="2D UMAP Cluster Grid", label="Grid Arrangement")
            feature_type = gr.Radio(["CLIP (Deep Semantic)", "HSV Histogram (Color/Texture)"], value="CLIP (Deep Semantic)", label="Features")
            metric = gr.Radio(["cosine", "euclidean"], value="cosine", label="Metric")
            anchor_idx = gr.Number(value=0, precision=0, label="Anchor Index (0–26999)")
            top_k = gr.Slider(4, 16, value=8, step=1, label="Top-K Neighbors")
        with gr.Column(scale=3):
            anchor_md = gr.Markdown()
            grid_out = gr.Image(label="Visual Grid (Red=Anchor, Green=Neighbors)")
            neighbors = gr.Gallery(columns=8, height=160, label="Top-K Nearest Neighbors")

    inputs = [class_filter, num_items, cols, arrangement, feature_type, metric, anchor_idx, top_k]
    outputs = [grid_out, anchor_md, neighbors]
    for inp in inputs:
        inp.change(update_explorer, inputs=inputs, outputs=outputs)
    demo.load(update_explorer, inputs=inputs, outputs=outputs)

if __name__ == "__main__":
    demo.launch(share=True)
