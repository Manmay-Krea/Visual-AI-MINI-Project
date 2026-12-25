import streamlit as st
from visual_analysis import VisualExplorerEngine

st.set_page_config(page_title="Visual Intelligence Studio", layout="wide")

@st.cache_resource
def load_engine():
    return VisualExplorerEngine()

engine = load_engine()
st.title("🛰️ Visual Intelligence Studio — EuroSAT Explorer (27,000 Images)")

with st.sidebar:
    class_filter = st.selectbox("Category Filter", engine.get_classes())
    num_items = st.slider("Grid Item Count", 25, 200, 100, step=25)
    cols = st.slider("Grid Columns", 5, 16, 10)
    arrangement = st.selectbox("Grid Arrangement", [
        "2D UMAP Cluster Grid", "Similarity Order (to Anchor)",
        "Spiral (Most Similar at Center)", "Original / Raster", "Random"
    ])
    feature_type = st.radio("Feature Representation", ["CLIP (Deep Semantic)", "HSV Histogram (Color/Texture)"])
    metric = st.radio("Metric", ["cosine", "euclidean"])
    anchor_idx = st.number_input("Anchor Index (0–26999)", 0, len(engine.df) - 1, 0)
    top_k = st.slider("Top-K Neighbors", 4, 16, 8)

indices = engine.filter_indices(class_filter, max_items=num_items)
if anchor_idx not in indices:
    indices[0] = anchor_idx

sims = engine.compute_similarity(int(anchor_idx), feature_type, metric=metric)
top_k_idx = sims.argsort()[::-1][1:top_k + 1]

highlight = {int(anchor_idx): (255, 65, 54)}
for idx in top_k_idx:
    highlight[int(idx)] = (46, 204, 64)

arranged = engine.arrange_indices(indices, arrangement, feature_type, query_idx=int(anchor_idx), cols=cols)
grid_img = engine.render_grid_image(arranged, cols=cols, highlight_map=highlight)

c1, c2 = st.columns([2.2, 1])
with c1:
    st.image(grid_img, use_container_width=True)
with c2:
    r = engine.df.loc[int(anchor_idx)]
    st.image(r["image_path"], width=150)
    st.json({"id": r["id"], "class": r["class_name"], "rgb": [r["mean_r"], r["mean_g"], r["mean_b"]], "ndvi_proxy": r["ndvi_proxy"]})

st.subheader(f"Top-{top_k} Nearest Neighbors ({feature_type})")
ncols = st.columns(min(top_k, 8))
for i, idx in enumerate(top_k_idx[:8]):
    rr = engine.df.loc[int(idx)]
    with ncols[i]:
        st.image(rr["image_path"], use_container_width=True)
        st.caption(f"#{idx} {rr['class_name']} ({sims[idx]:.3f})")
