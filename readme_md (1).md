# 🛰️ Visual Intelligence Studio — EuroSAT Satellite Explorer

**Course:** Visual AI (Data Science Elective)  
**Student Name:** [Your Full Name] | **ID:** [Your Student ID]  
**Project Option:** Option A — Standard Image Dataset (Scaled to 27,000 items)  
**3-Minute Video Showcase:** [Insert YouTube Link Here]  
**Visual Data Exploration Report:** [./Visual_Data_Exploration_Report.pdf](./Visual_Data_Exploration_Report.pdf)

---

## 1. Project Summary
**Visual Intelligence Studio** is an interactive visual exploration suite built to investigate structural, spectral, and semantic patterns across **27,000 Sentinel-2 satellite image patches** (EuroSAT). Rather than treating remote sensing imagery solely as a classification benchmark, this tool enables users to dynamically arrange image grids, compare classical color representations against deep vision-language embeddings, inspect vegetation/RGB metadata, and uncover cross-class visual ambiguities.

### Visual Preview
![2D UMAP Cluster Grid](outputs/grid_2d.png)
*Figure 1: Stratified 100-item sample arranged via 2D UMAP Linear Assignment, grouping water/forest patches separately from urban/agricultural structures.*

---

## 2. Dataset Details & Attribution
* **Dataset Name:** EuroSAT (RGB Version)
* **Source URL:** [https://github.com/phelber/EuroSAT](https://github.com/phelber/EuroSAT) (accessed via `torchvision.datasets.EuroSAT`)
* **Subset / Scale Used:** Full dataset — **27,000 images** (64×64 pixels) across **10 land-use and land-cover classes** (*AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake*).
* **Licence & Attribution:** Openly available for academic and educational research under the MIT License (Helber et al., *IEEE JSTARS*, 2019).
* **Download & Preprocessing:** Raw dataset files are excluded from this repository via `.gitignore`. Running `python prepare_dataset.py` automatically downloads the archive, generates standardized metadata with RGB channel averages and an NDVI-style green-red vegetation proxy, and exports `data/metadata.csv`.

---

## 3. Setup & Virtual Environment Instructions
Tested on **Python 3.10+**.

```bash
# 1. Clone the repository
git clone https://github.com/[your-username]/visual-intelligence-studio.git
cd visual-intelligence-studio

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 4. Running the Project

### Step A: Prepare Data & Extract Cached Features (Run Once)
```bash
python prepare_dataset.py
python extract_features.py
```
*This caches `data/metadata.csv`, `data/features_hsv.npy`, `data/features_clip.npy`, and `data/umap_coords.npy` so all interactive applications launch instantaneously.*

### Step B: Native Python Implementation
Generates static comparison grids in `outputs/` and prints top-K nearest neighbor metrics to the terminal:
```bash
python run_native.py --class_filter "All Classes" --num_items 100 --cols 10 --feature "CLIP (Deep Semantic)" --query_idx 0 --top_k 8
```

### Step C: Launch the Gradio Application
```bash
python app_gradio.py
```
Open the local URL printed in the terminal (typically `http://127.0.0.1:7860`).

### Step D: Launch the Streamlit Application
```bash
streamlit run app_streamlit.py
```
Open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## 5. Technical Methodology
* **Feature Representations:**
  1. **Classical Baseline (512-d HSV Color Histogram):** 8×8×8 quantized Hue-Saturation-Value histogram normalized to unit L2 length, capturing raw spectral and color distribution.
  2. **Deep Semantic Embedding (512-d OpenCLIP `ViT-B-32`):** Pretrained `laion2b_s34b_b79k` image encoder capturing spatial geometry, textures, and semantic context.
* **Similarity Metrics:** Supports both **Cosine Similarity** and **Euclidean Distance** converted to bounded similarity.
* **Grid Arrangements:**
  1. **Original / Raster Order:** Dataset index ordering.
  2. **Random Order:** Seeded uniform shuffle to serve as an unstructured visual baseline.
  3. **Similarity Order:** Linear 1D ranking from top-left (most similar to anchor) to bottom-right.
  4. **Spiral Arrangement:** Places the anchor at the center of the grid and spirals outward by decreasing similarity.
  5. **2D UMAP Cluster Grid:** Projects 512-d CLIP embeddings to 2D via UMAP and maps points onto a discrete rectangular lattice using the Jonker-Volgenant linear sum assignment algorithm (`scipy.optimize.linear_sum_assignment`).

---

## 6. AI Usage & Collaboration Disclosure
* **Collaboration:** Individual project completed independently.
* **AI Tool Disclosure:**

| Tool | How It Was Used | What Was Checked or Modified |
| :--- | :--- | :--- |
| Gemini | Assisted in structuring the modular dual-UI architecture (`visual_analysis.py`, Gradio, and Streamlit), writing the spiral/UMAP grid mapping logic, and drafting documentation templates. | Executed all scripts end-to-end on the 27,000-image EuroSAT dataset, verified embedding shapes and cosine similarity outputs manually, and validated all reported visual observations against actual grid screenshots. |