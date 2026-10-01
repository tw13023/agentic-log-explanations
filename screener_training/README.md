# Screener Training (AllLinLog)

This folder contains the training notebooks for the **Screener**, the parser-free Linformer anomaly detector
(AllLinLog). The Screener was developed and trained in an earlier stage of this research. The explanation pipeline in
this repository (`src/`, `notebooks/03_pipeline_BGL.ipynb`, `notebooks/04_pipeline_HDFS.ipynb`,
`pipelines/explain_all.py`) does **not** train the Screener. It only loads the frozen weights from `best_model/` and
`best_model_HDFS/`.

| Notebook | Dataset | Produces |
|---|---|---|
| `allinlog_BGL_inMem_GPT4BPE.ipynb` | BGL (sliding window, w=10) | `best_model/best_model_*.pth`, detection metrics, k / encoder-depth / Transformer ablations, memory and latency benchmark |
| `allinlog_HDFS_inMEM_GPT4BPE.ipynb` | HDFS (block_id sessions) | `best_model_HDFS/best_model_HDFS*.pth`, detection metrics |

To reproduce the Screener evaluation without retraining, use `pipelines/BGL_screener.py` and
`pipelines/HDFS_screener.py`, or `notebooks/14_BGL_screener.ipynb` and `notebooks/15_HDFS_screener.ipynb`.

## Running

The first cell switches the working directory to the project root, so the notebooks read `logs/` and write to
`results/`, `results_HDFS/`, `best_model/` and `best_model_HDFS/` exactly as before. Retraining writes a **new**
timestamped checkpoint; it does not overwrite the checkpoints used by the pipeline. Training needs a CUDA GPU and the
datasets in `logs/` (see the main README).
