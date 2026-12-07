# State-Aware LSTM

A PyTorch sequence modeling benchmark and interactive Streamlit visualizer comparing a standard **Base LSTM** against a **Modified LSTM** equipped with peephole connections, cell-state `LayerNorm`, and residual skip connections.

## Architecture Comparison

* **Base LSTM**: Standard recurrent cell where forget, input, and output gates depend only on $x_t$ and $h_{t-1}$.
* **Modified LSTM (`WMCLayer`)**:
  * **Peephole Connections**: Forget and input gates read $\tanh(V \cdot c_{t-1})$, while the output gate reads $\tanh(V_o \cdot c_t)$.
  * **Cell Normalization**: Applies `LayerNorm` to $c_t$ prior to the output $\tanh$ activation to prevent scale drift.
  * **Residual Connections**: Adds layer inputs directly to hidden outputs ($y + x$) across stacked layers ($k > 0$).

## Project Structure

* `app.py` — Streamlit application with mathematical comparisons and side-by-side animated cell diagrams.
* `src/arch_diagram.py` — Interactive SVG step-by-step visualization engine for Base vs. Modified LSTM cells.
* `src/models.py` — PyTorch implementations of `BaseLSTM`, `ModifiedLSTM`, `WMCLayer`, and `LockedDropout`.
* `src/data.py` — Tokenizer, vocabulary builder, and local WikiText-103 dataset loader/cacher.
* `src/trainer.py` — Training and evaluation loops with AdamW, cosine warmup scheduling, gradient clipping, and AMP support.
* `src/predictor.py` — Inference utilities for top-$k$ next-token probability inspection and temperature-scaled text generation.
* `train.py` — CLI entry point for training, benchmarking latency/perplexity, and saving checkpoints.
* `config.py` — Hyperparameters, vocabulary limits, and directory paths.

## Quickstart

### 1. Train & Evaluate
Download wikitext-103 dataset and place WikiText-103 split files (`train`, `validation`, `test`) inside `wikitext-103/`, then run:

```bash
python train.py --model both --epochs 4
```

Checkpoints (`base.pt`, `modified.pt`), training histories, and evaluation metrics (`results.json`) are saved to `models/`.

### 2. Launch Interactive Visualizer
```bash
streamlit run app.py
```