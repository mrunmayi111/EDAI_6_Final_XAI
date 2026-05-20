# MedTSE-Explain

**Medical Time-Series Explainability Platform** — a production-style, modular system for interpretable clinical AI using **pretrained foundation models only**. No custom transformer training. No new architectures.

## Features

| Module | Capabilities |
|--------|-------------|
| **Preprocessing** | ECG bandpass, normalization, windowing, sleep channel filtering |
| **Foundation Models** | Chronos-T5-small, Moirai-1.0-R-small, TimesFM (benchmark), OpenTSLM proxy |
| **LLM** | Phi-3-mini-4k-instruct / Qwen2.5-3B-Instruct clinical summarization |
| **Inference** | Anomaly detection, forecasting, classification, clinical reasoning |
| **Explainability** | SHAP, attention heatmaps, temporal attribution, anomaly highlighting |
| **Benchmarking** | Multi-model comparison, ROC, confusion matrices, latency charts |
| **API** | FastAPI: `/analyse`, `/forecast`, `/benchmark`, `/explain` |
| **Dashboard** | Streamlit UI with waveforms, comparisons, downloadable reports |

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MedTSE-Explain Platform                              │
├─────────────────────────────────────────────────────────────────────────────┤
│  Datasets          Preprocessing         Foundation Models (pretrained)      │
│  ┌──────────┐      ┌──────────────┐      ┌─────────────────────────────┐    │
│  │ MIT-BIH  │─────▶│ ECG / Sleep  │─────▶│ Chronos │ Moirai │ TimesFM│    │
│  │ Sleep-EDF│      │ Windowing    │      │ OpenTSLM (benchmark proxy)  │    │
│  │ Apnea-ECG│      └──────────────┘      └──────────────┬──────────────┘    │
│  └──────────┘                                           │                    │
│                                                         ▼                    │
│  ┌──────────────────────────────────────────────────────────────────────┐  │
│  │                        Inference Pipeline                             │  │
│  │   Anomaly Detection ─ Forecasting ─ Classification ─ Summarization   │  │
│  └───────────────────────────────┬──────────────────────────────────────┘  │
│                                  │                                           │
│         ┌────────────────────────┼────────────────────────┐                  │
│         ▼                        ▼                        ▼                  │
│  ┌─────────────┐         ┌─────────────┐         ┌─────────────┐          │
│  │Explainability│         │ Benchmarking │         │  LLM Layer  │          │
│  │ SHAP/Attn   │         │ Metrics/Plots│         │ Phi-3/Qwen  │          │
│  └──────┬──────┘         └──────┬──────┘         └──────┬──────┘          │
│         │                        │                        │                  │
│         └────────────────────────┼────────────────────────┘                  │
│                                  ▼                                           │
│                    ┌─────────────────────────┐                               │
│                    │  FastAPI  │  Streamlit  │                               │
│                    └─────────────────────────┘                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Folder Structure

```
AER TSLM/
├── api/                    # FastAPI backend
├── benchmarking/           # Model comparison & publication plots
├── dashboard/              # Streamlit UI
├── datasets/               # MIT-BIH, Sleep-EDF, Apnea-ECG loaders
├── explainability/         # SHAP, attention, temporal attribution
├── foundation_models/      # Chronos, Moirai, TimesFM, OpenTSLM
├── inference/              # Anomaly, forecast, classification, pipeline
├── llm/                    # Clinical summarization
├── preprocessing/          # Signal preprocessing
├── utils/                  # Config, device, quantization
├── config.yaml
├── requirements.txt
├── run_benchmark.py
└── README.md
```

## Setup

### 1. Environment

```bash
cd "AER TSLM"
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/macOS
source .venv/bin/activate

pip install --default-timeout=300 -r requirements.txt

# Windows (recommended — retries on slow downloads):
.\install.ps1
```

### 2. Optional: Moirai

```bash
pip install --default-timeout=300 -r requirements-moirai.txt
```

### 3. Optional: TimesFM

```bash
pip install timesfm
```

### 4. Hugging Face models

Models download automatically on first use. For gated models, login:

```bash
huggingface-cli login
```

### 5. Datasets (optional)

Place PhysioNet files under `data/` or use built-in **synthetic demo** signals:

| Dataset | Path | Download |
|---------|------|----------|
| MIT-BIH | `data/mitbih/` | [PhysioNet mitdb](https://physionet.org/content/mitdb/) |
| Sleep-EDF | `data/sleep_edf/*.edf` | [sleep-edfx](https://physionet.org/content/sleep-edfx/) |
| Apnea-ECG | `data/apnea_ecg/` | [apnea-ecg](https://physionet.org/content/apnea-ecg/) |

```python
import wfdb
wfdb.dl_database('mitdb', dl_dir='./data/mitbih')
```

### 6. Environment variables

| Variable | Description |
|----------|-------------|
| `MEDTSE_DEVICE` | `cuda`, `cpu`, or `auto` |
| `MEDTSE_LLM_ID` | Override LLM model ID |
| `MEDTSE_DATA_DIR` | Custom data directory |

## Usage

### Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

### FastAPI

```bash
python -m api.main
# Docs: http://localhost:8000/docs
```

**Example — analyse:**

```bash
curl -X POST http://localhost:8000/analyse \
  -H "Content-Type: application/json" \
  -d '{"dataset": "mitbih", "model": "chronos"}'
```

**Example — forecast:**

```bash
curl -X POST http://localhost:8000/forecast \
  -H "Content-Type: application/json" \
  -d '{"dataset": "mitbih", "model": "moirai", "horizon": 96}'
```

**Example — explain:**

```bash
curl -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{"dataset": "mitbih", "model": "chronos", "methods": ["shap","attention","anomaly"]}'
```

### Benchmark CLI

```bash
python run_benchmark.py
```

Outputs: `reports/benchmark_results.json`, figures in `reports/figures/`.

## Low-Resource GPU

Configured in `config.yaml`:

- **4-bit quantization** for LLM (`bitsandbytes`)
- **CPU fallback** when CUDA unavailable
- **Mixed precision** (`float16`) on GPU
- **Batching** via `inference.batch_size`

## Design Principles

1. **Pretrained only** — foundation weights frozen; sklearn head is optional and lightweight
2. **Modular** — swap models via registry without changing pipeline
3. **Interpretable** — multi-method explainability stack
4. **Clinical safety** — LLM prompts enforce uncertainty language
5. **Graceful degradation** — synthetic data & statistical fallbacks when models/data unavailable

## Citation & Models

| Component | Model |
|-----------|-------|
| Chronos | [amazon/chronos-t5-small](https://huggingface.co/amazon/chronos-t5-small) |
| Moirai | [Salesforce/moirai-1.0-R-small](https://huggingface.co/Salesforce/moirai-1.0-R-small) |
| TimesFM | [google/timesfm-1.0-200m-pytorch](https://huggingface.co/google/timesfm-1.0-200m-pytorch) |
| LLM | [microsoft/Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct) |

## License

Research and educational use. Verify clinical compliance before any deployment.
