# Setup Guide

## 1. Prerequisites

Install the following before running the project:

- Python 3.10 or newer
- [Ollama](https://ollama.com/download)
- Git

## 2. Clone the Repository

```bash
git clone https://github.com/Flickz-the-goat/cs580-project.git
cd cs580-project
```

## 3. Set Up Python Environment

Create and activate a virtual environment.

### Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 4. Install Dependencies

Install the project dependencies:

```bash
pip install -r requirements.txt
```

## 5. Set Up Ollama Models

Install Ollama and download the models used in the experiment:

```bash
ollama pull qwen3.5:0.8b
ollama pull nomic-embed-text
```

Ensure Ollama is running before executing the scripts.

## 6. Run the Experiment

The project includes scripts for stochastic answer generation, semantic clustering, and hallucination detection evaluation.

Refer to the scripts in the `src/` directory and the experiment documentation for the execution order and details of individual scripts.

## 7. Results

Experiment outputs, evaluation metrics, plots, and supporting artifacts are organized under the `results/` directory.

The manually verified expanded experiment results are available in:

`results/metrics/expansion_manually_verified/`

The project documentation in `docs/` provides further details about the experimental methodology, results, and limitations.
