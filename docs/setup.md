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

The experiment workflow consists of multiple scripts for answer generation, semantic entropy calculation, detector evaluation, and analysis.

The scripts are organized under `src/` and `scripts/`. The expanded experiment also includes intermediate datasets and manually verified labels used for the final evaluation.

The final manually verified results are included in the repository, so the evaluation outputs can be reviewed without rerunning the entire experiment.

For the experiment workflow, configuration details, and evaluation methodology, refer to `docs/experiment_methodology.md` and `docs/final_report.md`.

Individual scripts can be run from the repository root after the required input files and models are available. Refer to each script's implementation for its inputs and configuration.


## 7. Results

Experiment outputs, evaluation metrics, plots, and supporting artifacts are organized under the `results/` directory.

The manually verified expanded experiment results are available in:

`results/metrics/expansion_manually_verified/`

The project documentation in `docs/` provides further details about the experimental methodology, results, and limitations.
