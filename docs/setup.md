\# Setup and Reproducibility



\## 1. Prerequisites



\- Python 3.10 or later

\- Ollama installed

\- Windows, Linux, or macOS with a supported Ollama installation



\## 2. Clone or Download the Project



Download the project folder and navigate to its root directory.



\## 3. Create a Python Virtual Environment



```bash

python -m venv .venv

```



Activate it on Windows:



```powershell

.venv\\Scripts\\Activate.ps1

```



\## 4. Install Dependencies



```bash

pip install -r requirements.txt

```



\## 5. Install and Prepare Ollama Models



Install and start Ollama. Pull the models used in the experiment:



```bash

ollama pull qwen3.5:0.8b

ollama pull nomic-embed-text

```



Ensure Ollama is running before executing scripts that require model access.



\## 6. Run the Experiment



The project includes scripts for generation, semantic entropy calculation, auditing, and evaluation. Scripts may depend on the input data and previous processing stages.



See the project README and experiment methodology for the specific workflow and expected data files.



\## 7. Reproduce the Evaluation



The final audited comparison and analysis scripts are located in the project root. From the project root, execute:



```bash

python evaluate\_audited\_comparison.py

python bootstrap\_audited\_comparison.py

python error\_robustness\_analysis.py

python corrected\_threshold\_error\_analysis.py

python final\_project\_summary.py

```



These scripts use the existing experiment data and audit labels.



\## 8. Results



Metrics are generated in `results/metrics/` and plots in `results/plots/`.



The report is available at `docs/final\_report.md`.



