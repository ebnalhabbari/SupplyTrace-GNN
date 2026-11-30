<p align="center">
  <img src="docs/images/banner.png" alt="SupplyTrace-GNN Banner" width="100%">
</p>

# SupplyTrace-GNN

**Explainable Malicious Python Package Detection for Software Supply Chain Security**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine%20Learning-176B87)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Research](https://img.shields.io/badge/Project-Academic%20Research-475569)

SupplyTrace-GNN is a collaborative academic research project developed by two Computer Engineering students at Karabük University, Türkiye. It investigates whether typed behavioral evidence graphs add predictive and explanatory value to malicious Python package detection beyond aggregated runtime features.

The project combines classical machine learning, a relation-aware GraphSAGE model, controlled topology experiments, and an interactive security analysis dashboard.

## Highlights

- **14,271** package-level behavioral graphs constructed from QUT-DV25.
- **47** aggregated numeric behavioral features used by tabular baselines.
- **2,855** previously held-out packages in the final test evaluation.
- **0.9958 F1-score** and **0.9999 ROC-AUC** for XGBoost on the final test set.
- **0.9857 F1-score** for typed GraphSAGE, with positive incremental performance against both topology controls.
- Quantitative local explanation evaluation and an evidence-first analyst dashboard.

## Research Question

Does graph connectivity provide useful detection information beyond aggregated behavioral evidence, and can graph-based explanations support security analysis without claiming unsupported causal execution paths?

## Research Contributions

- Leakage-aware, deterministic group-based train/validation/test splitting.
- Train-only preprocessing and graph vocabulary construction.
- Tabular baselines: Random Forest, XGBoost and MLP.
- Native PyTorch typed GraphSAGE with relation-aware message passing.
- Structure-free and shuffled-edge controls to assess the contribution of graph topology.
- Independent calibration checks, frozen models and grouped-bootstrap uncertainty estimates.
- GNNExplainer-style local evidence masks evaluated for necessity, sufficiency, sparsity and stability.
- Interactive Streamlit dashboard with development-case exploration and separate aggregate final-test reporting.


## System Architecture

```mermaid
flowchart TD
    A["QUT-DV25 Dataset<br/>Runtime Behavioral Evidence"]
    B["Data Audit and Preparation<br/>Leakage-aware 70/10/20 Splitting"]

    A --> B

    B --> C["Tabular Features<br/>47 Numeric Behavioral Features"]
    B --> D["Typed Behavioral Graphs<br/>14,271 Package-level Graphs"]

    C --> E["Machine Learning Models<br/>Random Forest / XGBoost / MLP"]
    D --> F["Typed GraphSAGE"]
    C --> F
    D --> G["Topology Controls<br/>Structure-free / Shuffled-edge"]

    E --> H["Validation and Model Freezing<br/>Calibration Checks and Uncertainty"]
    F --> H
    G --> H

    H --> I["Local Explainability<br/>40 Development Cases"]
    H --> J["Final Test Evaluation<br/>2,855 Held-out Packages"]

    I --> K["SupplyTrace-GNN Dashboard"]
    J --> K

    classDef input fill:#12334e,stroke:#38bdf8,color:#ffffff
    classDef ml fill:#16436c,stroke:#60a5fa,color:#ffffff
    classDef graphStyle fill:#104740,stroke:#2dd4bf,color:#ffffff
    classDef evaluation fill:#263659,stroke:#818cf8,color:#ffffff
    classDef dashboard fill:#063c50,stroke:#22d3ee,color:#ffffff

    class A,B input
    class C,E ml
    class D,F,G graphStyle
    class H,I,J evaluation
    class K dashboard
```

The graph representation uses supported behavioral entities and relations from the dataset. It does not reconstruct exact event times, file paths, network destinations or causal execution sequences.


## Experimental Results

Final held-out evaluation: 2,855 packages. The primary metric is F1-score.

| Model / control | F1-score | ROC-AUC |
| --- | ---: | ---: |
| **XGBoost** | **0.9958** | **0.9999** |
| Typed GraphSAGE | 0.9857 | 0.9990 |
| Shuffled-edge GNN | 0.9779 | — |
| Structure-free control | 0.9772 | — |

A dash indicates a metric not included in this summary, rather than a zero score.

### Topology Ablation

| Comparison | F1 improvement | Grouped-bootstrap 95% CI |
| --- | ---: | ---: |
| GraphSAGE vs. structure-free control | +0.0085 | [0.0018, 0.0156] |
| GraphSAGE vs. shuffled-edge GNN | +0.0078 | [0.0036, 0.0121] |

The results support a small incremental contribution from graph topology under the evaluated protocol. XGBoost remains the strongest final classifier. These findings do not establish superiority across other datasets or execution environments.

### Explainability Evaluation

Local explanations were evaluated on 40 correctly classified development cases (20 benign and 20 malicious), not on the final test set.

| Metric | Reported result |
| --- | ---: |
| Joint evidence sparsity | 0.844 |
| Mean joint evidence necessity | 0.5290 |
| Mean sufficiency probability gap | 0.0306 |
| Mean edge-selection stability | 0.6380 |
| Mean numeric-feature stability | 0.4470 |

Explanations represent model-supporting evidence, not unique causal paths. Platt scaling was assessed independently and rejected because it worsened proper scoring metrics; the selected probability mapping remains unchanged.

## Interactive Security Dashboard

The Streamlit application includes:

- Recorded package selection and risk assessment.
- Typed behavioral evidence graphs and influential-entity inspection.
- Local explanation evidence and ranked evidence replay.
- Model and topology-ablation comparisons.
- Analyst mode and Research mode.
- Aggregate final-test results with artifact integrity verification.
- Experimental non-executing package upload intake.

**Safety and scope:** The upload workspace validates and inspects archive metadata without installing or executing uploaded packages. Recorded-case analysis uses saved research artifacts; it is not live malware execution. Evidence replay ranks explanation evidence rather than reconstructing event chronology.

### Project Demo

Explore the SupplyTrace-GNN security dashboard, including malicious and benign package analysis, behavioral evidence graphs, explainability, and experimental results.

[![Watch the Project Demo](https://img.shields.io/badge/Watch-Project_Demo-0891B2?logo=github&logoColor=white)](docs/demo.mp4)

[![SupplyTrace-GNN Demo Preview](docs/images/dashboard-home.png)](docs/demo.mp4)

### Dashboard Preview

#### Investigation Console

![Investigation Console](docs/images/dashboard-home.png)

#### Package Risk Analysis

![Package Risk Analysis](docs/images/dashboard-analysis.png)

#### Behavioral Evidence Graph

![Behavioral Evidence Graph](docs/images/evidence-graph.png)

#### Safe Package Upload Intake

![Safe Package Upload Intake](docs/images/package-intake.png)

<!-- Review the screenshots for sensitive information and add the approved demo video link before public release. -->

## Repository Structure

```text
SupplyTrace-GNN/
├── artifacts/          # Generated models, graphs, predictions and reports (not tracked)
├── data/               # Local dataset location; original dataset not tracked
├── docs/
│   └── images/         # Project banner and dashboard screenshots
├── src/
│   ├── app.py          # Streamlit dashboard
│   ├── pipeline.py     # Data preparation and graph construction
│   ├── models.py       # Baselines, graph models and calibration
│   └── evaluation.py   # Metrics, explanations and evaluation
├── tests/
│   └── test_security.py
├── config.yaml
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The research uses **QUT-DV25**, a behavioral dataset for Python package security research. The original dataset is not distributed in this repository. Credit and citation belong to the original dataset authors.

Place the six original CSV files in `data/raw/processed/`, as configured in `config.yaml`:

```text
QUT-DV25_Filetop_Traces.csv
QUT-DV25_Install_Traces.csv
QUT-DV25_Opensnoop_Traces.csv
QUT-DV25_Pattern_Traces.csv
QUT-DV25_SysCall_Traces.csv
QUT-DV25_TCP_Traces.csv
```

<!-- Add verified upstream dataset URL and formal citation before public release. -->

## Getting Started

### 1. Set up the environment (Windows PowerShell)

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The exact tested Python and dependency versions will be recorded after clean-environment verification. The dependency ranges in `requirements.txt` are not a complete reproducibility lockfile.

### 2. Run the dashboard

The dashboard requires the matching saved research artifacts in `artifacts/`. Those artifacts are not included in the tracked source tree. A clean clone alone is therefore not sufficient to run the full dashboard. A reviewed artifact distribution method and integrity checks must be finalized before the public release.

Once the required artifacts and compatible dependencies are available:

```powershell
python -m streamlit run src/app.py
```

### 3. Development pipeline

With the dataset in place, the development workflow includes data audit, feature preparation, baseline training, graph construction and tensorization, topology controls, GNN training, model freezing and explanation evaluation. Detailed commands and reproducibility instructions will be documented separately.

The original final-test outputs are frozen. Do not overwrite the original artifacts or rerun the locked final-test evaluation as part of a dashboard demonstration. Independent reproduction should use a separate workspace with the original protocol and clearly distinguish its outputs from the archived results.

## Limitations

- Evaluation uses one dataset and one runtime collection environment.
- Behavioral graphs do not establish exact execution chronology or causality.
- Explanation quality was evaluated on a limited development sample.
- Graph topology provides a modest improvement over the topology controls, not over the strongest tabular baseline.
- The prototype is not a production security scanner and does not execute uploaded packages.


## Authors and Contributors

Joint academic research project developed at Karabük University, Department of Computer Engineering, Türkiye.

| Author | Profile |
| --- | --- |
| Abdulrahman M. Q. Alhabbari | [GitHub](https://github.com/ebnalhabbari) |
| Abdalhamid Albeik | [LinkedIn](https://www.linkedin.com/in/abdalhamed-albek/) |

Developed collaboratively by both authors.


## Copyright and Release Status

This is a private research publication draft. Public distribution and licensing are pending agreement between the rights holders and any applicable institutional or research requirements. No open-source license is asserted at this stage. Third-party datasets, software and other materials retain their respective rights and licenses.
