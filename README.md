# BioCo-GAT

**BioCo-GAT** (Biologically Informed Context-conditioned Graph Attention Network) distinguishes cognitively normal (CN) individuals from individuals with Alzheimer's disease (AD) using  peripheral blood DNA methylation and clinical background information. The model integrates regional methylation features, gene and pathway priors, age, and blood cell composition in a graph attention network.

This project provides input preparation, knowledge graph construction and pretraining, model training, external evaluation, independent output validation, and optional interpretation and enrichment analysis.

---

## Workflow

```text
Prepare regional methylation, clinical information, and graph priors
                              |
Split GSE153712 into source training and validation sets
                              |
Fit clinical background models, select regions, and train BioCo-GAT
                              |
Select the model and threshold using source validation data
                              |
Freeze the model and evaluate it on GSE144858
                              |
Generate reports and independently validate predictions and metrics
```

| Cohort | Role |
| --- | --- |
| GSE153712 | Source training and validation |
| GSE144858 | External evaluation; included in the distributed inputs |

The default inputs contain **543 individuals and 33,502 regions** from these two GEO cohorts. GSE153712 includes 371 individuals (247 CN and 124 AD); GSE144858 includes 172 individuals (89 CN and 83 AD).

CN is encoded as 0 and AD as 1. External evaluation data are not used for fitting, early stopping, or threshold selection. Researchers with ADNI authorization can configure a separate local input package that includes ADNI for additional external evaluation.

## 1. Installation

Use Python 3.11 in a dedicated virtual environment. Training supports CPU and CUDA GPUs; a GPU is recommended for full experiments.

Install the PyTorch build appropriate for your hardware, then install the project dependencies from the project root:

```bash
python -m pip install -r server/requirements.txt

```

The main dependencies include NumPy, pandas, SciPy, scikit-learn, PyTorch, torch-geometric, and matplotlib. Run all commands below from the project root, with `python` pointing to the environment containing these dependencies.

You can clone this repository using the following command:
```bash
git clone https://github.com/NENUBioCompute/BioCo-GAT.git
```

## 2. Data preparation

### 2.1 Required inputs

The model reads a **preprocessed regional input package**. The distributed package includes participant information, aligned regional methylation matrices, and shared gene and pathway graph priors for GSE153712 and GSE144858. It is ready to use with the main experiment in Section 3.

The default package has the following location and structure:

```text
datasets/geo_public_prior_server_20261106_v1/bioco_portable/
├── manifest.json
├── patients.csv
├── regions.npy
├── region_names.npy
├── work/relational_multiscale_complete/knowledge_base/integrated_v1/
│   ├── gene_xref.tsv
│   └── edges_gene_pathway_leaf.tsv
└── results/relational_multiscale_complete/graph/
    └── hyperedge_embeddings.npz
```

| File | Contents |
| --- | --- |
| `manifest.json` | Input version, provenance, and file SHA256 checksums |
| `patients.csv` | Sample identifiers, cohort, diagnosis labels, age, blood cell composition, and related metadata |
| `regions.npy` | Participant-by-region methylation matrix; rows follow the participant table |
| `region_names.npy` | Region identifiers in matrix column order |
| `gene_xref.tsv` | Gene identifier mappings |
| `edges_gene_pathway_leaf.tsv` | Gene-to-pathway connections |
| `hyperedge_embeddings.npz` | Pretrained graph embeddings |

**This package contains no ADNI participants.** The participant table and matrix contain only the two GEO cohorts. The data format version is `geo_public_v1`; the default graph prior is **`prior_server_20261106_v1`**, with an embedding shape of **21,041 × 16**. Provenance fingerprints and the graph prior version are recorded in `manifest.json`. Filtering participant cohorts does not change the upstream discovery history of the graph priors.

Training starts from these processed inputs. Processing raw IDAT files requires separate preprocessing and regional feature preparation; this repository does not include a complete pipeline from IDAT files to every model input. 

If your input package is stored elsewhere, specify its location with `--data` when initializing an experiment, as shown in Section 3.

### 2.2 Small, class-balanced demonstration data

The repository includes a real GEO sample subset for testing the workflow without downloading the full CpG matrices. Samples are selected by diagnosis, without replacement, using random seed **17**: **10 CN and 10 AD participants from each cohort**, or **40 participants in total**. All 372,594 CpGs are retained for each selected participant; no CpG columns or methylation values are truncated or refitted.

| Included data | Location | Size / scope |
| --- | --- | --- |
| GSE153712 CpG demo | [beta_common.npy](work/inputs/class_balanced_demo_v1/GSE153712/beta_common.npy) | 20 participants; about 28.4 MiB |
| GSE144858 CpG demo | [beta_common.npy](work/inputs/class_balanced_demo_v1/GSE144858/beta_common.npy) | 20 participants; about 28.4 MiB |
| Demo phenotypes and probe order | [CpG demo directory](work/inputs/class_balanced_demo_v1/) | Aligned phenotype tables, common probes, selected sample IDs, and checksums |
| Matching regional demo | [Regional demo package](datasets/geo_class_balanced_demo_v1/bioco_portable/) | The same 40 participants, all 33,502 regions, and the default graph prior |

**How to obtain the demo:** clone this repository or download its ZIP archive and extract it. These files are included directly in the repository and do not require ADNI access or a separate data download. Do not rename the input directories or change the file order recorded in the manifests.

Run a quick end-to-end check after installing the dependencies:

```bash
python server/pipeline.py init --run-id geo_demo_001 --profile smoke --device cpu --seeds 17
python server/pipeline.py preflight --run-id geo_demo_001
python server/pipeline.py run --run-id geo_demo_001
```

The smoke profile selects the 40-participant regional demo by default. It trains BioCo-GAT, evaluates it on the GSE144858 demo participants, generates a report, and independently validates the outputs. **This deliberately small, class-balanced subset is for demonstration only. Its performance is not a reproduction of the paper or a formal estimate of model generalization.** Formal mode rejects demo-only input packages.

The CpG demo can also check the Prepare export step:

```bash
python scripts/prepare_workspace.py --config config/pipeline_demo.yaml --run-id demo_prepare_001 --stage export
```

This writes aligned demonstration inputs to `results/demo_prepare_001/00_prepare/`. Reducing participant count does not reduce the full CpG graph size. Demo Prepare outputs cannot initialize a formal graph run.

The full CpG matrices under `work/inputs/preprocessing_v1/` are not tracked in Git. They are not required for the main experiment, which reads the bundled regional package in Section 2.1. That full regional package remains the default for formal mode. For a smoke check on the full regional package, explicitly pass `--data datasets/geo_public_prior_server_20261106_v1/bioco_portable`.

Original cohort data are available through [GEO GSE153712](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE153712) and [GEO GSE144858](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE144858). Those downloads require preprocessing before they can replace the processed matrices; they are not drop-in replacements for these inputs. See the provenance documentation for the preprocessing requirements.

### 2.3 Obtaining ADNI data 

1. Visit the [official ADNI data access page](https://adni.loni.usc.edu/data-samples/adni-data/) and review the Data Use Agreement and publication policies.
2. Select **Apply for Access through IDA** and submit your institutional information and proposed research use. Once approved, sign in to the [LONI Image and Data Archive (IDA)](https://ida.loni.usc.edu/) to download the data.
3. Obtain the blood DNA methylation data and accompanying clinical information needed to match participants, visits, diagnoses, and clinical variables. Refer to the official [Genetics & Related - Omics page](https://adni.loni.usc.edu/data-samples/adni-data/genetics-related-omics/) for methylation data information. Available files and versions depend on your approved access.
4. Complete preprocessing, sample matching, and regional feature preparation locally. Record data versions, download dates, and file checksums.

Follow the ADNI Data Use Agreement and keep credentials and participant data in your authorized local environment. Raw ADNI data, processed participant data, and mixed-cohort input packages containing ADNI are not distributed with this repository.

To evaluate ADNI, prepare a local three-cohort input package using diagnosis revision `adni_labels_20261102`, then create a separate experiment with `init --data "/path/to/authorized/bioco_portable"`. Raw ADNI downloads cannot be used directly as files in the GEO input package. The program identifies external evaluation cohorts from the input package; reporting and validation support both the two-cohort GEO package and the authorized three-cohort package.

### 2.4 ADNI labels and sample selection

ADNI inputs use diagnosis revision `adni_labels_20261102`. Sample-specific correction rules are stored in `bioco_comparison/vendor/adni_diagnosis_corrections.json`.

Apply each correction only to the listed samples, not to every visit from the same participant. Select the latest visit before applying the CN/AD eligibility filter. If that visit is classified as MCI, exclude it from the binary task rather than substituting an earlier CN or AD visit. The input manifest and participant table must match the regional matrix and pass file integrity checks.

## 3. Running the main experiment

After installing the environment, run the following commands with the bundled GEO inputs:

```bash
# Initialize an experiment with an unused run ID
python server/pipeline.py init --run-id bioco_main_001 --device cuda

# Check input readability, sample coverage, and diagnosis labels
python server/pipeline.py preflight --run-id bioco_main_001

# Train, evaluate, generate the report, and independently validate outputs
python server/pipeline.py run --run-id bioco_main_001
```

For CPU execution, replace `--device cuda` with `--device cpu` in the initialization command. Use `--device auto` to select the device automatically.

To use an input package in another directory:

```bash
python server/pipeline.py init --run-id bioco_main_002 --device cuda --data /path/to/bioco_portable
```

Quote paths containing spaces. Use a new run ID whenever inputs, code, or training parameters change.

### Default training settings

| Parameter | Default |
| --- | --- |
| Random seeds | 0, 17, 42, 123, 666 |
| Source training/validation split | 80% / 20%, stratified by diagnosis |
| Selected regions | 480 |
| Maximum training epochs | 50 |
| Feature views | raw and relative; selected using source validation data |
| External classification threshold | Selected on source validation data and then frozen; a fixed 0.5 threshold is also reported |

The model includes clinical background modeling, out-of-fold calibration within source training data, conditional background adjustment, GATv2, and noise consistency training.

### Running individual stages and checking status

```bash
python server/pipeline.py run --run-id bioco_main_001 --stage train
python server/pipeline.py run --run-id bioco_main_001 --stage evaluate
python server/pipeline.py run --run-id bioco_main_001 --stage report
python server/pipeline.py accept --run-id bioco_main_001
python server/pipeline.py status --run-id bioco_main_001
```

`train` saves and locks the selected model. `evaluate` generates predictions using the frozen model. `report` aggregates metrics and generates the report. `accept` independently checks model files, participant splits, labels, and metrics. The default `run` command executes these steps in sequence.

### Low-budget smoke check

```bash
python server/pipeline.py init --run-id bioco_smoke_001 --profile smoke --device cpu
python server/pipeline.py run --run-id bioco_smoke_001
```

The smoke profile uses the bundled 40-participant demo, 16 selected regions, one training epoch, and the raw view. Outputs are labeled as smoke and must not be used as formal experimental results. See Section 2.2 for data access and a single-seed quick start.

## 4. Viewing results

Each experiment writes to its own directory:

```text
results/<run-id>/
├── run.json                         # Parameters, graph prior provenance, and input/code fingerprints
├── source_snapshot/                 # Source code snapshot for this experiment
├── logs/                            # Logs for individual stages
├── 01_main/
│   ├── experiment.json
│   ├── patient_inventory.csv
│   ├── bioco_gat/seed_*/
│   │   ├── model.joblib
│   │   ├── selection_lock.json
│   │   ├── predictions.csv
│   │   └── metrics.csv
│   └── report/
│       ├── index.html               # Open this file in a browser
│       ├── metrics_by_seed.csv
│       └── metrics_mean_std.csv
└── completion.json                  # Completion and independent validation status
```

The report lists accuracy, balanced accuracy, sensitivity, specificity, MCC, AD-class F1, and AUC separately by cohort and threshold policy. Results across seeds are summarized as means and sample standard deviations; these standard deviations are not confidence intervals. If a stage fails, check its log in `logs/`.

## 5. Knowledge graph construction and pretraining

The default experiment can use the graph priors included in the input package directly. To rebuild the graph from public prior knowledge, run the following workflow. Public prior inputs are stored in `datasets/graph_stage_inputs/`.

```bash
python graph_stage/run.py init --run-id bioco_graph_001 --profile formal --device cuda
python graph_stage/run.py run --run-id bioco_graph_001 --step all
python graph_stage/run.py accept --run-id bioco_graph_001 --replay
python graph_stage/run.py publish --run-id bioco_graph_001 --name bioco_graph_release_001
```

This stage integrates knowledge sources, builds the four-relation graph, performs self-supervised pretraining, and checks structural and biological criteria. Only graphs that pass formal validation can be published. Publication uses the GEO regional input package from Section 2 by default to align the new graph priors with regional features. The resulting package contains only the two GEO cohorts. In an authorized environment, use `--template datasets/adni_labels_20261102/bioco_portable` with `publish` to create a package for the three-cohort inputs.

To use a published graph in a new main experiment:

```bash
python server/pipeline.py init --run-id bioco_main_003 --device cuda --graph-release datasets/graph_releases/bioco_graph_release_001
python server/pipeline.py preflight --run-id bioco_main_003
python server/pipeline.py run --run-id bioco_main_003
```

Use either `--graph-release` or `--data`, not both. See the [graph stage command guide (Chinese)](docs/GRAPH_STAGE_COMMANDS_CN.md) for individual stages, Prepare input preparation, and validation requirements. Smoke graph outputs are for debugging only and cannot be published as formal model inputs.

## 6. Model interpretation and enrichment (optional)

After completing the main experiment with all five default seeds, analyze regional, gene, pathway, and clinical contributions from the frozen models:

```bash
python server/pipeline.py run --run-id bioco_main_001 --stage interpretation
python server/pipeline.py run --run-id bioco_main_001 --stage enrichment
```

Interpretation outputs are stored in `02_interpretation/`, and enrichment outputs in `03_enrichment/`, within the current experiment directory. Model contributions and pathway enrichment provide candidate leads; they do not directly establish biological activity or causality.

## 7. Tests

The checks include synthetic-data tests for training, frozen inference, reporting, independent validation, and detection of modified output files. They do not require downloading real ADNI data:

```bash
python -m pytest -q main_experiment/tests bioco_comparison/vendor/test_bioco.py
```

## Code reference

| Path | Purpose |
| --- | --- |
| `server/pipeline.py` | Main experiment command-line entry point |
| `server/main_pipeline.py` | Experiment initialization, execution, logging, and source snapshots |
| `main_experiment/engine.py` | BioCo-GAT training and frozen inference |
| `main_experiment/report.py` | Metric aggregation and report generation |
| `server/accept_outputs.py` | Independent output validation |
| `bioco_comparison/vendor/bioco_model.py` | Model architecture, losses, and training implementation |
| `bioco_comparison/vendor/clinical_gat_data.py` | Clinical encoding, conditional background adjustment, and regional feature selection |
| `bioco_comparison/vendor/calibration.py` | Out-of-fold calibration within source training data |
| `bioco_comparison/vendor/topology.py` | Region, gene, and pathway connections |
| `prepare_stage/` | Filtering, alignment, and preparation of processed inputs |
| `graph_stage/` | Graph construction, pretraining, validation, and publication |
| `bioco_interpretation/` | Interpretation and enrichment analysis |
