# AMR Sequence Lab

AMR Sequence Lab is a Streamlit research and teaching app demonstrating frozen classifiers for antimicrobial resistance (AMR) annotations in bacterial protein sequences. It compares single-protein and batch predictions, explains model scores and shows the original benchmark results.

![AMR Sequence Lab home page](docs/application.png)

## What it does

- Accepts a protein sequence or protein FASTA, with built-in synthetic examples.
- Displays the frozen 15-class prediction and an optional dedicated binary comparison.
- Processes batch FASTA up to 256 KiB, 100 records and 10,000 residues per record. The Streamlit upload transport limit is 1 MB.
- Displays archived validation and independent test metrics without needing the official test set.

The encoder uses 8,000 possible overlapping amino-acid triplets. Valid triplet counts are divided by full sequence length and passed to the models in a sparse vector. The 15-class model adds its 14 resistance-associated scores before applying the 0.16 threshold. The dedicated binary model applies the 0.28 threshold. An exact tie is non-ARG in both models.

## Independent test results

These are archived results on the same 5,404 held-out AMR-Fold v4 records. The two-class projection of the direct system counts a correct ARG decision even when the resistance subtype is incorrect.

| Configuration | Accuracy | Macro-F1 | MCC |
| --- | ---: | ---: | ---: |
| Dedicated binary XGBoost | 90.23% | 90.22% | 0.806676 |
| Direct 15-class XGBoost | 94.13% | 83.75% | 0.915902 |
| Binary prediction derived from direct XGBoost | 95.58% | 95.57% | 0.912938 |

## Run locally

Use Linux and Python 3.12. The approved benchmark ran under Python 3.12.3. The deployment verifies the scientific library pins and accepts patch releases in the Python 3.12 series.

    python3.12 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    bash start.sh

Open http://127.0.0.1:8501. For development tests, install requirements-dev.txt into the same environment and run .venv/bin/python -m pytest -q. The root Streamlit entrypoint is streamlit_app.py. Community Cloud configuration and review status are recorded separately. [Deployment status](DEPLOYMENT_STATUS.md) · [Streamlit dependency file discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).

## Research use and privacy

This is an educational prototype. Outputs are uncalibrated scores for benchmark annotations, with no clinical validation. Performance may vary on new sequence families and rare classes. The benchmark category frequencies do not estimate prevalence. [Model card](MODEL_CARD.md).

The app processes submissions in memory for the current session and contains no application code to deliberately persist or log those inputs. A hosted copy processes inputs remotely and is subject to its hosting platform's practices. Use only public or non-sensitive sequences in a hosted copy. The app disables Streamlit usage telemetry and adds no tracking.

The study used *AMR-Fold v4* by Sergio Sanchez-Carrillo (Zenodo, 2026), deposited under CC BY 4.0. [Dataset notes and attribution](DATASET.md) · [Version DOI](https://doi.org/10.5281/zenodo.21158798).

OpenAI Codex assisted implementation, testing and documentation. The displayed results come from the original locked benchmark evaluation.
