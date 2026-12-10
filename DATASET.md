# Dataset and attribution

Sanchez-Carrillo, S. (2026). *AMR-Fold* (v4) [Data set]. Zenodo. License as listed by the versioned deposit is Creative Commons Attribution 4.0 International (CC BY 4.0). The Phase 2 project archive retained the original official metadata. The DOI and Zenodo landing page could not be independently reopened during this preparation. [Versioned deposit](https://doi.org/10.5281/zenodo.21158798) · [Record API](https://zenodo.org/api/records/21158798) · [License terms](https://creativecommons.org/licenses/by/4.0/).

| Official partition | Records | ARG | Non-ARG |
| --- | ---: | ---: | ---: |
| Train | 43,236 | 21,618 | 21,618 |
| Validation | 5,404 | 2,701 | 2,703 |
| Held-out test | 5,404 | 2,703 | 2,701 |
| Total | 54,044 | 27,022 | 27,022 |

The project measured 52,517 distinct exact protein strings across the 54,044 records. These categories describe the benchmark and do not estimate population prevalence. The deployment uses the archived aggregate results and does not require the released training, validation, or test files.

The two tracked user-facing FASTA examples are synthetic. An optional demonstration copied from the official training set is retained locally for verification and ignored by Git pending review of that record's upstream attribution and redistribution terms. The original annotation and residue sequence were retained, with only the FASTA description replaced to identify it as a demonstration. It provides no independent evaluation evidence. The release notes ask users to consult original database terms where appropriate. [CC BY 4.0 attribution guidance](https://creativecommons.org/licenses/by/4.0/).

## Upstream terms reviewed for Phase 10B

The archived Zenodo API response for record 21158798 identifies the released dataset as CC BY 4.0. Its SHA-256 is 113fba6fff62412ae13d1276c77d0f2fa4cd37a241b8046dc92557c189e1ceb7. The current API endpoint was unavailable to this review. CC BY 4.0 covers rights in the licensed material that the licensor has authority to grant. Attribution to the dataset creator and a link to the license remain part of the release documentation. [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en).

The deposit identifies MCT-ARG as the positive source and names CARD, ARG-ANNOT, MEGARes, DeepARG and NCBI RefSeq among its contributors. It names UniProtKB/Swiss-Prot as the negative source and directs users to consult original database terms. McMaster's CARD terms distinguish the CC BY 4.0 ontology from other CARD materials and specify separate academic, government, nonprofit and commercial conditions. The available metadata does not establish which terms carry through to the fitted XGBoost artifacts or whether any relevant upstream permission was obtained. The review therefore leaves public model redistribution and hosted use unresolved. [McMaster CARD terms, sections 3–5](https://card.mcmaster.ca/about) · [CARD download terms](https://card.mcmaster.ca/download/) · [Creative Commons guidance on trained models](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/).

The proposed public checkout contains only synthetic example inputs. The training-derived ARG demonstration and its provenance file remain ignored by Git.
