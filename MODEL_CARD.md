# Model card

The application uses two frozen CPU XGBoost classifiers from the completed AMR-Fold v4 study. It accepts protein sequences and uses full-length-normalized counts of valid overlapping 3-mers. All predictors receive the same sparse 8,000-column representation. Identifiers and provenance fields do not enter the feature vector.

| Configuration | Frozen decision | Independent test accuracy | Macro-F1 | MCC |
| --- | --- | ---: | ---: | ---: |
| Dedicated binary | Binary ARG score > 0.28 | 0.902295 | 0.902171 | 0.806676 |
| Direct multiclass | Sum of 14 ARG-category scores > 0.16, then highest-ranked ARG subtype | 0.941340 | 0.837516 | 0.915902 |
| Direct multiclass reported as binary | Same direct decision, with categories collapsed after prediction | 0.955774 | 0.955741 | 0.912938 |

An exact score tie at either decision threshold produces non-ARG. A tie between ARG subtypes uses the frozen class order. Selection used the official validation partition only. The reported test metrics summarize the 5,404 official holdout records and are loaded from the archived dashboard snapshot.

## Integrity

| Local artifact | SHA-256 |
| --- | --- |
| models/phase05/xgboost.joblib | 7a338d9de47a2162ee516537dad2044d3fb6aa885373656362f29cfbf760134b |
| models/phase06/xgboost.joblib | 499aeb52ac98b96f9eea1afe6484a543e88c7b8df425f3768327409998a6875b |
| docs/evidence/phase07c/locked-protocol.json | cc57d720ecd3af2506152cbe744f3234d871d65517043e921276c9888544bcdf |
| docs/evidence/phase04/vocabulary.csv | 69f1f55993eaa42c70186482a6b5106b2058face9ad4d6175f6d4a1a53040827 |

Startup checks artifact sizes and hashes before deserialization and verifies ordered vocabulary, encoder, scorer, library versions, class labels and policy settings. The app caches the loaded models and archived results. The hashes identify the expected artifacts for this project.

## Intended use and limitations

Use for research and education. Outputs express model agreement with curated labels. They do not establish susceptibility, clinical utility, or a resistance mechanism. Triplet counts lose long-range sequence information. Low-support categories and unfamiliar families can be harder to classify. Grouped intervals in the app account for exact sequence multiplicity and do not establish independence of related protein families.

## Publication and licensing

Public redistribution and hosted use of both model artifacts remain **unconfirmed**. They were independently fitted on the AMR-Fold v4 benchmark. The published dataset license supplies attribution and terms for licensed dataset material. The record does not identify who can authorize public release of the fitted binaries or document whether upstream terms, including the CARD terms described in the dataset review, apply to those binaries. Confirm both the model rights holder's release authority and the relevant upstream obligations for public GitHub distribution and Community Cloud hosting before releasing the artifacts. [Dataset and upstream review](DATASET.md) · [Creative Commons guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/).

MIT is the selected license for the original application source, subject to confirmation of copyright ownership and institutional requirements. The MIT license has not been applied to the source or the model files. The two artifacts remain in the local review index. [MIT license text](https://opensource.org/license/mit).
