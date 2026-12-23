# T2* task-specific assessment | v23.0.0

This is a **methods subset** for technical review. The repository is prepared for author review before release. No dataset, subject identifiers, fitted weights, external test data, access tokens or study-level predictions are distributed. No permission to redistribute any dataset is implied.

## Reproduction

Run the following commands from the unpacked directory. The first two tests use synthetic arrays. No network is needed after installation.

```shell
python -m pip install -r requirements.txt
python -B smoke.py
python -B primary.py
```

For an authorized reconstruction, use `python -B primary.py --data /path/to/arrays`. Supply six NumPy files in a separate access-controlled directory. No object arrays or identifiers are needed. All rows must represent the same participant order across files. Validate row linkage against your local study manifest before stripping identifiers. Hold out entire acquisition sites. Use identical site coding and library versions for exact folds.

| File | Array |
|---|---|
| clinical.npy | n × 6 floating values in age, recorded sex, APOE ε4 dose, ADAS13, MMSE, MoCA order. Missing values are NaN. |
| roi.npy | n × 1320 global T1 measurements in 110 regions with 12 measurements each |
| local.npy | n × 2048 × 45 native T2* features, float32. Use local_features.features on batches of three-slice patches of shape (candidates,3,15,15). |
| hit.npy | n × 2048 Boolean matches to reading marks on the same slice and within 2 mm in plane |
| labels.npy | n integer values 0 or 1 indicating a negative or positive reading. Include positives with no matching proposal. |
| sites.npy | n fixed-width strings with one site code per examination |

The 791-person reference gave AUROCs 0.58994046 (B0), 0.82994757 (B3) and 0.82164756 (B2-add). The paired difference compares B2-add to B0. statistics_site.contrast uses the same site draws across predictions, with a half credit for ties and percentile bounds conditional on the fitted scores. Do not use the test outcomes for operating point selection.

For the fixed-centre localization experiment use scale.fixed on each aligned array of 24 features per location and scale.summary on the two candidate score matrices. Use per-scan spacing in z,y,x order at native resolution. For the simulated grids use 9³ samples spaced 1.5 mm and 5³ samples spaced 3 mm at the original candidate centres after Gaussian prefiltering along decimated axes and trilinear interpolation. The input arrays retain 2048 valid positions per scan. Use the same hit array and supply the count of recorded marks, including unreachable marks. The model here differs from the 45-feature B3 model.

## Synthetic verification

Use Python 3.12 in an isolated environment. Install the five dependencies in requirements.txt and run `python -B smoke.py` from this directory. A CPU is sufficient. The test constructs random tensors and mock site labels. It checks dimensions, trainable parameter counts, forward/backward passes, the active classification head, imputation and scaling, matching with tied scores, a nested stack including masked test outcomes, and separate regional and fusion fits. These tests do not reproduce clinical performance.

## Modules and provenance

* voxel.py exposes S0VoxelCNN, fold_scalers, prep_clin and arm_batch. Use cdim=12 for six variables plus six indicators and n_out=3 for CSF A/T/N or 2 for paired FDG and CSF N. The fit_s0 helper defaults to three outputs. Clinical-only and pure-image pathways differ. C6 uses T1, T1 dispersion and T1 dark signal. M1 uses T1, T2* and T2* dark signal.
* local_features.py contains the T1 control patch descriptor (45 values for three slices), HGB scoring and the historical 24-column physical-shell implementation. The latter intentionally retains the published primary geometry, including repeated pairs and empty shells. The separate common-support controls are outside this package. Feed hgb_scores complete candidate arrays and Boolean matches. Never encode padded rows as negatives.
* stack.py is a **new array adapter** for the corrected nested B0, B3 and B2-add scores. Use aligned arrays for six clinical variables, 1320 T1 measurements, 2048 by 45 local features, matching flags, binary scan labels, sites and one split column. Within each outer training set the three inner fits generate fresh regional and local scores. B3 is on a decision scale. The other outputs are logistic probabilities. The adapter uses one tree worker. On the authorized 791-scan comparison, maximum absolute differences from the archived, corrected out-of-fold scores were below 1e-12 for all three outputs. Operating thresholds require an additional training-side split and are not provided by this adapter.
* dense.py provides the original attention MIL architecture. The candidate head receives no gradient under participant-only ABMIL loss. annotation.py implements the separate partial-label schedule. sparse.py uses gated top-eight logits. plane.py contains the separate 2.5D detector, not CNN-aux. scoring.py includes the offset interpolation helper, not the full transfer study.
* regional.py and fusion.py are independent FDG modules. Call configure separately for each with aligned arrays. Use 110 ordered regions by 12 features flattened per modality, and targets in FDG, N, A, T order. Pass uptake separately. Use one dataset per process. reg returns four logits and a regression score. comps returns F1–F4 components, including the shrunk score in column 3 and the unshrunk continuous score in column 4 (zero based). Only use fitting-side references with fuse. The study workflow requires nested calibration outside these routines.
* scoring.py provides FROC for 2048 valid candidates per scan. Supply a DataFrame with M and marks and a Ddict mapping string row numbers to mark-by-candidate distances in mm with ineligible pairs above 2. The original function omits budgets when no threshold qualifies. Do not infer a validated operating threshold.
* origins.csv maps verbatim functions/classes or constants to source lines and SHA-256 after LF normalization. Module imports, state adapters, stack.py, smoke.py and this documentation were prepared for review.

Imaging conversion, dataset linkage, trained models, original fold membership, every study wrapper, post hoc geometry controls and article production are outside this subset. To reproduce results, obtain authorized inputs and an institutionally approved workflow. Avoid clinical use.
