# LabLens datasets

Three datasets, built by scripts in this folder. Every number below was read from
the `manifest.json` next to each dataset or computed from the files, not typed by hand.
Datasets and images are **not committed** (they regenerate from a fixed seed);
the manifests record SHA-256 hashes so a regeneration can be checked.

| Dataset | Task | Source | Use | Size |
|---|---|---|---|---|
| `datasets/ocsr` | molecule image → SMILES | ChEMBL_37 molecules, drawn by RDKit | train / val / test | 30,000 / 1,000 / 1,000 |
| `datasets/ocsr_real` | molecule image → SMILES | public patent/literature drawings (USPTO, CLEF, JPO) | **evaluation only** | 945 (732 in scope) |
| `datasets/dose_response` | dose-response plot QA → JSON | fully synthetic (no real assay data) | train / val / test | 16,000 / 500 / 1,200 questions |

Record format (all datasets): one JSON per line with `id`, `task`, `image_path`,
`question`, `answer` (the exact text the model should emit) and `metadata`.

## Task A: `ocsr` (synthetic images of real molecules)

**Source.** ChEMBL release `ChEMBL_37` (CC BY-SA 3.0), through the REST API. Filters sent
to the server: small molecules, molecular weight 150–600. 1,774,083 molecules match; we
read 100 evenly spaced pages of 1,000 (99,910 rows) instead of the whole release, to keep
the project small and quickly reproducible. The page files and their hashes are in
`raw/chembl_manifest.json`.

**Filtering** (`filter_molecules.py`, applied in this order): single fragment, parseable,
10–40 heavy atoms, only H/C/N/O/F/P/S/Cl/Br, net charge 0, no isotope labels, and a
drawing-layout check (no two atoms closer than 0.5 bond lengths in RDKit's 2D layout,
because overlapping atoms give unreadable pictures). 99,910 rows in, **88,684 kept**.
Rejections: 5,292 multiple fragments; 2,022 heavy-atom count; 1,713 layout overlap;
1,318 net charge; 819 disallowed element; 60 isotope label; 2 duplicates.
Stereochemistry is kept; answers are canonical isomeric SMILES.

**Split** (`split.py`). By Bemis–Murcko scaffold, so the test molecules' ring systems are
never seen in training (a random split would let the model score by memorizing scaffolds).
Scaffold groups larger than 50 molecules always go to train. Pool: train 79,813 / val 4,436 /
test 4,435, **0 scaffold overlap** (asserted in the script). The released sets are seeded
samples of these: 30,000 / 1,000 / 1,000. Training examples carry `train_rank`, so the
10% / 30% / 100% subsets used for data-scaling runs are nested.

**Rendering** (`rdkit_render.py`, `configs/render.yaml`). Each molecule gets a random style
seeded by its id: black-and-white or colour atoms (measured 49% black-and-white), rotation
(50% rotated), bond width, font size, explicit methyls, polar hydrogens, noise, blur and
JPEG compression (70% saved as JPEG). The style is stored in the metadata, so any image can
be regenerated exactly.

## Task A, real-world check: `ocsr_real` (evaluation only)

The synthetic images are cleaner than real patent drawings, so we also measure on real ones.
Source: Hugging Face `Keylab/OCSR-Benchmarks`, pinned to revision
`2fdcdc59067acb36d84ddc82c1ace24c91d5ad71`, which repackages the USPTO, CLEF-IP and JPO
benchmarks. **The images were drawn by third parties and the repackaging has no licence of
its own ("see original sources").** We never train on them and never commit the images.

Cleaning (`build_real_ocsr.py`): drop unparseable labels, and drop any molecule that also
appears in the whole ChEMBL pool (contamination check, ignoring stereochemistry).

| Subset | Rows | Unparseable label | Contaminated | Selected | In scope |
|---|---|---|---|---|---|
| USPTO | 5,719 | 86 | 31 | 250 | 198 |
| CLEF | 992 | 81 | 3 | 250 | 193 |
| JPO | 449 | 0 | 4 | 445 | 341 |

"In scope" means the molecule would pass our training filter (size, elements, charge, ...).
Out-of-scope items are kept and tagged, so results can be reported for all items and for
in-scope items separately. Many real molecules are larger than our 40-heavy-atom training cap.

## Task B: `dose_response` (synthetic plots)

**This data is fully synthetic. It is not from ChEMBL or any real assay.** Every plot is drawn
from a four-parameter logistic curve, `response = bottom + (top - bottom) / (1 + (IC50/conc)^hill)`,
with random noise. The advantage: the true IC50, plateaus and completeness are known exactly,
so answers are certain. The limitation: real figures are messier than ours.

**One plot** (`dose_response_spec.py`) has 1–3 compounds (about 40/35/25%), 8–12 concentration
points over 3–6 decades (2-, 3-, half-log or 5-fold dilutions; 10-fold is impossible with 8+ points
inside 6 decades), a top dose between about 3 µM and 1 mM, axis unit nM / µM / M, 2–4 replicates,
SD / SEM / no error bars, noise of 1–8 points, Hill slope 0.6–2.5, and random styling (markers,
colour or grayscale, grid, fonts, aspect ratio, y-label wording, rare outliers, blur / noise / JPEG).
About 15% of plots are "hard": overlapping curves, high noise, extreme slopes.
Everything is drawn from a seed per plot, so each plot can be regenerated exactly.

**Questions** (`generate_dose_response.py`): 2 per plot, from IC50 (41%), max inhibition (24%),
"is the curve complete?" (25%) and "which compound is most potent?" (10%, asked only when the two
lowest IC50s differ by at least 0.5 log units). Answers are compact JSON, for example
`{"status":"ok","compound":"Cpd-B","ic50":0.31,"unit":"uM"}`.

**Ground truth** (`dose_response_truth.py`) comes from the *true generator parameters*, never from a
fit to the noisy points:
- IC50: converted to the axis unit and rounded to 3 significant figures. If the true IC50 lies
  outside the plotted range, the correct answer is `{"status":"cannot_determine",...}` (8.6% of
  IC50 questions in train).
- Max inhibition: the noise-free curve at the highest tested concentration (observed, not extrapolated).
- Complete: the curve is within 10% of its range of the bottom at the lowest concentration and of the top at
  the highest. Measured: 74.5% of train "complete" questions are `true`.

| Split | Plots | Questions | IC50 `cannot_determine` | Hard plots |
|---|---|---|---|---|
| train | 8,000 | 16,000 | 8.6% of 6,582 | 15.3% |
| val | 250 | 500 | 7.5% of 214 | 9.6% |
| test | 600 | 1,200 | 39 of 484 | 83 of 600 |

## Free-text evaluation set: `free_text` (rubric-scored, evaluation only)

200 open questions about the 600 Task B **test** plots (new questions on existing images, never trained on), five
types of 40: potency comparison, three-way ranking, curve shape, curve completeness, experiment summary. No single
gold string exists, so each item carries 1-3 yes/no **facts** (380 in total) computed from the true plot
parameters; a judge, or a person, marks each fact met / not met. Only clear-cut cases are asked (potency gaps of
at least 0.5 log10, curves not within 3 points of the completeness threshold, hill slopes <= 0.9 or >= 1.5).

Numeric tolerances: stated potency ratio within a factor of 2 (0.3 log10, as for IC50 in Task B); top plateau
within +-5 points (as for max inhibition); concentration limits within a factor of 2. The ratio and plateau
tolerances were first set looser (factor 3, +-10) and **tightened after the first look at base-model answers**,
because a model that always answered "about 10x" and "about 80%" passed 42% and 62% of those facts. With the
tighter values the same constant guesses pass 25% and 28%. The change was made before any judge was run.

Reproduce: `make data-free-text` (needs `make data-dose` first). Judge calibration: 40 items (8 per type, seeded,
ids in `calibration_ids.json`) were labeled by hand against the true values; see `eval/label_sheet.py`.

## Known limitations

- **Domain gap (Task A).** Training images look like RDKit drawings; real patents use other fonts,
  tight crops, scan noise. `ocsr_real` measures that gap, and the model is not trained on it.
- **Size cap (Task A).** Training molecules have at most 40 heavy atoms; a share of the real
  benchmark molecules is larger, so the model is expected to do worse there.
- **Task B is idealized.** One curve family, clean axes, always a log x-axis, rising curves only.
  It tests whether the model can read a plot, not whether it handles every real figure.
- **Scientific notation.** IC50 answers on molar-axis plots look like `1.33e-08`. Valid JSON, but
  harder for a language model. Watch format-compliance on those plots; switch to decimals if needed.
- **Small rare classes.** In the test set only 39 IC50 questions are unanswerable and about 127 are
  "most potent", so metrics on them carry wide confidence intervals.
- **Image hashes can differ** across matplotlib / Pillow / RDKit versions; the JSONL hashes should not.
  Versions are pinned in `uv.lock`.
- **Real-set labels are not committed.** `ocsr_real/test.jsonl` holds third-party ground-truth SMILES from a repackaging with no
  licence of its own, so it is git-ignored. `make data-real` rebuilds it (checked: byte-identical, same sha256 as the manifest and the
  frozen baseline). With the file absent, `gate verify` checks the baseline against the manifest's hash instead and prints a note;
  `manifest.json` (counts and hashes only) stays committed. Needs the ChEMBL pool from `make data-ocsr` for the contamination check.

## Reproduce

```bash
uv sync
uv run python data/download_chembl.py          # ChEMBL pages -> data/raw/
uv run python data/filter_molecules.py         # -> data/processed/molecules.jsonl
uv run python data/split.py                    # scaffold split
uv run python data/generate_ocsr.py            # Task A images + JSONL
uv run python data/download_real_ocsr.py       # real benchmark tables (pinned revision)
uv run python data/build_real_ocsr.py          # contamination-checked real eval set
uv run python data/generate_dose_response.py   # Task B plots + JSONL
uv run pytest                                  # 75 tests
```
