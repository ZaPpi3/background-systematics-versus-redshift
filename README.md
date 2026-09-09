# Background Systematics Versus Redshift: A Diagnostic Study of NIRCam Dropout Selection in SMACS J0723.3$-$7327 and JADES/GOODS-S

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)

Official repository for the paper **"Background Systematics Versus Redshift: A Diagnostic Study of NIRCam Dropout Selection in SMACS J0723.3$-$7327 and JADES/GOODS-S" (2026)** by Paul Jarvis. This work builds a standard two-band (F090W/F444W) Lyman-break dropout pipeline for JWST NIRCam imaging, reports the two $z\sim10$ candidates it finds under standard-practice photometry, and then uses an escalating series of controls - a random-field-position test, direct confirmation via mosaic metadata, independent archival-imaging cross-checks, and a full-candidate-list rerun - to show that both headline candidates are artifacts of a real, previously-undocumented NIRCam background systematic, not genuine high-redshift galaxies. One candidate survives the same scrutiny and is strengthened by it.

---

## 🔍 Conceptual Overview

The pipeline detects compact sources in a red (F444W) NIRCam mosaic, measures their flux in a bluer (F090W) band at the reprojected sky position, and flags sources that are bright in red but statistically absent in blue as high-redshift dropout candidates - the standard Lyman-break selection method. Every JWST NIRCam I2D mosaic used here, however, turns out to combine two physically separate detector modules that do not share a single background level, and the pipeline's original whole-image background convention silently averages across that structure. This repository documents both the first-pass candidate list that convention produces and the diagnostic sequence that overturned most of it.

## 🧠 Key Scientific Findings

- **Two $z\sim10$ candidates do not survive scrutiny.** SMACS J0723.3$-$7327 candidate 535 (first-pass $z=9.80$-$9.91$) and JADES candidate #589 (first-pass $z=10.25$-$10.36$) both looked like clean, well-constrained high-redshift dropouts under the pipeline's original whole-image background convention. A random-field-position control test shows the blue-band background offset behind their "non-detections" is not source-specific - the same ~2× excess scatter over photon noise appears at random, uninvolved sky positions. Direct inspection of each mosaic's own `HDRTAB` exposure metadata confirms the cause: every mosaic genuinely combines two separate NIRCam modules imaging adjacent-but-distinct sky patches, at a background offset that integrates to a 13-21σ-equivalent systematic over the pipeline's photometric aperture. Refitting with a corrected local background: #535 moves to $z=2.32$-$2.53$; #589 moves to $z=2.67$, independently confirmed by real detections in four archival *HST* optical bands sharing no systematics with NIRCam.
- **One candidate survives, and improves.** SMACS J0723.3$-$7327 #2180 remains a clean non-detection under every background convention tested (whole-image, small annulus, and an independent medium-box estimate), is not measurably magnified by cluster lensing (it falls outside the RELICS strong-lensing model's footprint), and its two independent EAZY template-library fits - which previously *disagreed* by a factor of ~2 in $(1+z)$ against an uninformative, flat $\chi^2(z)$ curve - now agree exactly on $z=8.30$ once the same correction is applied. No archival data of any kind exists at its position (confirmed via a tight 2″ footprint-overlap MAST search), so its status cannot presently be advanced without new observations.
- **A reusable diagnostic sequence, not a one-off fix.** The repository includes the full escalating-controls sequence used to establish the systematic: a random-position control test (rules out a per-source explanation), direct module-metadata confirmation (establishes the physical mechanism), a three-way background-convention comparison (rules out small-annulus sampling noise as the explanation), and independent non-NIRCam archival cross-checks (RELICS *HST* imaging for SMACS J0723.3$-$7327, the Hubble Legacy Field for JADES/GOODS-S), validated on an already-confirmed $z=6.57$ source before being trusted on an unconfirmed one.
- **A full-pipeline rerun shows the effect at scale.** Re-running the real detection pipeline with the corrected background convention drops SMACS J0723.3$-$7327's raw candidate count from 35 to 13 (32 to 11 after deduplication) - most of the reduction accounted for by this systematic and by a previously-known concentration-based photometric artifact, two independent failure modes that both remain necessary to screen for.

**Bottom line:** this pipeline found two headline-looking $z\sim10$ candidates, then, under its own escalating controls, traced both to a real instrumental systematic rather than genuine high-redshift galaxies - and, in the same process, identified one candidate that held up and got a *better*-constrained redshift under the corrected analysis. We think that asymmetric outcome (two candidates falling, one strengthening, under the identical correction) is itself evidence the correction is tracking something real rather than just re-tuning noise.

## ⚙️ The Computational Pipeline

1. **Source detection and photometry:** `DAOStarFinder`-based detection on the red mosaic, WCS reprojection onto the blue (and mid-band, where available) mosaic, aperture photometry, concentration index, and the original selection cut (red > 10σ, blue < 1.5σ, concentration ≥ 0.65). *(`code/jwstsearch.py`, SMACS J0723.3$-$7327; `code/jwstsearch_jades.py`, JADES/GOODS-S)*
2. **First-pass EAZY photo-z fits:** SED fitting with two independent template libraries under the original whole-image background convention, for the three candidates discussed in the paper. *(`code/photoz_535.py`, `code/photoz_589.py`, `code/photoz_2180.py`)*
3. **Random-position control test:** measures the local-annulus-vs-global-median background offset at 60 random field positions per mosaic, establishing the systematic is field-wide, not source-specific. *(`code/local_bg_control_test.py`)*
4. **Spatial structure map:** coarse spatial binning of the background level, visualizing the two-population structure. *(`code/bg_structure_map.py`)*
5. **Direct module confirmation:** reads each mosaic's own `HDRTAB` metadata to confirm and quantify the NIRCam module A/B origin of the systematic. *(`code/module_seam_check2.py`)*
6. **Three-way background-convention comparison:** whole-image vs. small-annulus vs. medium-box background, for every established candidate (paper Table 1). *(`code/bg_scale_comparison.py`)*
7. **Corrected EAZY refits:** the same SED fitting as step 2, with the local-box-corrected photometry (paper Table 2). *(`code/photoz_535_localbg.py`, `code/photoz_589_localbg.py`, `code/photoz_2180_localbg.py`)*
8. **External cross-checks:** spectroscopic-catalog and strong-lensing cross-matches for SMACS J0723.3$-$7327, and an independent archival-imaging flux measurement for both fields via HTTP-range-request streaming of large mosaics (no full-file download required). *(`code/crossmatch_noirot2023.py`, `code/crossmatch_hst_relics.py`, `code/hst_hlf_goodss_cutout.py`)*
9. **Full-pipeline rerun:** the real detection code from step 1, patched to use the corrected local background for blue/mid-band significance specifically, gated behind a cheap red-significance/concentration pre-filter for computational efficiency (paper §3.6). *(`code/rerun_localbg_smacs.py`, SMACS J0723.3$-$7327, complete; `code/rerun_localbg_jades.py`, JADES/GOODS-S, in progress)*

## 📁 Repository Structure

- `main.tex` / `main.pdf` : Manuscript and LaTeX source (plain `article` class, standard packages only - compiles as-is on Overleaf or any local LaTeX install, no extra packages to fetch).
- `code/` : All 17 scripts above, plus `Encircled_Energy_LW_ETCv2.txt` (STScI's published NIRCam encircled-energy table, used for the aperture correction in every EAZY fit).
- `figures/` : Key diagnostic and result figures referenced in the manuscript, named `firstpass_*` (original fits), `corrected_*` (post-correction refits), `control1_*` (background structure map), and `cutout_*` (candidate imaging cutouts).
- `requirements.txt` : Pinned dependency versions.

## 🔁 Reproducing the results

```bash
pip install -r requirements.txt
```

The detection pipeline (`jwstsearch.py`/`jwstsearch_jades.py`) queries MAST and downloads several hundred GB of NIRCam mosaics on first run - expect this step to dominate wall-clock time. All other scripts assume those mosaics are already present locally (see each script's `DATA_ROOT`/`DOWNLOAD_DIR` constants) and do not re-download them. The external cross-check scripts (`crossmatch_*`, `hst_hlf_goodss_cutout.py`) download much smaller archival products (spectroscopic catalogs, lensing maps, and - via HTTP range requests - only the needed pixel rows of large *HST* mosaics) and can be run independently.

```bash
python code/jwstsearch.py                 # SMACS J0723.3-7327 first-pass detection
python code/jwstsearch_jades.py            # JADES/GOODS-S first-pass detection
python code/photoz_535.py                  # first-pass EAZY fits
python code/photoz_589.py
python code/photoz_2180.py
python code/local_bg_control_test.py       # random-position control
python code/bg_structure_map.py            # spatial structure figure
python code/module_seam_check2.py          # direct module confirmation
python code/bg_scale_comparison.py         # three-way convention table
python code/photoz_535_localbg.py          # corrected EAZY refits
python code/photoz_589_localbg.py
python code/photoz_2180_localbg.py
python code/crossmatch_noirot2023.py       # external spec-z/lensing crossmatch
python code/crossmatch_hst_relics.py       # SMACS HST crossmatch
python code/hst_hlf_goodss_cutout.py       # JADES HST crossmatch
python code/rerun_localbg_smacs.py         # full corrected rerun (SMACS)
python code/rerun_localbg_jades.py         # full corrected rerun (JADES)
```

EAZY fitting requires `pip install eazy` and a one-time `eazy.fetch_eazy_photoz()` call to download template/filter data.

## ⚠️ A note on interpretation

This repository documents both a result and our own escalating audit of that result. The first-pass candidates (§3.1 of the paper) were produced by a pipeline built the standard way, using standard-practice photometry, and would look publication-ready in isolation. They are not: the diagnostic sequence in §3.2 shows the background convention behind them is measurably wrong, in a way that happens to affect exactly the measurement a dropout search depends on most. We think reporting the reversal openly - including which candidate did *not* reverse, and why that asymmetry itself is evidence the correction is real rather than an arbitrary re-tuning - is more useful than a cleaner-looking headline result, and we'd rather this repository reflect the same standard the paper argues for: check a non-detection against an independent background estimate, and against an independent instrument if one is available, before trusting what it implies about redshift.

## License

MIT - see `LICENSE`.
