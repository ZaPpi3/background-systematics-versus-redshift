"""
Proper (template-based, chi2-fitting) photometric-redshift estimate for
candidate 535, using EAZY (github.com/gbrammer/eazy-photoz via the eazy-py
Python bindings) instead of the crude "which sigma bin is the mid band in"
threshold classification jwstsearch.py uses for its `break_shape` field.

Uses the same 4 flux measurements already established as trustworthy this
session: F090W and F444W from jw04043 (the pointing 535 was found in), and
F115W/F150W from jw12774 (the overlapping proposal) rather than jw04043's
own F115W, which turned out to carry a single-epoch detector-artifact streak
(see NOTES.md, "535's F115W discrepancy, investigated and resolved").

Also applies a PSF encircled-energy aperture correction: every measurement
in this project uses a fixed *physical* aperture radius (same on-sky size
in every band), but NIRCam's PSF grows substantially broader with
wavelength, so that fixed aperture captures a smaller fraction of total
light in F444W than in the bluer bands -- biasing the fitted colors unless
corrected. Correction factors are read from STScI's own published NIRCam
ETC encircled-energy table (`Encircled_Energy_LW_ETCv2.txt`, fetched from
https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-performance/nircam-point-spread-functions
2026-07-13, saved alongside this script), interpolated at this project's
exact aperture radius, not an assumed/approximate PSF model.

Requires `pip install eazy` (PyPI package name is "eazy", not "eazy-py")
and `eazy.fetch_eazy_photoz()` once to clone the template/filter data.
"""
import os
import sys
import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from astropy.io import fits, ascii as io_ascii
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.stats import sigma_clipped_stats
from astropy.coordinates import SkyCoord
from photutils.aperture import CircularAperture, aperture_photometry
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import eazy
import eazy.photoz

DATA_ROOT = "F:/JWST/jwst_data/mastDownload/JWST"
OUT_DIR = "F:/JWST/eazy_run"
os.makedirs(OUT_DIR, exist_ok=True)
EE_TABLE_PATH = os.path.join(os.path.dirname(__file__), "Encircled_Energy_LW_ETCv2.txt")

COORD_535 = SkyCoord("07h23m17.40s -73d28m49.28s", frame='icrs')
RED_APERTURE_RADIUS_PX = 4.0  # in jw04043 F444W pixel units -- the project-wide reference aperture

# (label, path, EAZY filter number in FILTER.RES.latest)
BANDS = [
    ("F090W", f"{DATA_ROOT}/jw04043-o001_t001_nircam_clear-f090w/jw04043-o001_t001_nircam_clear-f090w_i2d.fits", 363),
    ("F115W", f"{DATA_ROOT}/jw12774-o002_t032_nircam_clear-f115w/jw12774-o002_t032_nircam_clear-f115w_i2d.fits", 364),
    ("F150W", f"{DATA_ROOT}/jw12774-o002_t032_nircam_clear-f150w/jw12774-o002_t032_nircam_clear-f150w_i2d.fits", 365),
    ("F444W", f"{DATA_ROOT}/jw04043-o001_t001_nircam_clear-f444w/jw04043-o001_t001_nircam_clear-f444w_i2d.fits", 377),
]


def encircled_energy_fraction(filt_label, aperture_radius_arcsec):
    """STScI's official NIRCam ETC encircled-energy fraction for `filt_label`
    at `aperture_radius_arcsec`, linearly interpolated over the published
    radius grid (0.01" steps below 0.1", 0.1"+ steps above)."""
    tbl = io_ascii.read(EE_TABLE_PATH)
    return float(np.interp(aperture_radius_arcsec, tbl['aper_radius'], tbl[filt_label]))


def measure_flux_ujy(path, coord, red_pixel_scale, filt_label):
    with fits.open(path) as hdul:
        data = hdul['SCI'].data
        header = hdul['SCI'].header
    wcs = WCS(header)
    pixar_sr = header['PIXAR_SR']
    valid = np.isfinite(data)
    data = np.nan_to_num(data, nan=0.0)
    _, median, std = sigma_clipped_stats(data[valid], sigma=3.0)  # bug-#8-fixed: masked before clipping
    pixel_scale = proj_plane_pixel_scales(wcs)[0]
    aperture_radius_px = RED_APERTURE_RADIUS_PX * (red_pixel_scale / pixel_scale)
    aperture_radius_arcsec = aperture_radius_px * pixel_scale * 3600
    x, y = wcs.world_to_pixel(coord)
    aperture = CircularAperture((x, y), r=aperture_radius_px)
    flux_native = float(aperture_photometry(data - median, aperture)['aperture_sum'][0])
    err_native = std * np.sqrt(aperture.area)
    flux_ujy = flux_native * pixar_sr * 1e6 * 1e6
    err_ujy = err_native * pixar_sr * 1e6 * 1e6

    ee = encircled_energy_fraction(filt_label, aperture_radius_arcsec)
    # Divide by the fraction of total PSF light this aperture captures --
    # a smaller fraction (broader PSF, e.g. F444W) means the true total flux
    # is larger than what the aperture measured, by 1/ee. Applying the same
    # factor to flux and error leaves S/N unchanged; it only removes the
    # band-to-band bias in *color*.
    return flux_ujy / ee, err_ujy / ee, ee


DATA_PATH = eazy.DATA_PATH


def run_fit(cat_path, translate_path, template_path, run_label):
    params = {
        "CATALOG_FILE": cat_path,
        "MAIN_OUTPUT_FILE": f"cand535_{run_label}",
        "APPLY_PRIOR": "n",  # no apparent-magnitude prior calibrated for this custom fixed small aperture -- would bias the fit if borrowed from a survey with different aperture/depth conventions
        "CAT_HAS_PRIOR": "n",
        "TEMPLATES_FILE": template_path,
        "FILTERS_RES": os.path.join(DATA_PATH, "filters/FILTER.RES.latest"),
        "Z_MIN": 0.01, "Z_MAX": 20.0, "Z_STEP": 0.01,
        "PRIOR_ABZP": 23.9,  # uJy zeropoint convention
        "WAVELENGTH_FILE": os.path.join(DATA_PATH, "templates/lambda.def"),
        "TEMP_ERR_FILE": os.path.join(DATA_PATH, "templates/TEMPLATE_ERROR.eazy_v1.0"),
    }
    self = eazy.photoz.PhotoZ(param_file=None, translate_file=translate_path, zeropoint_file=None,
                              params=params, load_prior=False, load_products=False)
    self.fit_catalog(n_proc=1)
    return self


if __name__ == '__main__':
    # Windows multiprocessing uses 'spawn', which re-imports this module in
    # each worker process -- keeping the flux measurements and catalog
    # writing here (not at module level) avoids redoing that work once per
    # spawned worker even though fit_catalog(n_proc=1) itself is single-process.
    with fits.open(BANDS[-1][1]) as hdul:  # F444W defines the project's reference aperture physical size
        red_pixel_scale = proj_plane_pixel_scales(WCS(hdul['SCI'].header))[0]

    fluxes = {}
    for label, path, filt_num in BANDS:
        flux_ujy, err_ujy, ee = measure_flux_ujy(path, COORD_535, red_pixel_scale, label)
        fluxes[label] = (flux_ujy, err_ujy, filt_num)
        print(f"{label}: EE={ee:.4f}  flux={flux_ujy:.4f} uJy (aperture-corrected)  "
              f"err={err_ujy:.4f} uJy  sigma={flux_ujy/err_ujy:.2f}")

    cat_path = os.path.join(OUT_DIR, "cat535.cat")
    translate_path = os.path.join(OUT_DIR, "zphot.translate")
    header_cols = ["id", "z_spec"] + [f"{p}_{label}" for label in fluxes for p in ("f", "e")]
    row = ["535", "-1.0"] + [f"{v:.6f}" for label in fluxes for v in fluxes[label][:2]]
    with open(cat_path, "w") as f:
        f.write("# " + " ".join(header_cols) + "\n")
        f.write(" ".join(row) + "\n")
    with open(translate_path, "w") as f:
        for label, (_, _, filt_num) in fluxes.items():
            f.write(f"f_{label} F{filt_num}\n")
            f.write(f"e_{label} E{filt_num}\n")

    fits_to_run = [
        (os.path.join(DATA_PATH, "templates/fsps_full/fsps_QSF_12_v3.param"), "fsps", "fsps_QSF_12_v3 (12 templates)"),
        (os.path.join(DATA_PATH, "templates/eazy_v1.3.spectra.param"), "v13", "eazy_v1.3 (default, fewer templates)"),
    ]
    fig, ax = plt.subplots(figsize=(7, 5))
    results = {}
    for template_path, run_label, display_label in fits_to_run:
        result = run_fit(cat_path, translate_path, template_path, run_label)
        results[run_label] = result
        zgrid, chi2 = result.zgrid, result.chi2_fit[0]
        best_i = np.argmin(chi2)
        within1 = zgrid[chi2 < chi2[best_i] + 1.0]
        print(f"{display_label}: best z={zgrid[best_i]:.2f} (chi2={chi2[best_i]:.1f}), "
              f"delta-chi2<1 range {within1.min():.2f}-{within1.max():.2f}")
        ax.plot(zgrid, chi2, label=f"{display_label}: best z={zgrid[best_i]:.2f}")
    ax.set_xlabel("redshift"); ax.set_ylabel("chi2"); ax.set_yscale("log")
    ax.legend(fontsize=9); ax.set_title("Candidate 535: chi2(z), two independent template sets")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "535_chi2z.png"), dpi=130)

    sed_result = results["fsps"].show_fit(0, id_is_idx=True, show_fnu=1, xlim=[0.5, 5])
    sed_fig = [x for x in sed_result if hasattr(x, "savefig")][0]
    sed_fig.savefig(os.path.join(OUT_DIR, "535_sed_fit.png"), dpi=130)
    print(f"Saved plots to {OUT_DIR}")
