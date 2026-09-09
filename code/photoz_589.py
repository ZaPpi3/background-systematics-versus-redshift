"""
EAZY photo-z fit for JADES candidate #589 (tile jw01180-o029_t028), the
survivor of visual vetting + JADES-team catalog cross-match (no match in
Rieke+2023's official photometric catalog, unlike #809 which turned out to
be an exact position match to a professionally-confirmed z=6.57 galaxy).

Same convention as photoz_535.py (SMACS 0723): fixed physical aperture,
STScI's published NIRCam encircled-energy correction per band, EAZY chi2
fit with two independent template libraries. Unlike 535 (4 bands, split
across two proposals/epochs), this uses all 7 NIRCam bands from a single
tile/epoch -- the best-constrained fit run in this whole project.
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

DATA_ROOT = "F:/JWST/jwst_data_jades/mastDownload/JWST"
OUT_DIR = "F:/JWST/eazy_run"
os.makedirs(OUT_DIR, exist_ok=True)
EE_TABLE_PATH = "F:/JWST/Code/searching/Encircled_Energy_LW_ETCv2.txt"

COORD_589 = SkyCoord("03h32m34.66s -27d52m43.46s", frame='icrs')
TILE = "jw01180-o029_t028"
RED_APERTURE_RADIUS_PX = 4.0  # in F444W pixel units -- the project-wide reference aperture

# (label, path, EAZY filter number in FILTER.RES.latest -- indices confirmed
# programmatically via eazy.filters.FilterFile, not counted by hand)
BANDS = [
    ("F090W", f"{DATA_ROOT}/{TILE}_nircam_clear-f090w/{TILE}_nircam_clear-f090w_i2d.fits", 363),
    ("F115W", f"{DATA_ROOT}/{TILE}_nircam_clear-f115w/{TILE}_nircam_clear-f115w_i2d.fits", 364),
    ("F150W", f"{DATA_ROOT}/{TILE}_nircam_clear-f150w/{TILE}_nircam_clear-f150w_i2d.fits", 365),
    ("F200W", f"{DATA_ROOT}/{TILE}_nircam_clear-f200w/{TILE}_nircam_clear-f200w_i2d.fits", 366),
    ("F277W", f"{DATA_ROOT}/{TILE}_nircam_clear-f277w/{TILE}_nircam_clear-f277w_i2d.fits", 375),
    ("F356W", f"{DATA_ROOT}/{TILE}_nircam_clear-f356w/{TILE}_nircam_clear-f356w_i2d.fits", 376),
    ("F444W", f"{DATA_ROOT}/{TILE}_nircam_clear-f444w/{TILE}_nircam_clear-f444w_i2d.fits", 377),
]


def encircled_energy_fraction(filt_label, aperture_radius_arcsec):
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
    return flux_ujy / ee, err_ujy / ee, ee


DATA_PATH = eazy.DATA_PATH


def run_fit(cat_path, translate_path, template_path, run_label):
    params = {
        "CATALOG_FILE": cat_path,
        "MAIN_OUTPUT_FILE": f"cand589_{run_label}",
        "APPLY_PRIOR": "n",
        "CAT_HAS_PRIOR": "n",
        "TEMPLATES_FILE": template_path,
        "FILTERS_RES": os.path.join(DATA_PATH, "filters/FILTER.RES.latest"),
        "Z_MIN": 0.01, "Z_MAX": 20.0, "Z_STEP": 0.01,
        "PRIOR_ABZP": 23.9,
        "WAVELENGTH_FILE": os.path.join(DATA_PATH, "templates/lambda.def"),
        "TEMP_ERR_FILE": os.path.join(DATA_PATH, "templates/TEMPLATE_ERROR.eazy_v1.0"),
    }
    self = eazy.photoz.PhotoZ(param_file=None, translate_file=translate_path, zeropoint_file=None,
                              params=params, load_prior=False, load_products=False)
    self.fit_catalog(n_proc=1)
    return self


if __name__ == '__main__':
    with fits.open(BANDS[-1][1]) as hdul:  # F444W defines the project's reference aperture physical size
        red_pixel_scale = proj_plane_pixel_scales(WCS(hdul['SCI'].header))[0]

    fluxes = {}
    for label, path, filt_num in BANDS:
        flux_ujy, err_ujy, ee = measure_flux_ujy(path, COORD_589, red_pixel_scale, label)
        fluxes[label] = (flux_ujy, err_ujy, filt_num)
        print(f"{label}: EE={ee:.4f}  flux={flux_ujy:.4f} uJy (aperture-corrected)  "
              f"err={err_ujy:.4f} uJy  sigma={flux_ujy/err_ujy:.2f}")

    cat_path = os.path.join(OUT_DIR, "cat589.cat")
    translate_path = os.path.join(OUT_DIR, "zphot589.translate")
    header_cols = ["id", "z_spec"] + [f"{p}_{label}" for label in fluxes for p in ("f", "e")]
    row = ["589", "-1.0"] + [f"{v:.6f}" for label in fluxes for v in fluxes[label][:2]]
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
    ax.legend(fontsize=9); ax.set_title("JADES candidate #589: chi2(z), two independent template sets")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "589_chi2z.png"), dpi=130)

    sed_result = results["fsps"].show_fit(0, id_is_idx=True, show_fnu=1, xlim=[0.5, 5])
    sed_fig = [x for x in sed_result if hasattr(x, "savefig")][0]
    sed_fig.savefig(os.path.join(OUT_DIR, "589_sed_fit.png"), dpi=130)
    print(f"Saved plots to {OUT_DIR}")
