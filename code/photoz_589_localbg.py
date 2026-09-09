"""
Reruns photoz_589.py's exact EAZY fit (same 7 bands, same EE-correction
convention, same two template libraries) with ONE change: background is
estimated from a local 101-native-pixel-radius-equivalent box (masking out
the source's own aperture) instead of the whole-mosaic sigma-clipped
median, per the 2026-07-15 finding that the whole-image median is biased by
a real, field-spanning two-population background structure (see NOTES.md,
"A project-wide systematic background structure"). This directly answers
the open question that finding left behind: does #589's z~10.3 fit survive
once F090W (and F115W, which also flips under local bg) are no longer
treated as clean non-detections?

Box size: fixed at the same physical on-sky size in every band (3.15" half-
width, i.e. what 50px is at F444W's own ~0.063"/px scale), scaled to each
band's own pixel scale -- consistent with this project's existing
convention of expressing the aperture radius as a fixed physical size
scaled per band.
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
RED_APERTURE_RADIUS_PX = 4.0
BOX_HALF_ARCSEC = 50 * 0.063  # same physical box size used in bg_scale_comparison.py's F090W check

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


def measure_flux_ujy_localbg(path, coord, red_pixel_scale, filt_label):
    with fits.open(path) as hdul:
        data = hdul['SCI'].data
        header = hdul['SCI'].header
    wcs = WCS(header)
    pixar_sr = header['PIXAR_SR']
    valid = np.isfinite(data)
    data = np.nan_to_num(data, nan=0.0)
    _, median_global, std = sigma_clipped_stats(data[valid], sigma=3.0)  # std only -- median replaced below
    pixel_scale = proj_plane_pixel_scales(wcs)[0]
    aperture_radius_px = RED_APERTURE_RADIUS_PX * (red_pixel_scale / pixel_scale)
    aperture_radius_arcsec = aperture_radius_px * pixel_scale * 3600
    x, y = wcs.world_to_pixel(coord)
    x, y = float(x), float(y)

    aperture = CircularAperture((x, y), r=aperture_radius_px)
    flux_raw = float(aperture_photometry(data, aperture)['aperture_sum'][0])

    box_half_px = int(round(BOX_HALF_ARCSEC / (pixel_scale * 3600)))
    xi, yi = int(round(x)), int(round(y))
    ny, nx = data.shape
    y0, y1 = max(yi - box_half_px, 0), min(yi + box_half_px + 1, ny)
    x0, x1 = max(xi - box_half_px, 0), min(xi + box_half_px + 1, nx)
    box = data[y0:y1, x0:x1]
    box_valid = valid[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0 - yi:y1 - yi, x0 - xi:x1 - xi]
    rr = np.sqrt(yy ** 2 + xx ** 2)
    central_mask = rr > aperture_radius_px * 2.25
    box_vals = box[box_valid & central_mask]
    local_median = np.median(box_vals) if box_vals.size else median_global

    flux_native = flux_raw - local_median * aperture.area
    err_native = std * np.sqrt(aperture.area)
    flux_ujy = flux_native * pixar_sr * 1e6 * 1e6
    err_ujy = err_native * pixar_sr * 1e6 * 1e6

    ee = encircled_energy_fraction(filt_label, aperture_radius_arcsec)
    return flux_ujy / ee, err_ujy / ee, ee, (local_median - median_global) / std


DATA_PATH = eazy.DATA_PATH


def run_fit(cat_path, translate_path, template_path, run_label):
    params = {
        "CATALOG_FILE": cat_path,
        "MAIN_OUTPUT_FILE": f"cand589_localbg_{run_label}",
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
    with fits.open(BANDS[-1][1]) as hdul:
        red_pixel_scale = proj_plane_pixel_scales(WCS(hdul['SCI'].header))[0]

    fluxes = {}
    print(f"{'Band':6s} {'EE':>6s} {'flux(uJy)':>12s} {'err(uJy)':>10s} {'sigma':>8s} {'local-global(std units)':>24s}")
    for label, path, filt_num in BANDS:
        flux_ujy, err_ujy, ee, local_offset_std = measure_flux_ujy_localbg(path, COORD_589, red_pixel_scale, label)
        fluxes[label] = (flux_ujy, err_ujy, filt_num)
        print(f"{label:6s} {ee:6.4f} {flux_ujy:12.4f} {err_ujy:10.4f} {flux_ujy/err_ujy:8.2f} {local_offset_std:24.2f}")

    cat_path = os.path.join(OUT_DIR, "cat589_localbg.cat")
    translate_path = os.path.join(OUT_DIR, "zphot589_localbg.translate")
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
    ax.legend(fontsize=9); ax.set_title("JADES #589 (LOCAL background convention): chi2(z), two template sets")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "589_localbg_chi2z.png"), dpi=130)

    sed_result = results["fsps"].show_fit(0, id_is_idx=True, show_fnu=1, xlim=[0.5, 5])
    sed_fig = [x for x in sed_result if hasattr(x, "savefig")][0]
    sed_fig.savefig(os.path.join(OUT_DIR, "589_localbg_sed_fit.png"), dpi=130)
    print(f"Saved plots to {OUT_DIR}")
