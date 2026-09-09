"""
Independent, non-JWST cross-reference: measures every established SMACS 0723
candidate's flux directly from RELICS' own professionally-reduced HST
mosaics (ACS F435W/F606W/F814W + WFC3/IR F105W, 60mas resolution, downloaded
from https://archive.stsci.edu/hlsps/relics/smacs0723m73/images/). This is a
genuinely new cross-reference this project hasn't used before -- a totally
different telescope/instrument/detector than NIRCam, so it's immune to the
2026-07-15 NIRCam-module-A/B background systematic by construction, and
these bands (especially F105W, at 1.05um) sit right at or blueward of
several candidates' claimed Lyman breaks, giving an independent test of
"is there really nothing there" that doesn't share any systematic with the
JWST-based measurement it's checking.

Same photometry convention as the rest of this project (fixed 0.252" radius
aperture, local-box background per the 2026-07-15 finding) adapted to HST's
electrons/s + PHOTFLAM/PHOTPLAM flux calibration instead of JWST's
MJy/sr + PIXAR_SR.
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAperture, aperture_photometry

DATA_DIR = "F:/JWST/jwst_data/relics_hst_smacs0723"
APERTURE_ARCSEC = 4.0 * 0.063  # this project's fixed physical aperture size
BOX_HALF_ARCSEC = 50 * 0.063

BANDS = {
    'F435W': ('acs_f435w_drc.fits', 'acs_f435w_wht.fits'),
    'F606W': ('acs_f606w_drc.fits', 'acs_f606w_wht.fits'),
    'F814W': ('acs_f814w_drc.fits', 'acs_f814w_wht.fits'),
    'F105W': ('wfc3ir_f105w_drz.fits', 'wfc3ir_f105w_wht.fits'),
}

CANDIDATES = {
    '287':       SkyCoord("07h22m34.16s -73d29m41.99s", frame='icrs'),
    '302':       SkyCoord("07h22m55.91s -73d29m24.09s", frame='icrs'),
    '535':       SkyCoord("07h23m17.40s -73d28m49.28s", frame='icrs'),
    '2180':      SkyCoord(ra=110.74883, dec=-73.49679, unit='deg', frame='icrs'),
    'pixscan-C': SkyCoord("07h23m06.89s -73d29m08.17s", frame='icrs'),
    'pixscan-D': SkyCoord("07h23m00.95s -73d29m39.11s", frame='icrs'),
}


def ab_mag(flux_flam, photplam):
    if flux_flam is None or flux_flam <= 0:
        return None
    return -2.5 * np.log10(flux_flam) - 5 * np.log10(photplam) - 2.408


_cache = {}


def load_band(sci_file, wht_file):
    key = sci_file
    if key in _cache:
        return _cache[key]
    with fits.open(f"{DATA_DIR}/{sci_file}") as hdul:
        data = hdul[0].data.astype(float)
        header = hdul[0].header
    with fits.open(f"{DATA_DIR}/{wht_file}") as hdul:
        wht = hdul[0].data
    wcs = WCS(header)
    valid = wht > 0
    photflam = header['PHOTFLAM']
    photplam = header['PHOTPLAM']
    pixel_scale = abs(header['CD1_1']) * 3600 if 'CD1_1' in header else abs(header['CDELT1']) * 3600
    result = (data, valid, wcs, photflam, photplam, pixel_scale)
    _cache[key] = result
    return result


print(f"{'Candidate':12s} {'Band':7s} {'in field?':>10s} {'sigma':>8s} {'mag(AB)':>9s} {'5sig depth':>11s}")
print("-" * 65)

for cand_name, coord in CANDIDATES.items():
    for band_name, (sci_file, wht_file) in BANDS.items():
        data, valid, wcs, photflam, photplam, pixel_scale = load_band(sci_file, wht_file)
        x, y = wcs.world_to_pixel(coord)
        x, y = float(x), float(y)
        ny, nx = data.shape
        r_px = APERTURE_ARCSEC / pixel_scale
        box_half_px = int(round(BOX_HALF_ARCSEC / pixel_scale))
        xi, yi = int(round(x)), int(round(y))

        if not (0 <= xi < nx and 0 <= yi < ny) or not valid[yi, xi]:
            print(f"{cand_name:12s} {band_name:7s} {'NO':>10s}")
            continue

        y0, y1 = max(yi - box_half_px, 0), min(yi + box_half_px + 1, ny)
        x0, x1 = max(xi - box_half_px, 0), min(xi + box_half_px + 1, nx)
        box = data[y0:y1, x0:x1]
        box_valid = valid[y0:y1, x0:x1]
        if box_valid.mean() < 0.3:
            print(f"{cand_name:12s} {band_name:7s} {'EDGE':>10s}")
            continue

        _, box_median, box_std = sigma_clipped_stats(box[box_valid], sigma=3.0)
        yy, xx = np.mgrid[y0 - yi:y1 - yi, x0 - xi:x1 - xi]
        rr = np.sqrt(yy ** 2 + xx ** 2)
        central_mask = (rr > r_px * 2.25) & box_valid
        local_bg = np.median(box[central_mask]) if central_mask.any() else box_median

        aperture = CircularAperture((x, y), r=r_px)
        flux_raw = float(aperture_photometry(data, aperture)['aperture_sum'][0])
        flux_native = flux_raw - local_bg * aperture.area  # electrons/s
        err_native = box_std * np.sqrt(aperture.area)
        sigma = flux_native / err_native if err_native > 0 else float('nan')

        flux_flam = flux_native * photflam
        mag = ab_mag(flux_flam, photplam)
        mag_str = f"{mag:.2f}" if mag is not None else "n/a"
        depth5 = ab_mag(5.0 * err_native * photflam, photplam)

        print(f"{cand_name:12s} {band_name:7s} {'yes':>10s} {sigma:8.2f} {mag_str:>9s} "
              f"{depth5:11.2f}" if depth5 is not None else f"{cand_name:12s} {band_name:7s} {'yes':>10s} {sigma:8.2f}")
