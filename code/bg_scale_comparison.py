"""
Three-way comparison of background conventions for each key candidate's
BLUE-band (F090W) significance -- the band that drives this project's core
selection criterion (blue_sigma < 1.5 = "dropout"):
  1. whole-image sigma-clipped median (this project's original convention)
  2. small annulus, r_in/r_out = 1.5x/2.25x aperture radius (~200px area for
     F090W) -- what local_bg_recheck_all.py used, matches jwstsearch.py's
     existing local_bg_contamination_pct diagnostic
  3. medium local box, 101x101px centered on the candidate with a small
     central disk masked out -- big enough to average down small-scale
     annulus sampling noise while still being local enough to sit on one
     side of the two-population background structure found in
     bg_structure_map.py / module_seam_check2.py, not smeared across both.

If (2) and (3) agree with each other but disagree with (1), that's strong
evidence the whole-image median is the wrong convention specifically because
of the real spatial background structure (not just annulus sampling noise).
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.stats import sigma_clipped_stats
from astropy.coordinates import SkyCoord
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry

SMACS_DIR = "F:/JWST/jwst_data/mastDownload/JWST"
JADES_DIR = "F:/JWST/jwst_data_jades/mastDownload/JWST"
APERTURE_ARCSEC = 4.0 * 0.063
BOX_HALF = 50  # 101x101 box

CANDIDATES_BLUE = {
    '287':      (SMACS_DIR, 'jw02736-o001_t001', 'f090w', SkyCoord("07h22m34.16s -73d29m41.99s")),
    '302':      (SMACS_DIR, 'jw04043-o001_t001', 'f090w', SkyCoord("07h22m55.91s -73d29m24.09s")),
    '535':      (SMACS_DIR, 'jw04043-o001_t001', 'f090w', SkyCoord("07h23m17.40s -73d28m49.28s")),
    '2180':     (SMACS_DIR, 'jw04043-o001_t001', 'f090w', SkyCoord("07h22m59.72s -73d29m48.44s")),
    'pixscan-C': (SMACS_DIR, 'jw04043-o001_t001', 'f090w', SkyCoord("07h23m06.89s -73d29m08.17s")),
    'pixscan-D': (SMACS_DIR, 'jw04043-o001_t001', 'f090w', SkyCoord("07h23m00.95s -73d29m39.11s")),
    '589':      (JADES_DIR, 'jw01180-o029_t028', 'f090w', SkyCoord("03h32m34.66s -27d52m43.46s")),
    '809':      (JADES_DIR, 'jw01180-o029_t028', 'f090w', SkyCoord("03h32m34.31s -27d52m29.78s")),
}

_cache = {}


def load(base_dir, obs_key, band):
    key = (base_dir, obs_key, band)
    if key in _cache:
        return _cache[key]
    path = f"{base_dir}/{obs_key}_nircam_clear-{band}/{obs_key}_nircam_clear-{band}_i2d.fits"
    with fits.open(path) as hdul:
        data = hdul['SCI'].data
        header = hdul['SCI'].header
    wcs = WCS(header)
    valid_mask = np.isfinite(data)
    data_filled = np.nan_to_num(data, nan=0.0)
    mean, median, std = sigma_clipped_stats(data_filled[valid_mask], sigma=3.0)
    pixel_scale = proj_plane_pixel_scales(wcs)[0] * 3600
    result = (data_filled, valid_mask, wcs, median, std, pixel_scale)
    _cache[key] = result
    return result


print(f"{'Candidate':12s} {'sig(whole-image)':>18s} {'sig(small annulus)':>20s} {'sig(101x101 box)':>18s} "
      f"{'box median - whole median':>28s}")
print("-" * 105)

for name, (base_dir, obs_key, band, coord) in CANDIDATES_BLUE.items():
    data, valid_mask, wcs, median_g, std_g, pixel_scale = load(base_dir, obs_key, band)
    x, y = wcs.world_to_pixel(coord)
    x, y = float(x), float(y)
    r_px = APERTURE_ARCSEC / pixel_scale
    aperture = CircularAperture((x, y), r=r_px)
    flux_raw = float(aperture_photometry(data, aperture)['aperture_sum'][0])

    # convention 1: whole-image median
    flux1 = flux_raw - median_g * aperture.area
    sigma1 = flux1 / (std_g * np.sqrt(aperture.area))

    # convention 2: small annulus
    ann = CircularAnnulus((x, y), r_in=r_px * 1.5, r_out=r_px * 2.25)
    amask = ann.to_mask(method='center')
    avals = amask.multiply(data)
    avals = avals[amask.data > 0]
    local_bg2 = np.median(avals)
    flux2 = flux_raw - local_bg2 * aperture.area
    sigma2 = flux2 / (std_g * np.sqrt(aperture.area))

    # convention 3: medium 101x101 box, masking out central r=2.25x aperture disk
    xi, yi = int(round(x)), int(round(y))
    box = data[yi - BOX_HALF:yi + BOX_HALF + 1, xi - BOX_HALF:xi + BOX_HALF + 1]
    box_valid = valid_mask[yi - BOX_HALF:yi + BOX_HALF + 1, xi - BOX_HALF:xi + BOX_HALF + 1]
    yy, xx = np.mgrid[-BOX_HALF:BOX_HALF + 1, -BOX_HALF:BOX_HALF + 1]
    rr = np.sqrt(yy**2 + xx**2)
    central_mask = rr > r_px * 2.25
    box_vals = box[box_valid & central_mask]
    local_bg3 = np.median(box_vals) if box_vals.size else median_g
    flux3 = flux_raw - local_bg3 * aperture.area
    sigma3 = flux3 / (std_g * np.sqrt(aperture.area))

    print(f"{name:12s} {sigma1:18.2f} {sigma2:20.2f} {sigma3:18.2f} {local_bg3 - median_g:28.6f}")
