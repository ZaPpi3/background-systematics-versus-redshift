"""
Control test for the suspicious pattern in local_bg_recheck_all.py: every
single F090W blue-band measurement across 8 unrelated candidates in 2
different fields shifted the SAME direction (local annulus background below
the whole-image median, inflating flux/sigma). That's too systematic to be
"these particular candidates happen to sit in locally under-dense regions" --
it smells like either a real spatially-varying background/calibration
structure in these mosaics, or a bug in how the annulus/global stats are
compared.

Test: measure local-annulus-vs-global-median background offset at N random
field positions (not candidate positions, no source-selection bias) in the
same F090W mosaics. If the offset distribution centers near zero -> the
candidate-position result is special (contamination, source proximity). If
it's ALSO systematically negative -> this is a real, generic spatial
background structure in the mosaic itself, unrelated to any candidate.
"""
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry

np.random.seed(42)

MOSAICS = {
    'SMACS jw04043 F090W': "F:/JWST/jwst_data/mastDownload/JWST/jw04043-o001_t001_nircam_clear-f090w/jw04043-o001_t001_nircam_clear-f090w_i2d.fits",
    'JADES o029_t028 F090W': "F:/JWST/jwst_data_jades/mastDownload/JWST/jw01180-o029_t028_nircam_clear-f090w/jw01180-o029_t028_nircam_clear-f090w_i2d.fits",
}

RED_APERTURE_RADIUS_PX_AT_063 = 4.0  # this project's fixed physical size, expressed at F444W's 0.063"/px scale
APERTURE_ARCSEC = RED_APERTURE_RADIUS_PX_AT_063 * 0.063
LOCAL_BG_INNER_FACTOR = 1.5
LOCAL_BG_OUTER_FACTOR = 2.25
N_RANDOM = 60
EDGE_MARGIN_FRAC = 0.05  # stay away from mosaic edges


for name, path in MOSAICS.items():
    with fits.open(path) as hdul:
        data = hdul['SCI'].data
        header = hdul['SCI'].header
    wcs = WCS(header)
    valid_mask = np.isfinite(data)
    data = np.nan_to_num(data, nan=0.0)
    mean, median, std = sigma_clipped_stats(data[valid_mask], sigma=3.0)
    pixel_scale = np.abs(header['CD1_1']) * 3600 if 'CD1_1' in header else None
    if pixel_scale is None:
        from astropy.wcs.utils import proj_plane_pixel_scales
        pixel_scale = proj_plane_pixel_scales(wcs)[0] * 3600
    r_px = APERTURE_ARCSEC / pixel_scale

    ny, nx = data.shape
    margin_y, margin_x = int(ny * EDGE_MARGIN_FRAC), int(nx * EDGE_MARGIN_FRAC)

    offsets = []
    n_tried = 0
    n_used = 0
    while n_used < N_RANDOM and n_tried < N_RANDOM * 20:
        n_tried += 1
        yx = np.random.randint(margin_y, ny - margin_y)
        xx = np.random.randint(margin_x, nx - margin_x)
        r_out_px = r_px * LOCAL_BG_OUTER_FACTOR
        y0, y1 = int(yx - r_out_px - 1), int(yx + r_out_px + 2)
        x0, x1 = int(xx - r_out_px - 1), int(xx + r_out_px + 2)
        if not valid_mask[y0:y1, x0:x1].all():
            continue  # skip positions touching no-coverage, same as pipeline's edge check

        annulus = CircularAnnulus((xx, yx), r_in=r_px * LOCAL_BG_INNER_FACTOR, r_out=r_out_px)
        amask = annulus.to_mask(method='center')
        avals = amask.multiply(data)
        avals = avals[amask.data > 0]
        if avals.size < 5:
            continue
        local_bg = np.median(avals)
        offsets.append(local_bg - median)
        n_used += 1

    offsets = np.array(offsets)
    aperture_area = np.pi * r_px ** 2
    sigma_shift_equiv = offsets * aperture_area / (std * np.sqrt(aperture_area))  # what this would do to a source's sigma

    print(f"\n=== {name} ===")
    print(f"  global median={median:.6f}, std={std:.6f}, r_px={r_px:.2f}, aperture_area={aperture_area:.1f}px")
    print(f"  {n_used} random field positions (of {n_tried} tried, rest hit no-coverage)")
    print(f"  local_bg - global_median: mean={offsets.mean():.6f}, median={np.median(offsets):.6f}, "
          f"std={offsets.std():.6f}")
    print(f"  as a sigma-equivalent shift on a source's aperture flux: mean={sigma_shift_equiv.mean():.2f}sigma, "
          f"std={sigma_shift_equiv.std():.2f}sigma")
    print(f"  fraction of random positions with local_bg < global_median: "
          f"{100.0 * (offsets < 0).mean():.1f}%")
