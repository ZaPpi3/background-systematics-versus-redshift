"""
Independent, non-JWST cross-reference for JADES candidates: measures flux
directly from the Hubble Legacy Field (HLF) v2.0 GOODS-S mosaics (deepest
public HST imaging of this field, ACS F435W/F606W/F775W/F814W/F850LP +
WFC3/IR F105W, 60mas resolution, https://archive.stsci.edu/hlsps/hlf/) --
same idea as crossmatch_hst_relics.py did for SMACS 0723, but GOODS-S's
HST imaging is dramatically deeper (this is one of the most-observed
patches of sky in astronomy) and JADES was specifically designed to
overlap it.

Each full-tile mosaic is 25000x25000 px / ~2.5GB -- far too large to
download whole for a single-position check. Since these are simple,
single-HDU, non-compressed float32 FITS images with a linear WCS (no
distortion), this streams only the rows spanning a small box around each
candidate via HTTP Range requests instead of downloading the whole file --
each row is contiguous on disk (NAXIS1 * 4 bytes), so fetching a
contiguous row range gets a full-width horizontal strip in a few MB
instead of gigabytes, then the needed columns are sliced out in memory.
"""
import io
import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.stats import sigma_clipped_stats
from photutils.aperture import CircularAperture, aperture_photometry

BASE = "https://archive.stsci.edu/hlsps/hlf/v2.0/60mas"
BANDS = {
    'F435W': f"{BASE}/hlsp_hlf_hst_acs-60mas_goodss_f435w_v2.0_sci.fits",
    'F606W': f"{BASE}/hlsp_hlf_hst_acs-60mas_goodss_f606w_v2.0_sci.fits",
    'F775W': f"{BASE}/hlsp_hlf_hst_acs-60mas_goodss_f775w_v2.0_sci.fits",
    'F814W': f"{BASE}/hlsp_hlf_hst_acs-60mas_goodss_f814w_v2.0_sci.fits",
    'F850LP': f"{BASE}/hlsp_hlf_hst_acs-60mas_goodss_f850lp_v2.0_sci.fits",
    'F105W': f"{BASE}/hlsp_hlf_hst_wfc3-60mas_goodss_f105w_v2.0_sci.fits",
}

CANDIDATES = {
    '589': SkyCoord("03h32m34.66s -27d52m43.46s", frame='icrs'),
    '809': SkyCoord("03h32m34.31s -27d52m29.78s", frame='icrs'),
}

APERTURE_ARCSEC = 4.0 * 0.063
BOX_HALF_ARCSEC = 50 * 0.063
HEADER_BYTES = 28800  # comfortably more than one 2880-byte block; header ends well before this


def fetch_header(url):
    r = requests.get(url, headers={'Range': f'bytes=0-{HEADER_BYTES - 1}'}, timeout=60)
    r.raise_for_status()
    return fits.Header.fromstring(r.content, sep='')


def header_size_bytes(header):
    # FITS headers are always a multiple of 2880 bytes; count cards to find it
    ncards = len(header) + 1  # +1 for the implicit END card
    nblocks = (ncards * 80 + 2879) // 2880
    return nblocks * 2880


def fetch_row_range(url, header, y0, y1):
    """Fetch rows [y0, y1) (0-indexed, FITS row-major, axis order matches NAXIS1 x NAXIS2)."""
    naxis1 = header['NAXIS1']
    bitpix = header['BITPIX']
    nbytes = abs(bitpix) // 8
    hdr_bytes = header_size_bytes(header)
    row_bytes = naxis1 * nbytes
    byte_start = hdr_bytes + y0 * row_bytes
    byte_end = hdr_bytes + y1 * row_bytes - 1
    r = requests.get(url, headers={'Range': f'bytes={byte_start}-{byte_end}'}, timeout=120)
    r.raise_for_status()
    dtype = '>f4' if bitpix == -32 else '>f8'
    arr = np.frombuffer(r.content, dtype=dtype).reshape(y1 - y0, naxis1)
    return arr.astype(np.float64)


def ab_mag_from_zeropoint(flux_native, zeropoint):
    if flux_native is None or flux_native <= 0:
        return None
    return -2.5 * np.log10(flux_native) + zeropoint


print(f"{'Candidate':10s} {'Band':7s} {'sigma':>8s} {'mag(AB)':>9s} {'5sig depth':>11s}")
print("-" * 55)

for band_name, url in BANDS.items():
    header = fetch_header(url)
    wcs = WCS(header)
    zeropoint = header.get('ZEROPNT')
    pixel_scale = abs(header['CD1_1']) * 3600  # arcsec/px

    r_px = APERTURE_ARCSEC / pixel_scale
    box_half_px = int(round(BOX_HALF_ARCSEC / pixel_scale))

    for cand_name, coord in CANDIDATES.items():
        x, y = wcs.world_to_pixel(coord)
        x, y = float(x), float(y)
        xi, yi = int(round(x)), int(round(y))
        naxis1, naxis2 = header['NAXIS1'], header['NAXIS2']

        if not (0 <= xi < naxis1 and 0 <= yi < naxis2):
            print(f"{cand_name:10s} {band_name:7s}    out of mosaic bounds")
            continue

        y0, y1 = max(yi - box_half_px, 0), min(yi + box_half_px + 1, naxis2)
        strip = fetch_row_range(url, header, y0, y1)  # shape (y1-y0, naxis1)

        x0, x1 = max(xi - box_half_px, 0), min(xi + box_half_px + 1, naxis1)
        box = strip[:, x0:x1]
        box_valid = np.isfinite(box) & (box != 0)  # HLF pads no-coverage with exact 0

        if box_valid.mean() < 0.3:
            print(f"{cand_name:10s} {band_name:7s}    <30% coverage in local box (edge/gap)")
            continue

        _, box_median, box_std = sigma_clipped_stats(box[box_valid], sigma=3.0)
        yy, xx = np.mgrid[y0 - yi:y1 - yi, x0 - xi:x1 - xi]
        rr = np.sqrt(yy ** 2 + xx ** 2)
        central_mask = (rr > r_px * 2.25) & box_valid
        local_bg = np.median(box[central_mask]) if central_mask.any() else box_median

        # aperture photometry directly on the small in-memory strip (local coords)
        x_local, y_local = x - x0, y - y0
        aperture = CircularAperture((x_local, y_local), r=r_px)
        flux_raw = float(aperture_photometry(box, aperture)['aperture_sum'][0])
        flux_native = flux_raw - local_bg * aperture.area
        err_native = box_std * np.sqrt(aperture.area)
        sigma = flux_native / err_native if err_native > 0 else float('nan')

        mag = ab_mag_from_zeropoint(flux_native, zeropoint)
        mag_str = f"{mag:.2f}" if mag is not None else "n/a"
        depth5 = ab_mag_from_zeropoint(5.0 * err_native, zeropoint)

        print(f"{cand_name:10s} {band_name:7s} {sigma:8.2f} {mag_str:>9s} {depth5:11.2f}")
