"__doc__ placeholder, see below"

DOC = """
JADES analog of rerun_localbg_smacs.py: re-runs jwstsearch_jades.py's REAL
process_pointing()/deduplicate_candidates() against the already-downloaded
JADES mosaics (no redownload), patched the same way -- local-box background
for blue_sigma/mid_sigma, gated behind a cheap red_sigma+concentration
pre-filter for performance -- to see how many of JADES's ~31 previously-
vetted candidates (across the 24 non-contaminated tiles) survive the
2026-07-15 background-systematic correction, extending the check already
done for #589/#809 (the two candidates that got individual full workups)
to the rest of the field.

Excludes jw01180-o023_t019, the tile with confirmed systematic blocky
pixel-artifact contamination (see NOTES.md) -- that tile needs a real
artifact-shape veto before its ~1500 raw detections are worth re-vetting
for anything else, not just a background-convention fix.
"""
import os
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

SCRIPT_PATH = os.path.join(os.path.dirname(__file__), 'jwstsearch_jades.py')
with open(SCRIPT_PATH, encoding='utf-8') as f:
    lines = f.readlines()

header = ''.join(lines[:46])
functions = ''.join(lines[48:53]) + ''.join(lines[146:457])

LOCAL_BG_HELPER = '''
def _local_box_flux(data, valid_mask, x, y, aperture_radius_px, median_global):
    """2026-07-15 patch: local-box background instead of the whole-image
    median (box half-width = 12.5x the aperture radius, matching this
    project's other 2026-07-15 local-bg checks)."""
    box_half_px = int(round(aperture_radius_px * 12.5))
    xi, yi = int(round(float(x))), int(round(float(y)))
    ny, nx = data.shape
    y0, y1 = max(yi - box_half_px, 0), min(yi + box_half_px + 1, ny)
    x0, x1 = max(xi - box_half_px, 0), min(xi + box_half_px + 1, nx)
    box = data[y0:y1, x0:x1]
    box_valid = valid_mask[y0:y1, x0:x1]
    if box_valid.mean() < 0.3:
        local_bg = median_global
    else:
        yy, xx = np.mgrid[y0 - yi:y1 - yi, x0 - xi:x1 - xi]
        rr = np.sqrt(yy ** 2 + xx ** 2)
        central_mask = (rr > aperture_radius_px * 2.25) & box_valid
        local_bg = np.median(box[central_mask]) if central_mask.any() else median_global
    aperture = CircularAperture((x, y), r=aperture_radius_px)
    flux_raw = float(aperture_photometry(data, aperture)['aperture_sum'][0])
    return flux_raw - local_bg * aperture.area

'''

PREFILTER_OLD = """        flux_red = float(phot_red['aperture_sum'][0])
        flux_blue = float(phot_blue['aperture_sum'][0])
        flux_red_outer = float(phot_red_outer['aperture_sum'][0])

        if mid_in_field:
"""
PREFILTER_NEW = """        flux_red = float(phot_red['aperture_sum'][0])
        flux_blue = float(phot_blue['aperture_sum'][0])
        flux_red_outer = float(phot_red_outer['aperture_sum'][0])

        _prefilter_concentration = flux_red / flux_red_outer if flux_red_outer > 0 else None
        _prefilter_red_sigma = flux_red / (std_r * np.sqrt(aperture_red.area))
        _passes_prefilter = (_prefilter_red_sigma > 10.0 and _prefilter_concentration is not None
                              and _prefilter_concentration >= CONCENTRATION_MIN)

        if mid_in_field and _passes_prefilter:
"""

SIGMA_OLD = """        red_sigma = flux_red / (std_r * np.sqrt(aperture_red.area))
        blue_sigma = flux_blue / (std_b * np.sqrt(aperture_blue.area))
"""
SIGMA_NEW = """        red_sigma = flux_red / (std_r * np.sqrt(aperture_red.area))
        blue_sigma = flux_blue / (std_b * np.sqrt(aperture_blue.area))

        if _passes_prefilter:
            flux_blue = _local_box_flux(data_blue, valid_mask_blue, x_blue, y_blue, blue_aperture_radius, median_b)
            blue_sigma = flux_blue / (std_b * np.sqrt(aperture_blue.area))
            if mid_in_field:
                flux_mid = _local_box_flux(data_mid, valid_mask_mid, x_mid, y_mid, mid_aperture_radius, median_m)
                mid_sigma = flux_mid / (std_m * np.sqrt(aperture_mid.area))
"""

assert PREFILTER_OLD in functions, "PREFILTER_OLD pattern not found -- jwstsearch_jades.py's source has changed"
assert SIGMA_OLD in functions, "SIGMA_OLD pattern not found -- jwstsearch_jades.py's source has changed"
functions = functions.replace(PREFILTER_OLD, PREFILTER_NEW)
functions = functions.replace(SIGMA_OLD, SIGMA_NEW)

namespace = {}
exec(compile(header + LOCAL_BG_HELPER + functions, SCRIPT_PATH, 'exec'), namespace)

namespace['CUTOUT_DIR'] = 'F:/JWST/rerun_localbg_cutouts_jades'

process_pointing = namespace['process_pointing']
deduplicate_candidates = namespace['deduplicate_candidates']
format_candidate_photometry = namespace['format_candidate_photometry']

DATA_ROOT = "F:/JWST/jwst_data_jades/mastDownload/JWST"
MID_BAND_PREFERENCE = ['f200w', 'f150w', 'f115w', 'f277w', 'f356w']
EXCLUDE_TILES = {'jw01180-o023_t019'}  # confirmed blocky-artifact-contaminated, see NOTES.md

# Discover paired (f090w + f444w [+ mid]) pointings from what's actually on
# disk, same pairing logic jwstsearch_jades.py's own MAST-driven download
# step used (obs_key = filename up to "_nircam_", filters found by substring).
bands_by_obs = {}
for entry in os.listdir(DATA_ROOT):
    full = os.path.join(DATA_ROOT, entry)
    if not os.path.isdir(full) or '_nircam_' not in entry:
        continue
    obs_key = entry.split('_nircam_')[0]
    if obs_key in EXCLUDE_TILES:
        continue
    fname_lower = entry.lower()
    for filt in ['f090w', 'f444w'] + MID_BAND_PREFERENCE:
        if filt in fname_lower:
            fits_path = os.path.join(full, f"{entry}_i2d.fits")
            if os.path.exists(fits_path):
                bands_by_obs.setdefault(obs_key, {})[filt] = fits_path
            break

paired_pointings = []
for obs_key, bands in sorted(bands_by_obs.items()):
    if 'f090w' not in bands or 'f444w' not in bands:
        continue
    mid_filter = next((f for f in MID_BAND_PREFERENCE if f in bands), None)
    mid_path = bands[mid_filter] if mid_filter else None
    paired_pointings.append((obs_key, bands['f090w'], bands['f444w'], mid_filter, mid_path))

print(f"Found {len(paired_pointings)} paired pointings on disk (excluding {EXCLUDE_TILES}): "
      + ', '.join(p[0] for p in paired_pointings))

if __name__ == '__main__':
    all_candidates = []
    for obs_key, f090w_path, f444w_path, mid_filter, mid_path in paired_pointings:
        all_candidates.extend(process_pointing(obs_key, f090w_path, f444w_path, mid_filter, mid_path))

    all_candidates = deduplicate_candidates(all_candidates)

    print("\n==========================================================")
    print(f" TOTAL after local-bg patch (JADES, {len(paired_pointings)} tiles): {len(all_candidates)} candidate(s)")
    print("==========================================================")
    for cand in all_candidates:
        print(f"[{cand['obs_key']}] #{cand['id']}: RA/Dec ({cand['ra']:.5f}, {cand['dec']:.5f}) | "
              f"{format_candidate_photometry(cand)}")
