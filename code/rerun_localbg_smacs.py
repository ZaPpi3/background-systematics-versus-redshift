"""
Re-runs jwstsearch.py's REAL process_pointing()/deduplicate_candidates()
against the already-downloaded SMACS 0723 mosaics (no redownload), same
technique verify_fix.py used to verify the bug-#8 fix -- but this time
patches in the 2026-07-15 local-box background fix for blue_sigma/mid_sigma
specifically (the low-significance, selection-critical measurements the
confirmed NIRCam module A/B background structure biases -- red_sigma is
left on the whole-image median since it's orders of magnitude past the
detection threshold either way and unaffected in practice).

This answers the open question NOTES.md flagged as the top remaining
priority: of the 32 raw candidates the bug-#8-corrected pipeline produces
at its existing thresholds, how many survive once blue/mid significance is
computed the way this session's investigation showed is actually correct?
"""
import os
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

SCRIPT_PATH = os.path.join(os.path.dirname(__file__), 'jwstsearch.py')
with open(SCRIPT_PATH, encoding='utf-8') as f:
    lines = f.readlines()

header = ''.join(lines[:43])
functions = ''.join(lines[168:620])

LOCAL_BG_HELPER = '''
def _local_box_flux(data, valid_mask, x, y, aperture_radius_px, median_global):
    """2026-07-15 patch: local-box background instead of the whole-image
    median, sized as a fixed physical box (same ratio as this project's
    other 2026-07-15 local-bg checks: box half-width = 12.5x the aperture
    radius, i.e. 50px at the reference 4px/0.063"-per-px convention)."""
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

        # 2026-07-15 perf patch: cheap red_sigma+concentration pre-check so
        # the expensive local-box background recomputation below only runs
        # for the small fraction of sources that could possibly pass the
        # full cut, not all ~2500-3700 raw DAOStarFinder detections/pointing.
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

        # 2026-07-15 LOCAL-BG PATCH: only recompute using the (expensive)
        # local-box background for sources that already cleared the cheap
        # red_sigma+concentration bar -- see NOTES.md "A project-wide
        # systematic background structure" for why the whole-image median
        # is confirmed biased here (NIRCam module A/B).
        if _passes_prefilter:
            flux_blue = _local_box_flux(data_blue, valid_mask_blue, x_blue, y_blue, blue_aperture_radius, median_b)
            blue_sigma = flux_blue / (std_b * np.sqrt(aperture_blue.area))
            if mid_in_field:
                flux_mid = _local_box_flux(data_mid, valid_mask_mid, x_mid, y_mid, mid_aperture_radius, median_m)
                mid_sigma = flux_mid / (std_m * np.sqrt(aperture_mid.area))
"""

assert PREFILTER_OLD in functions, "PREFILTER_OLD pattern not found -- jwstsearch.py's source has changed"
assert SIGMA_OLD in functions, "SIGMA_OLD pattern not found -- jwstsearch.py's source has changed"
functions = functions.replace(PREFILTER_OLD, PREFILTER_NEW)
functions = functions.replace(SIGMA_OLD, SIGMA_NEW)

namespace = {}
exec(compile(header + LOCAL_BG_HELPER + functions, SCRIPT_PATH, 'exec'), namespace)

namespace['CUTOUT_DIR'] = 'F:/JWST/rerun_localbg_cutouts_smacs'

process_pointing = namespace['process_pointing']
deduplicate_candidates = namespace['deduplicate_candidates']
format_candidate_photometry = namespace['format_candidate_photometry']

DATA_ROOT = "F:/JWST/jwst_data/mastDownload/JWST"
POINTINGS = [
    ("jw02736-o001_t001",
     f"{DATA_ROOT}/jw02736-o001_t001_nircam_clear-f090w/jw02736-o001_t001_nircam_clear-f090w_i2d.fits",
     f"{DATA_ROOT}/jw02736-o001_t001_nircam_clear-f444w/jw02736-o001_t001_nircam_clear-f444w_i2d.fits",
     "f200w",
     f"{DATA_ROOT}/jw02736-o001_t001_nircam_clear-f200w/jw02736-o001_t001_nircam_clear-f200w_i2d.fits"),
    ("jw04043-o001_t001",
     f"{DATA_ROOT}/jw04043-o001_t001_nircam_clear-f090w/jw04043-o001_t001_nircam_clear-f090w_i2d.fits",
     f"{DATA_ROOT}/jw04043-o001_t001_nircam_clear-f444w/jw04043-o001_t001_nircam_clear-f444w_i2d.fits",
     "f115w",
     f"{DATA_ROOT}/jw04043-o001_t001_nircam_clear-f115w/jw04043-o001_t001_nircam_clear-f115w_i2d.fits"),
]

if __name__ == '__main__':
    all_candidates = []
    for obs_key, f090w_path, f444w_path, mid_filter, mid_path in POINTINGS:
        all_candidates.extend(process_pointing(obs_key, f090w_path, f444w_path, mid_filter, mid_path))

    all_candidates = deduplicate_candidates(all_candidates)

    print("\n==========================================================")
    print(f" TOTAL after local-bg patch: {len(all_candidates)} candidate(s)")
    print("==========================================================")
    for cand in all_candidates:
        print(f"[{cand['obs_key']}] #{cand['id']}: RA/Dec ({cand['ra']:.5f}, {cand['dec']:.5f}) | "
              f"{format_candidate_photometry(cand)}")
