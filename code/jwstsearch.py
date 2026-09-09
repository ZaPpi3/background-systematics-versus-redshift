import os
import sys
import numpy as np

# Windows terminals default to a legacy cp1252 codepage that can't encode the
# emoji used in the status messages below, which crashes print() immediately.
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from astropy.stats import sigma_clipped_stats
from astropy.coordinates import SkyCoord
import astropy.units as u
from astroquery.mast import Observations
from photutils.detection import DAOStarFinder
from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
from photutils.centroids import centroid_sources, centroid_com
from astropy.nddata import Cutout2D
from astropy.visualization import ZScaleInterval, ImageNormalize
from astroquery.simbad import Simbad
from astroquery.gaia import Gaia
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

AB_ZEROPOINT_JY = 3631.0  # by definition of the AB magnitude system


def flux_to_ab_mag(flux_jy):
    """Converts a flux density in Jy to an AB magnitude. None for non-positive flux."""
    if flux_jy is None or flux_jy <= 0:
        return None
    return -2.5 * np.log10(flux_jy / AB_ZEROPOINT_JY)

# -------------------------------------------------------------------------
# SETUP & SEARCH PARAMS
# -------------------------------------------------------------------------
# FIXED: Using an absolute user path to guarantee write permissions on Windows
DOWNLOAD_DIR = "C:/Users/mrzap/Desktop/JWST/jwst_data"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
CUTOUT_DIR = os.path.join(os.path.dirname(DOWNLOAD_DIR), "candidate_cutouts")

print("📡 Querying MAST Archive via explicit Sky Coordinates...")

# FIXED: Hardcoded exact epoch J2000 coordinates for the SMACS 0723 Deep Field
# This completely bypasses the problematic SIMBAD/NED online text name resolvers.
target_coordinates = SkyCoord("07h23m19.5s -73d27m15.6s", frame='icrs')

# Query a small region patch of the target field
obs_table = Observations.query_region(target_coordinates, radius="0.04 deg")

# Filter strictly for Stage 3 Calibrated Images ('calib_level' == 3 or productLevel)
# NOTE: instrument_name comes back as "NIRCAM/IMAGE" / "NIRCAM/GRISM" etc,
# never the bare string "NIRCAM", so this must be a prefix match.
instrument_name = obs_table['instrument_name'].astype(str)
jwst_obs = obs_table[
    np.char.startswith(instrument_name, 'NIRCAM') &
    (obs_table['project'] == 'JWST')
]

if len(jwst_obs) == 0:
    raise RuntimeError("No public NIRCam data found for this coordinate range.")

print(f" Found {len(jwst_obs)} observation groups. Analyzing product lists for filters...")

# -------------------------------------------------------------------------
# FETCH FILTER ENGINES & DATA PRODUCTS
# -------------------------------------------------------------------------
products = Observations.get_product_list(jwst_obs)

# A pure F090W/F444W dropout cut can't tell a genuine Lyman-break high-z
# galaxy from a smoothly-reddened lower-z dusty interloper (see NOTES.md) --
# a third, intermediate band lets us check whether flux rises gradually
# across the spectrum (dusty interloper) or jumps sharply at one point
# (real break). Different proposals/pointings were observed in different
# filter sets, so this is a preference-ordered list: whichever of these is
# actually available for a given pointing gets used as its "mid" band.
MID_BAND_PREFERENCE = ['f200w', 'f150w', 'f115w', 'f277w', 'f356w']

# Isolate Level 3 mosaics ('I2D') containing target identification wavelengths.
# We look for the detection band (F444W), the dropout/veto band (F090W), and
# any available mid band from MID_BAND_PREFERENCE.
# NOTE: products is an astropy Table, not a pandas DataFrame, so its columns
# have no .str accessor -- use numpy string ops instead.
product_filenames = np.char.lower(products['productFilename'].astype(str))
all_target_filters = ['f090w', 'f444w'] + MID_BAND_PREFERENCE
i2d_mask = products['productSubGroupDescription'] == 'I2D'

# Only download a mid band for an obs_key that could actually use one --
# an observation missing F090W or F444W can never enter paired_pointings
# regardless of what mid bands it has, so fetching its mid-band mosaics
# would just waste bandwidth/time on files that are never searched.
obs_keys_all = np.array([
    fn.split('_nircam_')[0] if '_nircam_' in fn else ''
    for fn in product_filenames
])
has_f090w = {}
has_f444w = {}
for fn, ok in zip(product_filenames[i2d_mask], obs_keys_all[i2d_mask]):
    if not ok:
        continue
    if 'f090w' in fn:
        has_f090w[ok] = True
    if 'f444w' in fn:
        has_f444w[ok] = True
dual_band_obs_keys = {ok for ok in has_f090w if has_f444w.get(ok)}

name_matches = np.zeros(len(product_filenames), dtype=bool)
for filt in ['f090w', 'f444w']:
    name_matches |= (np.char.find(product_filenames, filt) >= 0)
for filt in MID_BAND_PREFERENCE:
    mid_hit = np.char.find(product_filenames, filt) >= 0
    in_dual_band_obs = np.isin(obs_keys_all, list(dual_band_obs_keys))
    name_matches |= (mid_hit & in_dual_band_obs)

filtered_products = products[i2d_mask & name_matches]

if len(filtered_products) < 2:
    print("⚠️  Warning: Direct target filters not isolated. Broadening search to all I2D mosaics...")
    filtered_products = products[products['productSubGroupDescription'] == 'I2D']

print(f" Downloading {len(filtered_products)} processed scientific mosaics to {DOWNLOAD_DIR}...")
manifest = Observations.download_products(filtered_products, download_dir=DOWNLOAD_DIR, extension="fits")

# Map down local paths from the download manifest, pairing bands that come
# from the SAME observation (same proposal + pointing), not just the last
# file of each band seen. Different proposals point at different parts of
# the sky, so an arbitrary cross-proposal pairing would silently compare
# misaligned pixels between bands.
# NOTE: this astroquery version names the column "Local Path", not "localpath".
bands_by_obs = {}
for row in manifest:
    local_path = str(row['Local Path'])
    fname = os.path.basename(local_path).lower()
    obs_key = fname.split('_nircam_')[0]  # e.g. "jw02736-o001_t001"
    for filt in all_target_filters:
        if filt in fname:
            bands_by_obs.setdefault(obs_key, {})[filt] = local_path
            break

# A dropout search needs at least F090W+F444W from the SAME pointing --
# observations with only an f444w mosaic (no matching f090w partner) can't
# be searched at all, so we search every pointing that has a complete pair,
# not just one. A mid band is opportunistic: whichever pointing has one
# gets a break-shape classification (see process_pointing), and pointings
# without one still get searched, just without that extra check.
paired_pointings = []
for obs_key, bands in bands_by_obs.items():
    if 'f090w' not in bands or 'f444w' not in bands:
        continue
    mid_filter = next((f for f in MID_BAND_PREFERENCE if f in bands), None)
    mid_path = bands[mid_filter] if mid_filter else None
    paired_pointings.append((obs_key, bands['f090w'], bands['f444w'], mid_filter, mid_path))

# Fallback mechanism if exact match naming conventions drift in headers
if not paired_pointings:
    fits_files = [os.path.join(dp, f) for dp, dn, fn in os.walk(DOWNLOAD_DIR) for f in fn if f.endswith('.fits')]
    if len(fits_files) >= 2:
        print(f"🔄 Using manifest fallback files:\n -> Blue: {fits_files[0]}\n -> Red: {fits_files[1]}")
        paired_pointings = [("fallback", fits_files[0], fits_files[1], None, None)]
    else:
        raise FileNotFoundError("Could not locate enough compatible .fits files to execute dual-band analysis.")

print(f"🔗 Found {len(paired_pointings)} pointing(s) with matched f090w/f444w mosaics: "
      + ', '.join(f"{k} (mid={mf or 'none'})" for k, _, _, mf, _ in paired_pointings))


def extract_science_data(fits_path):
    """Opens a standard JWST Stage 3 file and extracts the primary SCI extension."""
    with fits.open(fits_path) as hdul:
        # JWST multi-extension FITS: index 1 ('SCI') contains the scientific image array
        sci_data = hdul['SCI'].data
        header = hdul['SCI'].header
    return sci_data, header


def format_candidate_photometry(cand):
    red_mag_str = f"{cand['red_mag']:.2f} AB" if cand['red_mag'] is not None else "n/a"
    blue_limit_str = f"> {cand['blue_limit_mag']:.2f} AB (5σ)" if cand['blue_limit_mag'] is not None else "n/a"
    conc_str = f"{cand['concentration']:.2f}" if cand.get('concentration') is not None else "n/a"
    contam = cand.get('local_bg_contamination_pct')
    contam_str = f"{contam:.1f}%" if contam is not None else "n/a"
    mid_filter = cand.get('mid_filter')
    mid_sigma = cand.get('mid_sigma')
    if mid_sigma is not None:
        mid_str = f"{mid_filter.upper()} {mid_sigma:.1f}σ [{cand['break_shape']}]"
    else:
        mid_str = f"n/a [{cand.get('break_shape', 'no_mid_band')}]"
    return (f"Red {cand['red_sigma']:.1f}σ ({red_mag_str}) | "
            f"Blue {cand['blue_sigma']:.1f}σ ({blue_limit_str}) | "
            f"Concentration {conc_str} | Local-bg shift {contam_str} | Mid {mid_str}")


def touches_edge(valid_mask, x, y, margin):
    x0, x1 = int(np.floor(x - margin)), int(np.ceil(x + margin)) + 1
    y0, y1 = int(np.floor(y - margin)), int(np.ceil(y + margin)) + 1
    if x0 < 0 or y0 < 0 or x1 > valid_mask.shape[1] or y1 > valid_mask.shape[0]:
        return True
    return not valid_mask[y0:y1, x0:x1].all()


def process_pointing(obs_key, f090w_path, f444w_path, mid_filter=None, mid_path=None):
    """Runs source detection + dropout discovery + cutout export for one pointing."""
    print(f"\n=== Pointing {obs_key} ===")
    print("🧬 Parsing and processing FITS data extensions...")
    data_blue, head_blue = extract_science_data(f090w_path)
    data_red, head_red = extract_science_data(f444w_path)

    # NIRCam's short-wave (f090w) and long-wave (f444w) mosaics are drizzled to
    # different pixel grids/scales, so a pixel (x, y) detected in one image does
    # NOT point at the same sky position in the other. WCS objects let us convert
    # a red-channel pixel to sky coordinates, then to the corresponding blue pixel.
    wcs_blue = WCS(head_blue)
    wcs_red = WCS(head_red)

    # JWST Stage 3 mosaics are calibrated in surface brightness (MJy/sr), not
    # flux -- PIXAR_SR (steradians/pixel) converts a summed aperture of
    # MJy/sr pixels into an actual flux density in Jy, which is what the AB
    # magnitude definition (m_AB = -2.5*log10(f_Jy / 3631)) requires.
    pixar_sr_blue = head_blue['PIXAR_SR']
    pixar_sr_red = head_red['PIXAR_SR']

    # Track which pixels actually have exposure coverage (NaN = no data) BEFORE
    # scrubbing NaNs to 0. Mosaic edges border on-sky footprint against a hard
    # NaN boundary, and DAOStarFinder mistakes that brightness discontinuity for
    # a compact source -- valid_mask lets us reject detections that sit near it.
    valid_mask_blue = np.isfinite(data_blue)
    valid_mask_red = np.isfinite(data_red)

    # Scrub edge artifacts and NaNs out of data arrays
    data_blue = np.nan_to_num(data_blue, nan=0.0)
    data_red = np.nan_to_num(data_red, nan=0.0)

    print("🔍 Calculating statistical background noise profiles...")
    # Must exclude no-coverage pixels (scrubbed to exact 0.0 above) from the
    # stats, not just from the DAOStarFinder/edge-touching logic -- sigma_clipped_stats
    # over the full array (including that ~13-15% zero-padding population) converges to
    # a stable but wrong fixed point: once std inflates enough that 0.0 sits within the
    # median's 3-sigma clip window, the zero-padding pixels stop being rejected as
    # outliers and keep inflating std indefinitely (verified: unaffected by raising
    # maxiters). Measured 8-19x std inflation across all 4 mosaics in this project when
    # this masking is skipped, silently understating every red_sigma/blue_sigma/mag this
    # function reports (found 2026-07-13 while cross-checking against a full-field pixel
    # scan -- see NOTES.md).
    mean_r, median_r, std_r = sigma_clipped_stats(data_red[valid_mask_red], sigma=3.0)
    mean_b, median_b, std_b = sigma_clipped_stats(data_blue[valid_mask_blue], sigma=3.0)

    # Optional third "mid" band: a red/blue-only cut can't tell a genuine
    # Lyman-break high-z galaxy from a smoothly-reddened lower-z dusty
    # interloper (both are "red, and not blue"). A mid-wavelength band lets
    # us check whether flux is also absent there (break is redward of mid --
    # still consistent with a real break), comparable to the red flux (break
    # is between blue and mid -- still a real break, just at lower z), or
    # partway between blue and red (a gradual rise, the signature of a smooth
    # dust-reddened continuum rather than a sharp spectral break).
    have_mid = mid_path is not None
    if have_mid:
        print(f"🌗 Mid-band available: {mid_filter} -- will check break shape, not just red/blue.")
        data_mid, head_mid = extract_science_data(mid_path)
        wcs_mid = WCS(head_mid)
        pixar_sr_mid = head_mid['PIXAR_SR']
        valid_mask_mid = np.isfinite(data_mid)
        data_mid = np.nan_to_num(data_mid, nan=0.0)
        mean_m, median_m, std_m = sigma_clipped_stats(data_mid[valid_mask_mid], sigma=3.0)
        mid_pixel_scale = proj_plane_pixel_scales(wcs_mid)[0]

    print("⚡ Running DAOStarFinder source identification on Deep-IR channel...")
    # High-redshift candidates are highly compact. We isolate objects peaking 4-sigma above noise.
    daofind = DAOStarFinder(fwhm=3.0, threshold=4.0 * std_r)
    sources = daofind(data_red - median_r)

    if sources is None or len(sources) == 0:
        print("❌ No point sources resolved above the noise floor in the red spectrum channel.")
        return []

    print(f" Isolated {len(sources)} unique point sources. Cross-matching to find dropouts...")

    # -------------------------------------------------------------------------
    # THE DROPOUT GALAXY DISCOVERY ENGINE
    # -------------------------------------------------------------------------
    discovered_candidates = []

    # The blue mosaic has ~2x finer pixels than the red one (different NIRCam
    # channels), so a 4-pixel red aperture must be widened in blue-pixel units
    # to sample the same physical patch of sky.
    red_pixel_scale = proj_plane_pixel_scales(wcs_red)[0]
    blue_pixel_scale = proj_plane_pixel_scales(wcs_blue)[0]
    red_aperture_radius = 4.0
    blue_aperture_radius = red_aperture_radius * (red_pixel_scale / blue_pixel_scale)
    if have_mid:
        mid_aperture_radius = red_aperture_radius * (red_pixel_scale / mid_pixel_scale)
        EDGE_MARGIN_MID_PX = 15 * (red_pixel_scale / mid_pixel_scale)

    # Concentration index: fraction of a source's red-band flux that falls
    # within the normal photometric aperture vs. a wider one. A true compact
    # point source puts nearly all its light in a small radius; an extended
    # galaxy or arc spreads much more of it into the outer annulus. Threshold
    # calibrated 2026-07-13 against this field's own hand-classified
    # candidates: extended galaxies/arcs/blends measured 0.36-0.63,
    # compact-looking sources measured 0.70-0.73 -- see NOTES.md.
    CONCENTRATION_OUTER_FACTOR = 2.5
    concentration_outer_radius = red_aperture_radius * CONCENTRATION_OUTER_FACTOR
    CONCENTRATION_MIN = 0.65

    # Local background annulus: measures how much a candidate's flux would
    # change if its background were estimated from the sky immediately
    # around it instead of the single global sigma-clipped median. A bright
    # neighbor sitting just outside the photometric aperture (e.g. candidate
    # 535, 2026-07-13) raises the *local* sky level without necessarily
    # showing up in a whole-mosaic median -- this is a diagnostic flag, not
    # (yet) a selection cut, since a too-close neighbor could also bias the
    # local annulus itself and it hasn't been validated as a filter.
    LOCAL_BG_INNER_FACTOR = 1.5
    LOCAL_BG_OUTER_FACTOR = 2.25

    # A WCS-reprojected centroid is only as good as the red-band centroid it
    # came from -- for blended/asymmetric sources (or any small residual
    # registration offset between the two mosaics) it can land a few pixels
    # off the true blue-band peak. A fixed-radius aperture at that slightly
    # wrong position then measures noise right next to real flux and reports
    # a false "non-detection". Re-centroid within a small local box before
    # measuring, so a nearby real source pulls the aperture onto itself
    # instead of being missed.
    RECENTER_BOX_PX = int(round(2 * blue_aperture_radius))
    if RECENTER_BOX_PX % 2 == 0:
        RECENTER_BOX_PX += 1
    RECENTER_BOX_PX = max(RECENTER_BOX_PX, 5)

    # centroid_com computes a weighted average position, which is only a
    # meaningful "center of brightness" for non-negative weights. Feeding it
    # signed, background-subtracted data lets negative noise pixels pull the
    # centroid in physically meaningless directions -- clip to zero so only
    # real positive flux can attract the centroid.
    data_blue_centroid_weights = np.clip(data_blue - median_b, 0, None)

    # Reject sources whose surrounding neighborhood touches a no-coverage (NaN)
    # region in either mosaic -- a real dropout galaxy needs a clean noise floor
    # on both sides, not a mosaic-edge artifact.
    EDGE_MARGIN_RED_PX = 15
    EDGE_MARGIN_BLUE_PX = EDGE_MARGIN_RED_PX * (red_pixel_scale / blue_pixel_scale)

    for src in sources:
        # NOTE: this photutils version names DAOStarFinder's centroid columns
        # "x_centroid"/"y_centroid" (with underscore), not "xcentroid".
        x_pos = src['x_centroid']
        y_pos = src['y_centroid']

        # Convert the red-channel detection to sky coordinates, then to the
        # corresponding pixel in the blue mosaic's own pixel grid.
        sky_position = wcs_red.pixel_to_world(x_pos, y_pos)
        x_blue, y_blue = wcs_blue.world_to_pixel(sky_position)

        if touches_edge(valid_mask_red, x_pos, y_pos, EDGE_MARGIN_RED_PX):
            continue  # too close to the red mosaic's no-coverage boundary
        if touches_edge(valid_mask_blue, x_blue, y_blue, EDGE_MARGIN_BLUE_PX):
            continue  # too close to the blue mosaic's no-coverage boundary (or off it entirely)

        # Mid band is opportunistic, not required -- a pointing lacking
        # coverage at this particular position still gets searched on
        # red/blue alone, just without a break-shape classification.
        if have_mid:
            x_mid, y_mid = wcs_mid.world_to_pixel(sky_position)
            mid_in_field = not touches_edge(valid_mask_mid, x_mid, y_mid, EDGE_MARGIN_MID_PX)
        else:
            mid_in_field = False

        # Only snap onto a local centroid if the search box actually contains a
        # resolvable peak (>3 sigma). Center-of-mass on a box of pure noise
        # will always drift toward whichever random fluctuation happens to be
        # brightest, which systematically biases the "recentered" flux upward
        # even when nothing real is there -- so recentering unconditionally
        # would trade one bug (chasing a stale, mis-centroided position) for
        # another (manufacturing marginal detections out of noise). Requiring
        # a real peak first means we only move when there's something to move to.
        half = RECENTER_BOX_PX // 2
        yb, xb = int(round(float(y_blue))), int(round(float(x_blue)))
        local_box = data_blue[max(yb - half, 0):yb + half + 1, max(xb - half, 0):xb + half + 1] - median_b
        if local_box.size and (local_box.max() / std_b) > 3.0:
            try:
                x_blue_ref, y_blue_ref = centroid_sources(
                    data_blue_centroid_weights, x_blue, y_blue,
                    box_size=RECENTER_BOX_PX, centroid_func=centroid_com,
                )
                x_blue, y_blue = float(x_blue_ref[0]), float(y_blue_ref[0])
            except Exception:
                pass  # keep the WCS-reprojected position if centroiding fails

        aperture_red = CircularAperture((x_pos, y_pos), r=red_aperture_radius)
        aperture_blue = CircularAperture((x_blue, y_blue), r=blue_aperture_radius)
        aperture_red_outer = CircularAperture((x_pos, y_pos), r=concentration_outer_radius)

        # Measure integrated fluxes
        phot_red = aperture_photometry(data_red - median_r, aperture_red)
        phot_blue = aperture_photometry(data_blue - median_b, aperture_blue)
        phot_red_outer = aperture_photometry(data_red - median_r, aperture_red_outer)

        flux_red = float(phot_red['aperture_sum'][0])
        flux_blue = float(phot_blue['aperture_sum'][0])
        flux_red_outer = float(phot_red_outer['aperture_sum'][0])

        if mid_in_field:
            aperture_mid = CircularAperture((x_mid, y_mid), r=mid_aperture_radius)
            phot_mid = aperture_photometry(data_mid - median_m, aperture_mid)
            flux_mid = float(phot_mid['aperture_sum'][0])
            mid_sigma = flux_mid / (std_m * np.sqrt(aperture_mid.area))
        else:
            flux_mid = None
            mid_sigma = None

        # Guard against a near-zero or negative outer flux (would make the
        # ratio meaningless/blow up) -- shouldn't happen for anything that
        # already passed the red_sigma>10 cut below, but the outer aperture
        # is a different measurement and isn't guaranteed positive.
        concentration = flux_red / flux_red_outer if flux_red_outer > 0 else None

        # Re-measure the background from a local annulus and see how much
        # flux_red would shift -- a large shift means the global median
        # background is a poor stand-in for this specific source's true sky
        # level (e.g. a bright neighbor's wing raising the local sky).
        local_bg_annulus = CircularAnnulus(
            (x_pos, y_pos),
            r_in=red_aperture_radius * LOCAL_BG_INNER_FACTOR,
            r_out=red_aperture_radius * LOCAL_BG_OUTER_FACTOR,
        )
        annulus_mask = local_bg_annulus.to_mask(method='center')
        annulus_values = annulus_mask.multiply(data_red)
        annulus_values = annulus_values[annulus_mask.data > 0]
        local_bg_median = np.median(annulus_values) if annulus_values.size else median_r
        flux_red_local_bg = flux_red - (local_bg_median - median_r) * aperture_red.area
        local_bg_contamination_pct = (
            100.0 * abs(flux_red - flux_red_local_bg) / flux_red if flux_red > 0 else None
        )

        # Express each band's flux as a detection significance (sigma) rather
        # than a raw flux ratio: aperture noise scales with sqrt(aperture area)
        # for uncorrelated per-pixel background noise, so flux / (std * sqrt(area))
        # is "how many sigma above the noise floor" -- a well-behaved number even
        # when flux_blue is ~0 or negative, unlike flux_red / flux_blue blowing up.
        red_sigma = flux_red / (std_r * np.sqrt(aperture_red.area))
        blue_sigma = flux_blue / (std_b * np.sqrt(aperture_blue.area))

        # THE MATHEMATICAL CRITERIA:
        # High-z galaxies must be highly radiant in Red, but statistically silent in Blue.
        # NOTE: must compare against red_sigma/blue_sigma (area-normalized), not the raw
        # flux sums against a per-pixel std -- comparing a sum to a per-pixel std with no
        # sqrt(aperture_area) factor silently turned "10 sigma" into ~1.4 sigma and "1.5
        # sigma" into ~0.1 sigma.
        if red_sigma > 10.0 and blue_sigma < 1.5 and concentration is not None and concentration >= CONCENTRATION_MIN:
            # Real measured magnitude for the red (detected) band, and a 5-sigma
            # depth LIMIT for the blue (non-detected) band -- since flux_blue is
            # itself just noise, its own magnitude is meaningless, but "how faint
            # could a real source be and still hide below our noise floor" is a
            # well-defined, literature-standard quantity.
            red_mag = flux_to_ab_mag(flux_red * pixar_sr_red * 1e6)
            blue_limit_flux_jy = 5.0 * std_b * np.sqrt(aperture_blue.area) * pixar_sr_blue * 1e6
            blue_limit_mag = flux_to_ab_mag(blue_limit_flux_jy)

            # Break-shape classification: does flux stay absent in the mid
            # band too (break_beyond_mid -- still consistent with a real,
            # even higher-z break), jump straight to red-like brightness
            # (break_between_blue_mid -- still a real break, just at lower
            # z), or land in between (smooth_dusty_interloper_like -- the
            # signature of a gradually reddened low-z dusty galaxy, not a
            # sharp spectral break)? Thresholds reuse the same 1.5/10 sigma
            # cuts already used for blue/red -- this is a simple, literal
            # classification, not a real photo-z fit.
            if mid_sigma is None:
                break_shape = 'no_mid_band'
                mid_mag = None
            elif mid_sigma < 1.5:
                break_shape = 'break_beyond_mid'
                mid_mag = None
            elif mid_sigma > 10.0:
                break_shape = 'break_between_blue_mid'
                mid_mag = flux_to_ab_mag(flux_mid * pixar_sr_mid * 1e6)
            else:
                break_shape = 'smooth_dusty_interloper_like'
                mid_mag = flux_to_ab_mag(flux_mid * pixar_sr_mid * 1e6)

            discovered_candidates.append({
                'obs_key': obs_key,
                'id': src['id'],
                'x': x_pos,
                'y': y_pos,
                'x_blue': x_blue,
                'y_blue': y_blue,
                'x_mid': float(x_mid) if mid_in_field else None,
                'y_mid': float(y_mid) if mid_in_field else None,
                'ra': sky_position.ra.deg,
                'dec': sky_position.dec.deg,
                'red_sigma': red_sigma,
                'blue_sigma': blue_sigma,
                'red_mag': red_mag,
                'blue_limit_mag': blue_limit_mag,
                'concentration': concentration,
                'local_bg_contamination_pct': local_bg_contamination_pct,
                'mid_filter': mid_filter if mid_sigma is not None else None,
                'mid_sigma': mid_sigma,
                'mid_mag': mid_mag,
                'break_shape': break_shape,
            })

    print(f" FOUND {len(discovered_candidates)} HIGH-REDSHIFT DROPOUT GALAXY CANDIDATES in {obs_key}")
    for cand in discovered_candidates:
        coord = SkyCoord(ra=cand['ra'] * u.deg, dec=cand['dec'] * u.deg, frame='icrs')
        radec_str = coord.to_string('hmsdms', precision=2)
        print(f"✨ Candidate ID [{cand['id']}]: Pixel ({cand['x']:.2f}, {cand['y']:.2f}) | "
              f"RA/Dec ({radec_str}) | {format_candidate_photometry(cand)}")

    # -------------------------------------------------------------------------
    # VISUAL VETTING: SAVE RED/BLUE CUTOUT THUMBNAILS FOR EACH CANDIDATE
    # -------------------------------------------------------------------------
    # Flux-ratio cuts alone can't tell a real dropout from a diffraction spike,
    # cosmic ray hit, or hot pixel -- that requires eyeballing the source, which
    # is why every real dropout search reviews cutouts before trusting a catalog.
    if discovered_candidates:
        os.makedirs(CUTOUT_DIR, exist_ok=True)
        print(f"🖼️  Saving cutout thumbnails to {CUTOUT_DIR}...")

        red_cutout_size = 50  # pixels, in the red (f444w) mosaic's own grid
        blue_cutout_size = int(round(red_cutout_size * (red_pixel_scale / blue_pixel_scale)))
        if have_mid:
            mid_cutout_size = int(round(red_cutout_size * (red_pixel_scale / mid_pixel_scale)))

        for cand in discovered_candidates:
            cutout_red = Cutout2D(data_red, (cand['x'], cand['y']), red_cutout_size,
                                   wcs=wcs_red, mode='partial', fill_value=0.0)
            cutout_blue = Cutout2D(data_blue, (cand['x_blue'], cand['y_blue']), blue_cutout_size,
                                    wcs=wcs_blue, mode='partial', fill_value=0.0)

            # Draw the actual photometric aperture on top of each panel. The
            # display window is deliberately wider than the aperture for
            # context, which previously made an unrelated bright neighbor in
            # the frame easy to mistake for a real detection at the candidate
            # position -- marking exactly where the flux was measured removes
            # that ambiguity.
            aperture_red_cutout = CircularAperture(cutout_red.input_position_cutout, r=red_aperture_radius)
            aperture_blue_cutout = CircularAperture(cutout_blue.input_position_cutout, r=blue_aperture_radius)

            panels = [(cutout_red, aperture_red_cutout, 'Red (F444W)'),
                      (cutout_blue, aperture_blue_cutout, 'Blue (F090W)')]

            # Mid-band panel only exists when this candidate actually fell
            # within the mid mosaic's coverage -- a pointing can have a mid
            # band available in general but still miss a particular source
            # near its edge.
            if cand.get('x_mid') is not None:
                cutout_mid = Cutout2D(data_mid, (cand['x_mid'], cand['y_mid']), mid_cutout_size,
                                       wcs=wcs_mid, mode='partial', fill_value=0.0)
                aperture_mid_cutout = CircularAperture(cutout_mid.input_position_cutout, r=mid_aperture_radius)
                panels.insert(1, (cutout_mid, aperture_mid_cutout, f'Mid ({mid_filter.upper()})'))

            fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
            if len(panels) == 1:
                axes = [axes]
            for ax, (cutout, aperture, label) in zip(axes, panels):
                norm = ImageNormalize(cutout.data, interval=ZScaleInterval())
                ax.imshow(cutout.data, origin='lower', cmap='gray', norm=norm)
                aperture.plot(ax=ax, color='lime', lw=1.5)
                ax.set_title(label)
                ax.axis('off')

            coord = SkyCoord(ra=cand['ra'] * u.deg, dec=cand['dec'] * u.deg, frame='icrs')
            fig.suptitle(f"{obs_key} | Candidate {cand['id']} | {coord.to_string('hmsdms', precision=2)}\n"
                          f"{format_candidate_photometry(cand)}", fontsize=10)
            fig.tight_layout()

            out_path = os.path.join(CUTOUT_DIR, f"candidate_{obs_key}_{cand['id']}.png")
            fig.savefig(out_path, dpi=120)
            plt.close(fig)
            print(f" -> {out_path}")

    return discovered_candidates


def deduplicate_candidates(candidates, radius=1.0 * u.arcsec):
    """Collapses candidates from different pointings that are really the same
    object on the sky (possible whenever pointings overlap), keeping the
    highest-significance detection of each duplicate group."""
    if len(candidates) < 2:
        return candidates

    coords = SkyCoord(ra=[c['ra'] for c in candidates] * u.deg,
                       dec=[c['dec'] for c in candidates] * u.deg)
    idx1, idx2, _, _ = coords.search_around_sky(coords, radius)

    # Union-find: two candidates within `radius` of each other belong to the
    # same group, and that grouping must transitively chain (A near B near C
    # means A, B, C are one group even if A and C aren't directly close).
    parent = list(range(len(candidates)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in zip(idx1, idx2):
        ri, rj = find(int(i)), find(int(j))
        if ri != rj:
            parent[rj] = ri

    groups = {}
    for i in range(len(candidates)):
        groups.setdefault(find(i), []).append(i)

    deduped = []
    for members in groups.values():
        if len(members) == 1:
            deduped.append(candidates[members[0]])
            continue
        best = max(members, key=lambda i: candidates[i]['red_sigma'])
        dropped = ', '.join(f"[{candidates[i]['obs_key']}] #{candidates[i]['id']}"
                             for i in members if i != best)
        print(f"🔁 Merged {len(members)} detections of the same sky position within "
              f"{radius} (kept [{candidates[best]['obs_key']}] #{candidates[best]['id']}, "
              f"dropped: {dropped})")
        deduped.append(candidates[best])
    return deduped


# -------------------------------------------------------------------------
# RUN THE FULL SEARCH ACROSS EVERY PAIRED POINTING
# -------------------------------------------------------------------------
all_candidates = []
for obs_key, f090w_path, f444w_path, mid_filter, mid_path in paired_pointings:
    all_candidates.extend(process_pointing(obs_key, f090w_path, f444w_path, mid_filter, mid_path))

# Overlapping pointings can rediscover the same physical object twice --
# collapse those before reporting/cross-matching so it isn't double-counted.
all_candidates = deduplicate_candidates(all_candidates)

# -------------------------------------------------------------------------
# GRAND SUMMARY ACROSS ALL POINTINGS
# -------------------------------------------------------------------------
print("\n  🛰️  SEARCH COMPLETE")
print("==========================================================")
print(f" FOUND {len(all_candidates)} HIGH-REDSHIFT DROPOUT GALAXY CANDIDATES "
      f"ACROSS {len(paired_pointings)} POINTING(S)")
print("==========================================================\n")

if all_candidates:
    for cand in all_candidates:
        coord = SkyCoord(ra=cand['ra'] * u.deg, dec=cand['dec'] * u.deg, frame='icrs')
        radec_str = coord.to_string('hmsdms', precision=2)
        print(f"✨ [{cand['obs_key']}] Candidate ID [{cand['id']}]: RA/Dec ({radec_str}) | "
              f"{format_candidate_photometry(cand)}")
else:
    print("🛸 No high-redshift dropouts detected in this data batch. The objects found are standard foreground stars or low-redshift systems.")

# -------------------------------------------------------------------------
# CATALOG CROSS-MATCH: IS THIS A KNOWN OBJECT OR SOMETHING NEW?
# -------------------------------------------------------------------------
# A blue-dropout signature isn't proof of a real discovery -- SMACS 0723 has
# been imaged and cataloged extensively since JWST's first-light release, so
# most genuine sources here are already known. Querying SIMBAD (general
# astronomical catalog) and Gaia (foreground stars) at each candidate's
# position is a fast way to tell "new candidate" from "already cataloged" or
# "foreground star masquerading as a dropout".
if all_candidates:
    CROSSMATCH_RADIUS = 2 * u.arcsec
    print(f"\n🔭 Cross-matching {len(all_candidates)} candidate(s) against SIMBAD and Gaia "
          f"(radius {CROSSMATCH_RADIUS})...")

    for cand in all_candidates:
        coord = SkyCoord(ra=cand['ra'] * u.deg, dec=cand['dec'] * u.deg, frame='icrs')
        label = f"[{cand['obs_key']}] Candidate {cand['id']}"

        try:
            simbad_hits = Simbad.query_region(coord, radius=CROSSMATCH_RADIUS)
        except Exception as exc:
            simbad_hits = None
            print(f" ⚠️  SIMBAD query failed for {label}: {exc}")

        try:
            gaia_hits = Gaia.query_object_async(coordinate=coord, radius=CROSSMATCH_RADIUS)
        except Exception as exc:
            gaia_hits = None
            print(f" ⚠️  Gaia query failed for {label}: {exc}")

        if simbad_hits is not None and len(simbad_hits) > 0:
            names = ', '.join(str(n) for n in simbad_hits['main_id'])
            print(f" 📖 {label}: KNOWN in SIMBAD -> {names}")
        else:
            print(f" 🆕 {label}: no SIMBAD match")

        if gaia_hits is not None and len(gaia_hits) > 0:
            print(f" ⭐ {label}: {len(gaia_hits)} Gaia source(s) nearby "
                  f"-- may be a foreground star, not a high-z galaxy")
        else:
            print(f" 🆕 {label}: no Gaia match (consistent with a genuine high-z candidate)")
