"""
JADES (GOODS-S, proposal 1180) version of jwstsearch.py's F090W/F444W dropout
search. SMACS 0723 (jwstsearch.py's original target) was JWST's first-light
Early Release Observation field -- every team on Earth has picked it clean
since July 2022. JADES/GOODS-S is a much deeper, wider, more heavily
multi-band survey (the actual source of the current record-holding z~13-14
galaxy discoveries), so it's a genuinely more promising place to point the
same dual-method search (this script's DAOStarFinder pass + redness_map.py's
full-field pixel scan) than continuing to re-mine SMACS 0723.

Unlike jwstsearch.py's query_region() call (an area search around SMACS
0723's coordinates), this queries MAST directly by proposal_id=1180 -- more
precise for a specific survey than a sky-radius search, which could pull in
unrelated overlapping proposals.

This is a full-proposal pull (~168 GB across all I2D mosaics matching our
target filters, checked directly against MAST before starting), not scoped
to a single tile -- JADES tiles this field into ~20 sub-pointings
(MEDS0001-0006, POINTINGONE-FOUR variants, etc.), and restricting to just
one would throw away most of the field's actual advantage over SMACS 0723.
"""
import os
import sys
import numpy as np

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
DOWNLOAD_DIR = "F:/JWST/jwst_data_jades"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
CUTOUT_DIR = "F:/JWST/candidate_cutouts_jades"

JADES_PROPOSAL_ID = "1180"

print(f"Querying MAST for JWST proposal {JADES_PROPOSAL_ID} (JADES, GOODS-S)...")

obs_table = Observations.query_criteria(
    proposal_id=JADES_PROPOSAL_ID,
    obs_collection="JWST",
    instrument_name="NIRCAM*",
    dataproduct_type="image",
)

if len(obs_table) == 0:
    raise RuntimeError(f"No public NIRCam data found for proposal {JADES_PROPOSAL_ID}.")

print(f" Found {len(obs_table)} observation groups. Analyzing product lists for filters...")

# -------------------------------------------------------------------------
# FETCH FILTER ENGINES & DATA PRODUCTS
# -------------------------------------------------------------------------
products = Observations.get_product_list(obs_table)

MID_BAND_PREFERENCE = ['f200w', 'f150w', 'f115w', 'f277w', 'f356w']

product_filenames = np.char.lower(products['productFilename'].astype(str))
all_target_filters = ['f090w', 'f444w'] + MID_BAND_PREFERENCE
i2d_mask = products['productSubGroupDescription'] == 'I2D'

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
    raise RuntimeError("Target filters not found in JADES product list -- check proposal ID / filter names.")

total_gb = np.array(filtered_products['size'], dtype=float).sum() / 1e9
print(f" Downloading {len(filtered_products)} processed scientific mosaics "
      f"(~{total_gb:.1f} GB) to {DOWNLOAD_DIR}...")
manifest = Observations.download_products(filtered_products, download_dir=DOWNLOAD_DIR, extension="fits")

bands_by_obs = {}
for row in manifest:
    local_path = str(row['Local Path'])
    fname = os.path.basename(local_path).lower()
    obs_key = fname.split('_nircam_')[0]
    for filt in all_target_filters:
        if filt in fname:
            bands_by_obs.setdefault(obs_key, {})[filt] = local_path
            break

paired_pointings = []
for obs_key, bands in bands_by_obs.items():
    if 'f090w' not in bands or 'f444w' not in bands:
        continue
    mid_filter = next((f for f in MID_BAND_PREFERENCE if f in bands), None)
    mid_path = bands[mid_filter] if mid_filter else None
    paired_pointings.append((obs_key, bands['f090w'], bands['f444w'], mid_filter, mid_path))

if not paired_pointings:
    raise FileNotFoundError("Could not locate enough compatible .fits files to execute dual-band analysis.")

print(f"Found {len(paired_pointings)} pointing(s) with matched f090w/f444w mosaics: "
      + ', '.join(f"{k} (mid={mf or 'none'})" for k, _, _, mf, _ in paired_pointings))


def extract_science_data(fits_path):
    """Opens a standard JWST Stage 3 file and extracts the primary SCI extension."""
    with fits.open(fits_path) as hdul:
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
    """Runs source detection + dropout discovery + cutout export for one pointing.
    Identical selection logic to jwstsearch.py's process_pointing (bug-#7/#8
    corrected sigma cut, concentration cut, break-shape classification) --
    only the query/download section above differs for this field."""
    print(f"\n=== Pointing {obs_key} ===")
    data_blue, head_blue = extract_science_data(f090w_path)
    data_red, head_red = extract_science_data(f444w_path)

    wcs_blue = WCS(head_blue)
    wcs_red = WCS(head_red)

    pixar_sr_blue = head_blue['PIXAR_SR']
    pixar_sr_red = head_red['PIXAR_SR']

    valid_mask_blue = np.isfinite(data_blue)
    valid_mask_red = np.isfinite(data_red)

    data_blue = np.nan_to_num(data_blue, nan=0.0)
    data_red = np.nan_to_num(data_red, nan=0.0)

    mean_r, median_r, std_r = sigma_clipped_stats(data_red[valid_mask_red], sigma=3.0)
    mean_b, median_b, std_b = sigma_clipped_stats(data_blue[valid_mask_blue], sigma=3.0)

    have_mid = mid_path is not None
    if have_mid:
        data_mid, head_mid = extract_science_data(mid_path)
        wcs_mid = WCS(head_mid)
        pixar_sr_mid = head_mid['PIXAR_SR']
        valid_mask_mid = np.isfinite(data_mid)
        data_mid = np.nan_to_num(data_mid, nan=0.0)
        mean_m, median_m, std_m = sigma_clipped_stats(data_mid[valid_mask_mid], sigma=3.0)
        mid_pixel_scale = proj_plane_pixel_scales(wcs_mid)[0]

    daofind = DAOStarFinder(fwhm=3.0, threshold=4.0 * std_r)
    sources = daofind(data_red - median_r)

    if sources is None or len(sources) == 0:
        print(" No point sources resolved above the noise floor in the red channel.")
        return []

    print(f" Isolated {len(sources)} unique point sources. Cross-matching to find dropouts...")

    discovered_candidates = []

    red_pixel_scale = proj_plane_pixel_scales(wcs_red)[0]
    blue_pixel_scale = proj_plane_pixel_scales(wcs_blue)[0]
    red_aperture_radius = 4.0
    blue_aperture_radius = red_aperture_radius * (red_pixel_scale / blue_pixel_scale)
    if have_mid:
        mid_aperture_radius = red_aperture_radius * (red_pixel_scale / mid_pixel_scale)
        EDGE_MARGIN_MID_PX = 15 * (red_pixel_scale / mid_pixel_scale)

    CONCENTRATION_OUTER_FACTOR = 2.5
    concentration_outer_radius = red_aperture_radius * CONCENTRATION_OUTER_FACTOR
    CONCENTRATION_MIN = 0.65

    LOCAL_BG_INNER_FACTOR = 1.5
    LOCAL_BG_OUTER_FACTOR = 2.25

    RECENTER_BOX_PX = int(round(2 * blue_aperture_radius))
    if RECENTER_BOX_PX % 2 == 0:
        RECENTER_BOX_PX += 1
    RECENTER_BOX_PX = max(RECENTER_BOX_PX, 5)

    data_blue_centroid_weights = np.clip(data_blue - median_b, 0, None)

    EDGE_MARGIN_RED_PX = 15
    EDGE_MARGIN_BLUE_PX = EDGE_MARGIN_RED_PX * (red_pixel_scale / blue_pixel_scale)

    for src in sources:
        x_pos = src['x_centroid']
        y_pos = src['y_centroid']

        sky_position = wcs_red.pixel_to_world(x_pos, y_pos)
        x_blue, y_blue = wcs_blue.world_to_pixel(sky_position)

        if touches_edge(valid_mask_red, x_pos, y_pos, EDGE_MARGIN_RED_PX):
            continue
        if touches_edge(valid_mask_blue, x_blue, y_blue, EDGE_MARGIN_BLUE_PX):
            continue

        if have_mid:
            x_mid, y_mid = wcs_mid.world_to_pixel(sky_position)
            mid_in_field = not touches_edge(valid_mask_mid, x_mid, y_mid, EDGE_MARGIN_MID_PX)
        else:
            mid_in_field = False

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
                pass

        aperture_red = CircularAperture((x_pos, y_pos), r=red_aperture_radius)
        aperture_blue = CircularAperture((x_blue, y_blue), r=blue_aperture_radius)
        aperture_red_outer = CircularAperture((x_pos, y_pos), r=concentration_outer_radius)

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

        concentration = flux_red / flux_red_outer if flux_red_outer > 0 else None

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

        red_sigma = flux_red / (std_r * np.sqrt(aperture_red.area))
        blue_sigma = flux_blue / (std_b * np.sqrt(aperture_blue.area))

        if red_sigma > 10.0 and blue_sigma < 1.5 and concentration is not None and concentration >= CONCENTRATION_MIN:
            red_mag = flux_to_ab_mag(flux_red * pixar_sr_red * 1e6)
            blue_limit_flux_jy = 5.0 * std_b * np.sqrt(aperture_blue.area) * pixar_sr_blue * 1e6
            blue_limit_mag = flux_to_ab_mag(blue_limit_flux_jy)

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
        print(f" Candidate ID [{cand['id']}]: Pixel ({cand['x']:.2f}, {cand['y']:.2f}) | "
              f"RA/Dec ({radec_str}) | {format_candidate_photometry(cand)}")

    if discovered_candidates:
        os.makedirs(CUTOUT_DIR, exist_ok=True)

        red_cutout_size = 50
        blue_cutout_size = int(round(red_cutout_size * (red_pixel_scale / blue_pixel_scale)))
        if have_mid:
            mid_cutout_size = int(round(red_cutout_size * (red_pixel_scale / mid_pixel_scale)))

        for cand in discovered_candidates:
            cutout_red = Cutout2D(data_red, (cand['x'], cand['y']), red_cutout_size,
                                   wcs=wcs_red, mode='partial', fill_value=0.0)
            cutout_blue = Cutout2D(data_blue, (cand['x_blue'], cand['y_blue']), blue_cutout_size,
                                    wcs=wcs_blue, mode='partial', fill_value=0.0)

            aperture_red_cutout = CircularAperture(cutout_red.input_position_cutout, r=red_aperture_radius)
            aperture_blue_cutout = CircularAperture(cutout_blue.input_position_cutout, r=blue_aperture_radius)

            panels = [(cutout_red, aperture_red_cutout, 'Red (F444W)'),
                      (cutout_blue, aperture_blue_cutout, 'Blue (F090W)')]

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
    object on the sky, keeping the highest-significance detection."""
    if len(candidates) < 2:
        return candidates

    coords = SkyCoord(ra=[c['ra'] for c in candidates] * u.deg,
                       dec=[c['dec'] for c in candidates] * u.deg)
    idx1, idx2, _, _ = coords.search_around_sky(coords, radius)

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
        print(f"Merged {len(members)} detections of the same sky position within "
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

all_candidates = deduplicate_candidates(all_candidates)

print("\n  SEARCH COMPLETE (JADES / GOODS-S)")
print("==========================================================")
print(f" FOUND {len(all_candidates)} HIGH-REDSHIFT DROPOUT GALAXY CANDIDATES "
      f"ACROSS {len(paired_pointings)} POINTING(S)")
print("==========================================================\n")

if all_candidates:
    for cand in all_candidates:
        coord = SkyCoord(ra=cand['ra'] * u.deg, dec=cand['dec'] * u.deg, frame='icrs')
        radec_str = coord.to_string('hmsdms', precision=2)
        print(f"[{cand['obs_key']}] Candidate ID [{cand['id']}]: RA/Dec ({radec_str}) | "
              f"{format_candidate_photometry(cand)}")
else:
    print("No high-redshift dropouts detected in this data batch.")

# -------------------------------------------------------------------------
# CATALOG CROSS-MATCH: IS THIS A KNOWN OBJECT OR SOMETHING NEW?
# -------------------------------------------------------------------------
if all_candidates:
    CROSSMATCH_RADIUS = 2 * u.arcsec
    print(f"\nCross-matching {len(all_candidates)} candidate(s) against SIMBAD and Gaia "
          f"(radius {CROSSMATCH_RADIUS})...")

    for cand in all_candidates:
        coord = SkyCoord(ra=cand['ra'] * u.deg, dec=cand['dec'] * u.deg, frame='icrs')
        label = f"[{cand['obs_key']}] Candidate {cand['id']}"

        try:
            simbad_hits = Simbad.query_region(coord, radius=CROSSMATCH_RADIUS)
        except Exception as exc:
            simbad_hits = None
            print(f" SIMBAD query failed for {label}: {exc}")

        try:
            gaia_hits = Gaia.query_object_async(coordinate=coord, radius=CROSSMATCH_RADIUS)
        except Exception as exc:
            gaia_hits = None
            print(f" Gaia query failed for {label}: {exc}")

        if simbad_hits is not None and len(simbad_hits) > 0:
            names = ', '.join(str(n) for n in simbad_hits['main_id'])
            print(f" {label}: KNOWN in SIMBAD -> {names}")
        else:
            print(f" {label}: no SIMBAD match")

        if gaia_hits is not None and len(gaia_hits) > 0:
            print(f" {label}: {len(gaia_hits)} Gaia source(s) nearby "
                  f"-- may be a foreground star, not a high-z galaxy")
        else:
            print(f" {label}: no Gaia match (consistent with a genuine high-z candidate)")
