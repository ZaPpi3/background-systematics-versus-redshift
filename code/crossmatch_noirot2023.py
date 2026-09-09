"""
Cross-references every established SMACS 0723 candidate against Noirot+2023's
public spectroscopic redshift catalog (https://niriss.github.io/smacs0723,
191 sources with secure z from JWST/NIRISS grism + NIRSpec + VLT/MUSE,
downloaded to external_catalogs/noirot2023_redshift_catalog.txt) -- a data
source never used anywhere in this project before. Earlier SIMBAD/Gaia/
VizieR cross-matches only checked generic literature catalogs; this one is
specific to this exact cluster field, gives real ground-based (MUSE) +
JWST spectroscopic redshifts (immune to any NIRCam photometric systematic,
including the module A/B background issue found 2026-07-15), AND a
per-object strong-lensing magnification factor (MU) from the RELICS lens
model -- something this project has never checked for any SMACS 0723
candidate despite it being a lensing cluster field.
"""
import numpy as np
from astropy.table import Table
from astropy.coordinates import SkyCoord
import astropy.units as u

CATALOG_PATH = "F:/JWST/Code/searching/external_catalogs/noirot2023_redshift_catalog.txt"

cat = Table.read(CATALOG_PATH, format='ascii')
cat_coords = SkyCoord(ra=cat['RA'] * u.deg, dec=cat['DEC'] * u.deg)

CANDIDATES = {
    '287':       SkyCoord("07h22m34.16s -73d29m41.99s", frame='icrs'),
    '302':       SkyCoord("07h22m55.91s -73d29m24.09s", frame='icrs'),
    '535':       SkyCoord("07h23m17.40s -73d28m49.28s", frame='icrs'),
    '2180':      SkyCoord(ra=110.74883, dec=-73.49679, unit='deg', frame='icrs'),
    'pixscan-C': SkyCoord("07h23m06.89s -73d29m08.17s", frame='icrs'),
    'pixscan-D': SkyCoord("07h23m00.95s -73d29m39.11s", frame='icrs'),
}

MATCH_RADIUS = 1.5 * u.arcsec

print(f"Catalog loaded: {len(cat)} sources from Noirot+2023\n")
print(f"{'Candidate':12s} {'Nearest sep':>12s} {'match?':>7s} {'ID':>8s} {'Z_GRISM':>9s} "
      f"{'Z_SPEC':>9s} {'REF_SPEC':>10s} {'Q_FLAG':>7s} {'MU (lensing)':>13s}")
print("-" * 105)

for name, coord in CANDIDATES.items():
    seps = coord.separation(cat_coords)
    i = np.argmin(seps)
    row = cat[i]
    sep_arcsec = seps[i].to(u.arcsec).value
    is_match = sep_arcsec <= MATCH_RADIUS.value
    z_grism = row['Z_GRISM'] if row['Z_GRISM'] != '' else 'n/a'
    z_spec = row['Z_SPEC'] if row['Z_SPEC'] != '' else 'n/a'
    ref_spec = row['REF_SPEC'] if row['REF_SPEC'] != '' else 'n/a'
    print(f"{name:12s} {sep_arcsec:11.2f}\" {'YES' if is_match else 'no':>7s} {row['ID']:8d} "
          f"{str(z_grism):>9s} {str(z_spec):>9s} {str(ref_spec):>10s} {row['Q_FLAG']:7d} {row['MU']:13.2f}")

    if is_match:
        print(f"    -> ALL COLUMNS: {dict(zip(cat.colnames, row))}")

# Also report the full magnification distribution near each candidate (even
# without an exact match, nearby catalog objects' MU values indicate the
# expected lensing regime at that sky position)
print(f"\n{'='*80}\nLocal magnification context (nearest 3 catalog objects per candidate, "
      f"any separation):\n{'='*80}")
for name, coord in CANDIDATES.items():
    seps = coord.separation(cat_coords).to(u.arcsec).value
    order = np.argsort(seps)[:3]
    print(f"\n{name}:")
    for i in order:
        print(f"    sep={seps[i]:6.1f}\"  ID={cat['ID'][i]:6d}  MU={cat['MU'][i]:.2f}  "
              f"z_grism={cat['Z_GRISM'][i]}  z_spec={cat['Z_SPEC'][i]}")
