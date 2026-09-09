"""
Retry of module_seam_check.py: the full-height column-coverage approach
failed because these mosaics are large rotated-footprint parallelograms
inside an axis-aligned bounding box (most individual columns only clip a
thin sliver of the tilted footprint, so no column has >10% coverage across
its full height) -- not a simple axis-aligned gap. Sidesteps the geometry
entirely: bins into the same coarse grid as bg_structure_map.py, then
clusters the grid-cell medians into 2 groups via a simple median split
(the visual evidence already shows ~2 populations, not a continuous
gradient) and reports the between-group offset directly.
"""
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats

MOSAICS = {
    'smacs_jw04043_f090w': "F:/JWST/jwst_data/mastDownload/JWST/jw04043-o001_t001_nircam_clear-f090w/jw04043-o001_t001_nircam_clear-f090w_i2d.fits",
    'smacs_jw04043_f444w': "F:/JWST/jwst_data/mastDownload/JWST/jw04043-o001_t001_nircam_clear-f444w/jw04043-o001_t001_nircam_clear-f444w_i2d.fits",
    'jades_o029_f090w': "F:/JWST/jwst_data_jades/mastDownload/JWST/jw01180-o029_t028_nircam_clear-f090w/jw01180-o029_t028_nircam_clear-f090w_i2d.fits",
    'jades_o029_f444w': "F:/JWST/jwst_data_jades/mastDownload/JWST/jw01180-o029_t028_nircam_clear-f444w/jw01180-o029_t028_nircam_clear-f444w_i2d.fits",
}

GRID_N = 40

for name, path in MOSAICS.items():
    with fits.open(path) as hdul:
        data = hdul['SCI'].data
    valid_mask = np.isfinite(data)
    data_filled = np.nan_to_num(data, nan=0.0)
    mean_g, median_g, std_g = sigma_clipped_stats(data_filled[valid_mask], sigma=3.0)

    ny, nx = data.shape
    ybins = np.linspace(0, ny, GRID_N + 1).astype(int)
    xbins = np.linspace(0, nx, GRID_N + 1).astype(int)
    grid = np.full((GRID_N, GRID_N), np.nan)
    for iy in range(GRID_N):
        for ix in range(GRID_N):
            y0, y1 = ybins[iy], ybins[iy + 1]
            x0, x1 = xbins[ix], xbins[ix + 1]
            cell = data[y0:y1, x0:x1]
            cell_valid = cell[np.isfinite(cell)]
            if cell_valid.size < 0.5 * cell.size:
                continue
            grid[iy, ix] = np.median(cell_valid)

    vals = grid[np.isfinite(grid)]
    # simple 1D 2-means on the grid-cell medians themselves
    c_lo, c_hi = np.percentile(vals, 25), np.percentile(vals, 75)
    for _ in range(20):
        lo_mask = np.abs(vals - c_lo) < np.abs(vals - c_hi)
        c_lo_new = vals[lo_mask].mean() if lo_mask.any() else c_lo
        c_hi_new = vals[~lo_mask].mean() if (~lo_mask).any() else c_hi
        if np.isclose(c_lo_new, c_lo) and np.isclose(c_hi_new, c_hi):
            break
        c_lo, c_hi = c_lo_new, c_hi_new

    n_lo, n_hi = lo_mask.sum(), (~lo_mask).sum()
    gap = c_hi - c_lo
    aperture_area = 200  # ~ this project's blue-band aperture pixel count
    sigma_equiv = gap * aperture_area / (std_g * np.sqrt(aperture_area))

    print(f"\n=== {name} ===")
    print(f"  whole-image median={median_g:.6f} std={std_g:.6f}")
    print(f"  2-cluster split of {vals.size} grid-cell medians: "
          f"group A (n={n_lo}) mean={c_lo:.6f}, group B (n={n_hi}) mean={c_hi:.6f}")
    print(f"  between-group gap: {gap:.6f} ({gap/std_g:.2f}x whole-image std)")
    print(f"  -> applied as a background offset to a ~{aperture_area}px aperture "
          f"(this project's blue-band aperture size): {sigma_equiv:.1f}sigma-equivalent systematic")
