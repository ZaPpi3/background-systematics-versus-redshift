"""
Visualizes the spatial background structure found by local_bg_control_test.py
(local-annulus background scatter ~2x the per-pixel photon-noise std, at
random field positions -- not just candidate positions). Bins each mosaic
into a coarse grid of local sigma-clipped medians to see whether the excess
scatter is a smooth large-scale gradient (consistent with diffuse
intracluster light for SMACS, or a zodiacal/flat-field residual) or a
patchy/blocky pattern (consistent with detector-to-detector bias offsets or
drizzle/background-matching seams between exposures).
"""
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

MOSAICS = {
    'smacs_jw04043_f090w': "F:/JWST/jwst_data/mastDownload/JWST/jw04043-o001_t001_nircam_clear-f090w/jw04043-o001_t001_nircam_clear-f090w_i2d.fits",
    'smacs_jw04043_f444w': "F:/JWST/jwst_data/mastDownload/JWST/jw04043-o001_t001_nircam_clear-f444w/jw04043-o001_t001_nircam_clear-f444w_i2d.fits",
    'jades_o029_f090w': "F:/JWST/jwst_data_jades/mastDownload/JWST/jw01180-o029_t028_nircam_clear-f090w/jw01180-o029_t028_nircam_clear-f090w_i2d.fits",
    'jades_o029_f444w': "F:/JWST/jwst_data_jades/mastDownload/JWST/jw01180-o029_t028_nircam_clear-f444w/jw01180-o029_t028_nircam_clear-f444w_i2d.fits",
}

GRID_N = 40  # bins per axis

fig, axes = plt.subplots(2, 2, figsize=(14, 13))

for ax, (name, path) in zip(axes.flat, MOSAICS.items()):
    with fits.open(path) as hdul:
        data = hdul['SCI'].data
    valid_mask = np.isfinite(data)
    data_filled = np.nan_to_num(data, nan=0.0)
    mean, global_median, std = sigma_clipped_stats(data_filled[valid_mask], sigma=3.0)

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
            if cell_valid.size < 0.5 * cell.size:  # mostly no-coverage, skip
                continue
            grid[iy, ix] = np.median(cell_valid)

    # express as significance relative to the pipeline's own global median/std,
    # i.e. how many "sigma" (per-pixel noise units) this cell's local median
    # deviates from what the whole-mosaic-median-background convention assumes
    grid_sigma_units = (grid - global_median) / std

    vmax = np.nanpercentile(np.abs(grid_sigma_units), 95)
    im = ax.imshow(grid_sigma_units, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
    ax.set_title(f"{name}\nglobal_median={global_median:.5f}, std={std:.5f}\n"
                 f"grid-cell median spread: std={np.nanstd(grid_sigma_units):.2f} sigma-units")
    plt.colorbar(im, ax=ax, label='(local median - global median) / global std')

plt.tight_layout()
outpath = "F:/JWST/Code/searching/bg_structure_map.png"
plt.savefig(outpath, dpi=110)
print(f"Saved {outpath}")
