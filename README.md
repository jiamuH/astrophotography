# Astrophotography

Calibration, stacking and analysis code for deep-sky images taken with a Takahashi FC-60CB (374 mm focal length) and a ZWO ASI2600MC Duo colour camera, controlled by an ASIAIR. Most scripts are written for this setup and these targets, but the `pipeline` package works for any target imaged with the same camera.

## The pipeline

Run everything from this folder, in module form.

| Step | Command | What it does |
|---|---|---|
| Calibration masters | `python3 -m pipeline.calibration` | Index of all master darks, biases and flats (`calibration/masters.csv`); builds new masters; picks the right ones for each light frame (same exposure and gain, nearest date) |
| Frame quality | `python3 -m pipeline.quality "M 96"` | Star width, roundness and trail direction for every raw frame, to find trailed or blurred frames |
| Stacking | `python3 -m pipeline.stack "M 96"` | Finds every folder of the target across all nights, calibrates, rejects trailed, hazy and misaligned frames, aligns (including frames flipped by a meridian flip) and combines them into `<target>/<name>_stack.fits` |
| Mosaic | `python3 -m pipeline.mosaic virgo` | Combines panel stacks made with `pipeline.stack TARGET --mosaic virgo` into one north-up mosaic with sky coordinates, matching brightness and sky level in the overlaps, plus a map of exposure hours per pixel |
| Astrometry | `python3 -m pipeline.astrometry m96/m96_stack.fits` | Maps sky positions to stack pixels using Gaia DR3 stars, without a plate solver |
| Difference imaging | `python3 -m pipeline.difference NEW.fits REFERENCE.fits --label LABEL` | Subtracts a reference stack from a new one, after matching their star shapes, and lists new or changed point sources such as supernovae, variable stars and asteroids. `--inject N` adds artificial stars to measure how many are recovered |
| Asteroid check | `python3 -m pipeline.asteroids CANDIDATES.csv --time YYYY-MM-DDTHH:MM` | Looks up known asteroids and comets near each candidate (JPL small-body identification) |

Run each command (except astrometry) with `--help` for its options. Useful stacking options:
- `--nights`: only frames from the given UTC dates.
- `--reference`: put the stack on the pixel grid of an earlier stack, so the two can be subtracted.
- `--round` and `--wide`: change the limits used to reject trailed frames.
- `--include-sorted`: also search `sorted_data` when finding folders by name.
- `--mosaic NAME`: write the stack as one panel of mosaic NAME.

## Setup

- Python 3 with `numpy`, `scipy`, `astropy`, `matplotlib`, `Pillow` and `photutils`.
- Raw frames are read from the ASIAIR folder structure under `DATA` in `pipeline/__init__.py` (`/Volumes/Jiamu12/asiair_data/`), plus the drives in `OTHER_DATA` when connected; change them to your own drives.
- The observing site is kept out of the repository. Copy `pipeline/site_example.py` to `pipeline/site.py` and enter your latitude, longitude and height.
- Images, stacks and other large files are not tracked; only code and small tables are.

## Other folders

Each target folder holds the processing and plotting that is specific to that target, and calls the pipeline for calibration and stacking where possible:

- `m96`, `ic2423`, `ic1472_dypeg`, `ngc1360`, `ngc1999`, `neptune_stack`, `quasar_photo`: one folder per target or project.
- `v1162ori_lightcurve`: light curves of V1162 Ori and other variable stars in the field.
- `tonight`: night planning (`plan_night.py`: Sun, Moon and usable window per target) and framing (`frame_cluster.py`: pointing and camera angle that fit the most galaxies of a cluster).
- `calibration`: the master-frame index and checks of new flats.
- `plot_vs_sdss.py`: compares galaxies in a finished image with SDSS cutouts.
- `asiair_headers.py`: settings and quick quality numbers of every frame in a folder.
- The other top-level scripts check that photos and videos copied from memory cards are complete, matching files by size, capture time or content.
- `xisf_inventory.py` and `delete_intermediate_xisf.py`: find PixInsight intermediate files whose raw frames still exist, and remove them to free space.
