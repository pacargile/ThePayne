# ThePayne changes for the CWC v3.0 spectral models: what uberMS needs to know

Written 2026-12-10. ThePayne's JAX spectral code (`Payne/jax/specNN.py`,
`predictspec.py`, `genmod.py`) now loads and evaluates the CWC v3.0 flux
emulators. This document describes the interface as uberMS sees it. The
changes are in the ThePayne working tree on top of `82a7fa0` and are not
committed yet.

The models themselves (training ranges, accuracy, known limits) are
described in `/Users/pcargile/Astro/ThePayne/cwc/ai/V3_MODELS_HANDOFF.md`.

## 1. Summary

- **Existing uberMS code runs a v3.0 model without changes.** The `genspec`
  parameter vector is the same for v2.0 and v3.0 models. The two new labels
  are optional keywords with defaults.
- **Vmic now matters.** It is a real input of the v3.0 networks, and uberMS
  already samples it whenever `'vmic'` is in the network's labels.
- **Two new optional inputs:** `Y` (helium mass fraction) and `alpha_mlt`
  (mixing length). To fit or fix them, uberMS passes them as keywords to
  `genspec`.
- **Spectral and photometric models each take their own `nntype`,
  `cwcversion` and `nnversion`**, given to `_initspecnn` and `_initphotnn`.
- **v2.0 files behave exactly as before.** The v2.0 APOGEE model gives
  bit-identical output before and after the change.

## 2. What is different about the v3.0 models

| | v2.0 files | v3.0 files |
|---|---|---|
| Network inputs (`label_i`) | `logt, logg, feh, afe` | `logt, logg, feh, afe, vmic, y, mlt` |
| Vmic | ignored (grid fixed at 2 km/s) | input, 0.5–9.98 km/s |
| Helium mass fraction Y | fixed | input, 0.08–0.40 |
| Mixing length α_MLT | fixed at 2.03 | input, 1.0–3.0 |
| [Fe/H], [α/Fe] | −0.5 to 0.5, −0.2 to 0.2 | −3.0 to 0.5, −0.2 to 0.6 |
| File name | `cwc_v2.0_<setup>_FlxEm_v1.h5` | `cwc_v3.0_FlxEm_<setup>_v1.h5` |
| Output, wavelength grid, dust | log10 H_ν, vacuum, G23 | the same |

ThePayne reads the list of inputs from the file. Nothing in uberMS should
decide the layout from the file name or the version tags.

## 3. `genspec`

```python
GM.genspec(pars, outwave=None, modpoly=False, normalize=False,
           logR=None, dist=None, Y=None, alpha_mlt=None)
```

`pars` is unchanged and is the same for every FlxEm model:

```
[Teff, logg, FeH, aFe, vrad, vrot, vmic, inst_R, Av, Rv, pc0, pc1, ...]
```

`Y` and `alpha_mlt` are new keywords:

| Keyword | Given | Not given (`None`) |
|---|---|---|
| `alpha_mlt` | used as is | 2.03, the value the isochrones use |
| `Y` | used as is | computed from `FeH` and `aFe`, section 4 |

- They work under `jax.jit` and are differentiable.
- A model that was not trained on them ignores them, in the same way the
  v2.0 models ignore Vmic. A fit that mixes v2.0 and v3.0 networks can pass
  the same keywords to both.
- Y and [Fe/H] were sampled independently in the grid, so any combination
  inside the training ranges is valid. The default only supplies a value
  when the caller gives none.

`getspec` takes the same two keywords.

## 4. The default helium abundance

When `Y` is not given, ThePayne uses the enrichment law of the isochrones:

```
Y = Y_P + 1.32 Z
```

with Y_P chosen so that Y = 0.2735 at [Fe/H] = [α/Fe] = 0, the initial solar
helium of the isochrones, which gives Y_P = 0.2531. Z comes from the composition of the v3.0 grid, in which the
mass ratio of metals to hydrogen is

```
Z/X = 10^[Fe/H] (0.0071564 + 0.0145681 × 10^[α/Fe])
```

(Bergemann+2025 solar abundances; α elements O, Ne, Mg, Si, S, Ar, Ca, Ti).
This reproduces the Z/X of every model in the grid lookup table to 0.1 %.

| [Fe/H] | [α/Fe] | Default Y |
|---|---|---|
| 0.0 | 0.0 | 0.2735 |
| −1.0 | 0.3 | 0.2567 |
| −3.0 | 0.4 | 0.2532 |
| 0.5 | 0.0 | 0.3115 |
| 0.5 | 0.6 | 0.3905 |

The function is `Payne.jax.specNN.default_helium(feh, afe)`. uberMS can
call it directly, for example to centre a prior on Y or to report the value
a fit used. The constants are `Y_SOLAR`, `DYDZ` and `ALPHA_MLT_DEFAULT` in
`specNN.py`.

`Y_SOLAR` is 0.2735, the Y_initial of the isochrones, so the default is the
same law the isochrones follow (it was 0.27 until 2026-12-10). uberMS takes
its defaults for Y and α_MLT from these constants.

## 5. Model tags

A model is identified by three tags: `nntype` (architecture), `cwcversion`
(the CWC grid it was trained on) and `nnversion` (the training run). Each
initialisation takes its own set:

```python
GM._initspecnn(nnpath=..., nntype='FlxEm',  cwcversion='v3.0', nnversion='v1', setup='APOGEE')
GM._initphotnn(None, nnpath=..., nntype='MLP_v2', cwcversion='v2.0', nnversion='v5')
```

| | Spectral | Photometric |
|---|---|---|
| Tags after loading | `GM.sNNtype`, `GM.scwcversion`, `GM.snnversion` | `GM.pNNtype`, `GM.pcwcversion`, `GM.pnnversion` |
| File name | `cwc_{cwcversion}_{nntype}_{setup}_{nnversion}.h5` | `cwc_{cwcversion}_{nntype}_{system}_{nnversion}.h5` |

For the spectral model:

- `nnpath` can be the file, as uberMS passes it now. `cwcversion` and
  `nnversion` are then optional; if given, a value that disagrees with the
  file raises an error.
- `nnpath` can be a directory. The file is then found from the tags.
  `setup` is the full setup name (`APOGEE_R25000_15100-17000`) or its start
  (`APOGEE`). Exactly one file must match, otherwise the error lists the
  candidates.
- The old v2.0 file names are recognised in both cases, and
  `nntype='FlxEm_v1'` is still accepted.

`GM.cwcversion` and `GM.nnversion` still exist and still hold the
photometric tags, so current uberMS code is not affected. ThePayne does not
check that the spectral and photometric models come from the same grid.

## 6. What uberMS can read after `_initspecnn`

| Attribute | v2.0 file | v3.0 file |
|---|---|---|
| `GM.specextrapars` | `[]` | `['Y', 'alpha_mlt']` |
| `GM.specpars` | the ten names up to `'Rv'` | the same |
| `GM.PP.modpars` | `['logt','logg','feh','afe']` | `[..., 'vmic', 'y', 'mlt']` |
| `GM.PP.anns.anns.flux_meta` | as before | as before, plus `nntype`, `cwcversion`, `nnversion` |

`GM.specextrapars` lists the `genspec` keywords the loaded model responds
to. uberMS can use it to decide which extra parameters to sample; a
parameter that is not in the list has no effect on the spectrum.

`_initspecnn` now prints four `[ThePayne]` lines (type and tags, labels,
file), and `_initphotnn` prints the photometric tags.

## 7. What uberMS has to do

Required:

1. **Reinstall ThePayne** in the environment uberMS runs from. The current
   install is a copy in `site-packages`, not an editable install.
2. **Point uberMS at the exported v3.0 files** (section 8).

To fit or fix Y and α_MLT:

3. Add the two parameters with priors. With no prior they should not be
   sampled at all, so that ThePayne's defaults apply.
4. Pass the values to `genspec` as `Y=` and `alpha_mlt=` wherever the model
   spectrum is predicted.

Worth checking:

5. **Vmic prior.** It is now a fitted parameter for v3.0 models. The
   uberMS default is uniform 0.5–3.0 km/s, inside the training range.
6. **Label ranges.** The v3.0 files list `vmic`, `y` and `mlt` in
   `flux_meta['input_ranges']` next to the four existing labels, so the
   range checks can cover them. The training domain is not a box: the
   lowest log g rises with Teff (handoff section 3), and `input_ranges`
   only gives the overall minimum.
7. **Record the tags** (`GM.scwcversion`, `GM.snnversion`) with the fit.

## 8. Model files

The nine exported v3.0 models are in
`/Users/pcargile/Astro/ThePayne/cwc/ai/models/`, next to the v2.0 files:

| File | R (FWHM) | Pixels |
|---|---|---|
| `cwc_v3.0_FlxEm_APOGEE_R25000_15100-17000_v1.h5` | 25,000 | 8,889 |
| `cwc_v3.0_FlxEm_BOSS_R5000_3000-10000_v1.h5` | 5,000 | 18,060 |
| `cwc_v3.0_FlxEm_DESI-B_R5750_3500-6000_v1.h5` | 5,750 | 9,298 |
| `cwc_v3.0_FlxEm_DESI-R_R5750_5500-8500_v1.h5` | 5,750 | 7,510 |
| `cwc_v3.0_FlxEm_DESI-Z_R5750_7000-10000_v1.h5` | 5,750 | 6,153 |
| `cwc_v3.0_FlxEm_NIRSpec_R4000_6000-49900_v1.h5` | 4,000 | 25,420 |
| `cwc_v3.0_FlxEm_R500_1500-50000_v1.h5` | 500 | 5,260 |
| `cwc_v3.0_FlxEm_RV31_R42000_5100-5350_v1.h5` | 42,000 | 6,030 |
| `cwc_v3.0_FlxEm_Via_R20000_5000-6000_v1.h5` | 20,000 | 10,940 |

Every file carries the three tags and `input_ranges` for all seven labels
in its metadata.

A directory that holds both grids needs `cwcversion` in a lookup by tags:
`setup='APOGEE'` alone matches two v2.0 files and one v3.0 file and raises
an error that lists them. `setup` must be the start of the setup name up to
an underscore, so `'DESI'` matches nothing; use `'DESI-B'`.

## 9. How to check the wiring

Compare the spectrum uberMS predicts with a direct call:

```python
from Payne.jax.genmod import GenMod
GM = GenMod()
GM._initspecnn(nnpath=v3file, nntype='FlxEm')
pars = [5000., 3.0, -0.5, 0.2, 10.0, 5.0, 1.5, 22500., 0.3, 3.1, 1.0, 0.1]
wave, flux = GM.genspec(pars, outwave=outwave, modpoly=True)                    # defaults
wave, flux = GM.genspec(pars, outwave=outwave, modpoly=True, Y=0.35, alpha_mlt=1.5)
```

Expected for the APOGEE model on 15200–16900 Å with these parameters:

| Change | rms change of the spectrum |
|---|---|
| Vmic 1.5 → 3.0 km/s | 1.1 % |
| Y default (0.2623) → 0.35 | 0.15 % |
| α_MLT default (2.03) → 1.5 | 0.31 % |
| `Y=0.2623, alpha_mlt=2.03` given explicitly | 0 (identical to the defaults) |

If the uberMS spectrum does not respond to a parameter, that value is not
reaching `genspec`.

All nine files have been run through `genspec`, found by their tags in the
models directory. Each reproduces the cwcflux reference emulator on its
training checkpoint to better than 7e-6 dex, and gives a finite spectrum
through the smoothing and resampling path.
