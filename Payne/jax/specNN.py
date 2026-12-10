import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from flax import nnx

import warnings
import h5py
import time,sys,os,glob,re
from datetime import datetime

def _exists(h5, path: str) -> bool:
    try:
        h5[path]
        return True
    except Exception:
        return False

def _read_norms(nnh5, label_i, label_o):
    """
    Return norm_i, norm_o as dicts: {label: (mean, std)}.
    Priority:
        1. /norms group (new unified format, must contain all labels)
        2. /norm_i and /norm_o groups (legacy A)
        3. root-level packed arrays (legacy B)
    """

    def _fetch_group(g, labels):
        out = {}
        for lbl in labels:
            if lbl in g:
                ds = g[lbl]
                if 'mean' in ds.attrs and 'std' in ds.attrs:
                    out[lbl] = (float(ds.attrs['mean']), float(ds.attrs['std']))
                else:
                    arr = jnp.array(ds[()])
                    out[lbl] = (float(arr[0]), float(arr[1]))
        return out

    # --- (1) Unified /norms format ---
    if _exists(nnh5, 'norms'):
        g = nnh5['norms']
        norm_i = _fetch_group(g, label_i)
        norm_o = _fetch_group(g, label_o)
        if (len(norm_i) == len(label_i)) and (len(norm_o) == len(label_o)):
            # ✅ Found full, consistent norms → use this
            return norm_i, norm_o
        else:
            # ⚠️ Warn and fall through
            print("Warning: '/norms' group incomplete; falling back to legacy groups.")

    # --- (2) Separate /norm_i and /norm_o groups ---
    if _exists(nnh5, 'norm_i') and _exists(nnh5, 'norm_o'):
        gi, go = nnh5['norm_i'], nnh5['norm_o']
        norm_i = _fetch_group(gi, label_i)
        norm_o = _fetch_group(go, label_o)
        if (len(norm_i) == len(label_i)) and (len(norm_o) == len(label_o)):
            return norm_i, norm_o
        else:
            print("Warning: '/norm_i' or '/norm_o' incomplete; falling back to packed arrays.")

    # --- (3) Root-level packed arrays ---
    if all(_exists(nnh5, k) for k in ('norm_i_mean', 'norm_i_std', 'norm_o_mean', 'norm_o_std')):
        mi, si = nnh5['norm_i_mean'][()], nnh5['norm_i_std'][()]
        mo, so = nnh5['norm_o_mean'][()], nnh5['norm_o_std'][()]
        norm_i = {lbl: (float(mi[i]), float(si[i])) for i, lbl in enumerate(label_i)}
        norm_o = {lbl: (float(mo[i]), float(so[i])) for i, lbl in enumerate(label_o)}
        return norm_i, norm_o

    raise KeyError("Could not locate valid normalization statistics in any supported layout.")


def _layernorm_last(x, gamma, beta, eps=1e-5):
    """
    Manual LayerNorm over the last dimension: (B, D) → (B, D),
    using stored gamma (scale) and beta (bias) vectors.
    """
    mu  = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mu) * (x - mu), axis=-1, keepdims=True)
    xhat = (x - mu) / jnp.sqrt(var + eps)
    return xhat * gamma + beta

    
# FlxEm ("flux emulator", cwcflux) spectral networks.
#
# A spectral model is identified by three tags:
#   nntype     : the architecture, 'FlxEm'
#   cwcversion : the CWC grid the model was trained on, e.g. 'v3.0'
#   nnversion  : the training run for that grid and setup, e.g. 'v1'
# and its file is named cwc_{cwcversion}_{nntype}_{setup}_{nnversion}.h5,
# e.g. cwc_v3.0_FlxEm_APOGEE_R25000_15100-17000_v1.h5 (the same scheme as
# the photometric NNs in predictsed.py).  Older files are named
# cwc_{cwcversion}_{setup}_FlxEm_v1.h5.
#
# Separate from these tags, each file stores the forward-pass / file-layout
# contract a loader has to implement in meta/nn_version.  nntype 'FlxEm'
# (or the alias 'FluxEmulator') accepts any supported layout; the older
# spelling 'FlxEm_v<N>' requires layout N.
FLXEM_VERSIONS = (1,)


def flxem_requested_version(nntype):
    """None for the unversioned names, N for 'FlxEm_vN', False if not FlxEm."""
    if nntype in ('FlxEm', 'FluxEmulator'):
        return None
    if isinstance(nntype, str) and nntype.startswith('FlxEm_v'):
        return int(nntype[len('FlxEm_v'):])
    return False


# Caller name of each input label -> the names used for it in the NN files.
SPEC_LABEL_ALIASES = {
    'teff': ('teff',),
    'logt': ('logt', 'logteff', 'log10teff'),
    'logg': ('logg',),
    'feh':  ('feh', '[fe/h]'),
    'afe':  ('afe', 'alpha', '[a/fe]', '[alpha/fe]'),
    'vmic': ('vmic', 'vt', 'vturb', 'vmic_turb', 'v_micro', 'micro',
             'microturbulence', 'v_turb'),
    'y':    ('y', 'yhe', 'helium'),
    'mlt':  ('mlt', 'alpha_mlt', 'amlt', 'alphamlt'),
    'av':   ('av',),
    'rv':   ('rv',),
}

# The caller's input vector is
#     [Teff, logg, feh, afe, vmic, <extra labels>, Av, Rv]
# where the extra labels are the stellar labels in the file's label_i that
# are not one of the first five, in file order (none for the CWC v2.0
# models, [y, mlt] for CWC v3.0).
SPEC_BASE_PARS = ('teff', 'logg', 'feh', 'afe', 'vmic')

# Name under which a caller gives each extra label (getspec and genspec
# keywords, GenMod.specextrapars).
SPEC_LABEL_KWARGS = {'y': 'Y', 'mlt': 'alpha_mlt'}

# Values used for the labels a caller does not give.  Helium has no fixed
# default: it follows from [Fe/H] and [a/Fe], see default_helium.
ALPHA_MLT_DEFAULT = 2.03            # MIST v2 solar-calibrated mixing length
SPEC_LABEL_DEFAULTS = {
    'teff': 5770.0, 'logg': 4.44, 'feh': 0.0, 'afe': 0.0, 'vmic': 1.0,
    'mlt': ALPHA_MLT_DEFAULT, 'av': 0.0, 'rv': 3.1,
}

# Default helium: the enrichment law Y = Y_P + (dY/dZ) Z of the isochrones,
# dY/dZ = 1.32, anchored so that Y = Y_SOLAR at [Fe/H] = [a/Fe] = 0.
# Z follows from the composition of the CWC v3.0 grid, in which the mass
# ratio of metals to hydrogen does not depend on Y:
#     Z/X = 10^[Fe/H] (ZX_OTHER + ZX_ALPHA 10^[a/Fe])
# (Bergemann+2025 solar abundances; alpha elements O, Ne, Mg, Si, S, Ar,
# Ca, Ti; cwc atm/design/scripts/v3_sampling_prior.py).
Y_SOLAR = 0.2735     # initial solar helium of the isochrones
DYDZ = 1.32
ZX_ALPHA = 1.4568099901e-02
ZX_OTHER = 7.1564266883e-03


def metals_to_hydrogen(feh, afe):
    """Mass ratio Z/X of the CWC v3.0 composition at [Fe/H], [a/Fe]."""
    return 10.0**feh * (ZX_OTHER + ZX_ALPHA * 10.0**afe)


def default_helium(feh, afe, y_solar=Y_SOLAR, dydz=DYDZ):
    """
    Helium mass fraction Y at [Fe/H], [a/Fe] from the enrichment law
    Y = Y_P + dydz * Z, with Y_P set by Y = y_solar at [Fe/H] = [a/Fe] = 0.
    Solves X + Y + Z = 1 with Z = (Z/X) X.  Works on JAX values.

    With the defaults Y_P = 0.2531, and Y runs from 0.253 at [Fe/H] = -3
    to 0.312 at [Fe/H] = +0.5 ([a/Fe] = 0).
    """
    r_sun = ZX_OTHER + ZX_ALPHA
    y_p = y_solar - dydz * r_sun * (1.0 - y_solar) / (1.0 + r_sun)
    r = metals_to_hydrogen(feh, afe)
    x = (1.0 - y_p) / (1.0 + r * (1.0 + dydz))
    return y_p + dydz * r * x


def spec_label_name(label):
    """Caller name ('teff', 'logt', 'logg', ..., 'y', 'mlt') of a file label."""
    low = label.lower()
    for name, aliases in SPEC_LABEL_ALIASES.items():
        if low in aliases:
            return name
    raise KeyError(
        f"Unrecognized input label '{label}' in the spectral NN file; "
        f"known labels are {sorted(SPEC_LABEL_ALIASES)}")


def spec_input_layout(label_i):
    """
    (inpars, extrapars) for a file with input labels label_i: the names of
    the caller's input vector, in order, and the extra stellar labels in it.
    """
    names = [spec_label_name(l) for l in label_i]
    known = SPEC_BASE_PARS + ('logt', 'av', 'rv')
    extrapars = [n for n in names if n not in known]
    return list(SPEC_BASE_PARS) + extrapars + ['av', 'rv'], extrapars


_SPECNN_FILE_RE = (
    # cwc_{cwcversion}_{nntype}_{setup}_{nnversion}.h5
    re.compile(r'^cwc_(?P<cwcversion>v[^_]+)_(?P<nntype>FlxEm)_(?P<setup>.+)_(?P<nnversion>v[^_]+)\.h5$'),
    # older: cwc_{cwcversion}_{setup}_{nntype}_{nnversion}.h5
    re.compile(r'^cwc_(?P<cwcversion>v[^_]+)_(?P<setup>.+)_(?P<nntype>FlxEm)_(?P<nnversion>v[^_]+)\.h5$'),
)


def parse_specnn_filename(path):
    """Tags in a spectral NN file name, {} if it does not follow the scheme."""
    fname = os.path.basename(path)
    for regex in _SPECNN_FILE_RE:
        m = regex.match(fname)
        if m is not None:
            return m.groupdict()
    return {}


def find_specnn(nnpath, nntype='FlxEm', cwcversion=None, nnversion=None, setup=None):
    """
    Path of a spectral NN file.  nnpath is either the file itself or a
    directory, in which case the file is looked up from the tags as
    cwc_{cwcversion}_{nntype}_{setup}_{nnversion}.h5 (or the older
    cwc_{cwcversion}_{setup}_{nntype}_{nnversion}.h5).  setup may be the
    full setup name ('APOGEE_R25000_15100-17000') or its start ('APOGEE').
    Tags that are not given match anything, but exactly one file has to match.
    """
    if nnpath is None:
        raise IOError('... Must provide a path to the ANN model')
    if os.path.isfile(nnpath):
        return nnpath
    if not os.path.isdir(nnpath):
        raise FileNotFoundError(f'No spectral NN file or directory at {nnpath}')

    family = 'FlxEm' if flxem_requested_version(nntype) is not False else nntype

    def _match(tags, exact):
        return (bool(tags)
                and (tags['nntype'] == family)
                and (cwcversion is None or tags['cwcversion'] == cwcversion)
                and (nnversion is None or tags['nnversion'] == nnversion)
                and (setup is None or tags['setup'] == setup
                     or ((not exact) and tags['setup'].startswith(setup + '_'))))

    allfiles = sorted(glob.glob(os.path.join(nnpath, 'cwc_*.h5')))
    # a setup given in full wins over the setups that only start with it
    flist = [f for f in allfiles if _match(parse_specnn_filename(f), True)]
    if len(flist) == 0:
        flist = [f for f in allfiles if _match(parse_specnn_filename(f), False)]

    request = f'nntype={family}, cwcversion={cwcversion}, nnversion={nnversion}, setup={setup}'
    if len(flist) == 0:
        raise FileNotFoundError(f'No spectral NN file in {nnpath} for {request}')
    if len(flist) > 1:
        raise ValueError(
            f'{len(flist)} spectral NN files in {nnpath} match {request}; '
            'give cwcversion, nnversion and setup to select one of:\n  '
            + '\n  '.join(os.path.basename(f) for f in flist))
    return flist[0]


class Net(object):
    def __init__(self, nnpath=None,nntype='MLP_v1',normed=False,
                 cwcversion=None,nnversion=None):
        self.normed = normed
        self.nnpath = nnpath
        # tags of the model: the ones asked for here, replaced in readNN by
        # what the file says when it carries them
        self.nntype = nntype
        self.cwcversion = cwcversion
        self.nnversion = nnversion
        self.readNN(nnpath=nnpath,nntype=nntype)

    def _build_input_spec_from_teff_order(self,x_in):
            """
            Convert the caller's input vector, in the order self.inpars
            ([Teff, logg, feh, afe, vmic, <extra labels>, Av, Rv]), into the
            file's label_i order, including Teff→log10(Teff) if the file
            expects 'logt' (or similar). Works for batch or 1D.
            """
            import jax.numpy as jnp

            # ensure batch dimension
            if x_in.ndim == 1:
                x = x_in[None, :]
                squeeze = True
            else:
                x = x_in
                squeeze = False

            if x.shape[-1] != len(self.inpars):
                raise ValueError(
                    f"this spectral NN expects {len(self.inpars)} inputs "
                    f"{self.inpars}, got shape {x.shape}"
                )

            vals = {nm: x[:, ii] for ii, nm in enumerate(self.inpars)}
            vals['logt'] = jnp.log10(vals['teff'])
            cols = [vals[spec_label_name(nm)] for nm in self.label_i]

            X = jnp.stack(cols, axis=-1)
            return X[0] if squeeze else X

    def readNN(self,nnpath=None,nntype='MLP_v1'):
        # read in normalization info
        nnh5 = h5py.File(nnpath,'r')

        self.label_i = [x.decode('utf-8') for x in nnh5['label_i'][()]]
        self.label_o = [x.decode('utf-8') for x in nnh5['label_o'][()]]

        # the caller's input vector follows from the labels in the file
        self.inpars, self.extrapars = spec_input_layout(self.label_i)

        self.resolution = nnh5["meta"].attrs.get('resolution', None)
        self.pixels_per_resel = nnh5["meta"].attrs.get('pixels_per_resel', None)

        # wavelengths, for convenience
        if _exists(nnh5, 'wavelengths_A'):
            self.wavelengths_A = jnp.asarray(nnh5['wavelengths_A'][()],
                                                dtype=jnp.float64)
        else:
            self.wavelengths_A = None

        # ===== FlxEm loader (fluxed CWC emulators, cwcflux) =====
        # Its inputs are only the stellar labels (which ones is read from
        # label_i) and dust is applied analytically, so skip the Av/Rv lookups.
        flxem_req = flxem_requested_version(nntype)
        if flxem_req is not False:
            self._read_flux_emulator(nnh5, flxem_req)
            nnh5.close()
            return

        # --- index map by name (lowercased contains) ---
        li_low = [s.lower() for s in self.label_i]
        def _find(*cands):
            for c in cands:
                if c in li_low:
                    return li_low.index(c)
            raise KeyError(f"Missing any of {cands} in label_i: {self.label_i}")

        self._i_logt_or_teff = _find('logt','logteff','log10teff','teff')
        self._i_logg = _find('logg')
        self._i_feh  = _find('feh','[fe/h]')
        self._i_afe  = _find('afe','alpha','[a/fe]','[alpha/fe]')
        self._i_vmic = _find(
                        'vmic', 'vt', 'vturb', 'vmic_turb',
                        'v_micro', 'micro', 'microturbulence', 'v_turb'
                    )
        self._i_av   = _find('av')
        self._i_rv   = _find('rv')
        # phys is 5-tuple in this order:
        self._i_phys = (self._i_logt_or_teff, self._i_logg, self._i_feh, self._i_afe, self._i_vmic)

        if self.normed:
            self.norm_i, self.norm_o = _read_norms(nnh5, self.label_i, self.label_o)
    
        self.D_in = len(self.label_i)
        self.D_out = len(self.label_o)

        # ===== SpectralMLP_v1 loader =====
        if (nntype == 'MLP_v1'):

            def _rp(k):
                """
                Robust parameter fetcher, same pattern as in MLP_v2:
                tries 'k', then 'k' with '.' → '/' substitution.
                """
                if k in nnh5:
                    return nnh5[k][()]
                ks = k.replace('.', '/')
                if ks in nnh5:
                    return nnh5[ks][()]
                raise KeyError(f"Param key not found: {k}")

            to32 = lambda a: jnp.asarray(a, dtype=jnp.float32)

            # ----- basis + μ_log -----
            # B: (K, L), used as FixedMatMul after toK
            Bmat = to32(_rp('model/f0.B.B'))          # (K, L)
            # μ_log: root or model-level; prefer model-level with fallback
            try:
                mu_log_model = to32(_rp('model/mu_log'))
            except KeyError:
                mu_log_model = to32(_rp('mu_log'))
            mu_log_model = mu_log_model.reshape(1, -1)  # (1, L)

            # ----- f0 (phys-only; log-flux base) -----
            b1   = to32(_rp('model/f0.lin1.bias'))
            b2   = to32(_rp('model/f0.lin2.bias'))
            b3   = to32(_rp('model/f0.lin3.bias'))
            bK   = to32(_rp('model/f0.toK.bias'))

            W1   = to32(_rp('model/f0.lin1.weight')).T   # (in, out)
            W2   = to32(_rp('model/f0.lin2.weight')).T
            W3   = to32(_rp('model/f0.lin3.weight')).T
            WK   = to32(_rp('model/f0.toK.weight')).T    # (H3, K)

            ln1b = to32(_rp('model/f0.ln1.bias'))
            ln2b = to32(_rp('model/f0.ln2.bias'))
            ln3b = to32(_rp('model/f0.ln3.bias'))
            ln1s = to32(_rp('model/f0.ln1.weight'))
            ln2s = to32(_rp('model/f0.ln2.weight'))
            ln3s = to32(_rp('model/f0.ln3.weight'))

            # ----- khat ([phys, Rv]) -----
            kb1   = to32(_rp('model/khat.lin1.bias'))
            kb2   = to32(_rp('model/khat.lin2.bias'))
            kbout = to32(_rp('model/khat.linout.bias'))
            Wk1   = to32(_rp('model/khat.lin1.weight')).T
            Wk2   = to32(_rp('model/khat.lin2.weight')).T
            Wkout = to32(_rp('model/khat.linout.weight')).T

            # ----- resid (full input) -----
            rb1   = to32(_rp('model/resid.lin1.bias'))
            rb2   = to32(_rp('model/resid.lin2.bias'))
            Wr1   = to32(_rp('model/resid.lin1.weight')).T
            Wr2   = to32(_rp('model/resid.lin2.weight')).T

            # ----- gates -----
            ext_gate = to32(_rp('model/ext_gate'))  # shape (1,)
            res_gate = to32(_rp('model/res_gate'))  # shape (1,)

            # ----- dimensions / sanity checks -----
            D_in  = self.D_in
            D_out = self.D_out                  # number of wavelength points
            d_phys = W1.shape[0]                # phys inputs for f0
            K      = Bmat.shape[0]              # latent rank
            assert W1.shape[0] == d_phys
            assert WK.shape[1] == K
            assert Bmat.shape[1] == D_out
            assert Wr1.shape[0] == D_in
            assert Wk1.shape[0] == (d_phys + 1) # [phys, Rv]

            # ----- build nnx.Linear layers -----
            # f0 (phys-only)
            f0_lin1 = nnx.Linear(W1.shape[0],  W1.shape[1],  rngs=nnx.Rngs(0)); f0_lin1.kernel = nnx.Param(W1);  f0_lin1.bias = nnx.Param(b1)
            f0_lin2 = nnx.Linear(W2.shape[0],  W2.shape[1],  rngs=nnx.Rngs(0)); f0_lin2.kernel = nnx.Param(W2);  f0_lin2.bias = nnx.Param(b2)
            f0_lin3 = nnx.Linear(W3.shape[0],  W3.shape[1],  rngs=nnx.Rngs(0)); f0_lin3.kernel = nnx.Param(W3);  f0_lin3.bias = nnx.Param(b3)
            f0_toK  = nnx.Linear(WK.shape[0],  WK.shape[1],  rngs=nnx.Rngs(0)); f0_toK.kernel  = nnx.Param(WK);  f0_toK.bias  = nnx.Param(bK)

            # khat
            kh_lin1 = nnx.Linear(Wk1.shape[0], Wk1.shape[1], rngs=nnx.Rngs(0)); kh_lin1.kernel = nnx.Param(Wk1); kh_lin1.bias = nnx.Param(kb1)
            kh_lin2 = nnx.Linear(Wk2.shape[0], Wk2.shape[1], rngs=nnx.Rngs(0)); kh_lin2.kernel = nnx.Param(Wk2); kh_lin2.bias = nnx.Param(kb2)
            kh_out  = nnx.Linear(Wkout.shape[0],Wkout.shape[1],rngs=nnx.Rngs(0)); kh_out.kernel = nnx.Param(Wkout);kh_out.bias = nnx.Param(kbout)

            # resid
            rs_lin1 = nnx.Linear(Wr1.shape[0], Wr1.shape[1], rngs=nnx.Rngs(0)); rs_lin1.kernel = nnx.Param(Wr1); rs_lin1.bias = nnx.Param(rb1)
            rs_out  = nnx.Linear(Wr2.shape[0], Wr2.shape[1], rngs=nnx.Rngs(0)); rs_out.kernel  = nnx.Param(Wr2); rs_out.bias  = nnx.Param(rb2)

            # store everything we need for forward
            self._spec_ln_params = ((ln1s, ln1b), (ln2s, ln2b), (ln3s, ln3b))
            self._spec_f0_layers = (f0_lin1, f0_lin2, f0_lin3, f0_toK, Bmat)
            self._spec_kh_layers = (kh_lin1, kh_lin2, kh_out)
            self._spec_rs_layers = (rs_lin1, rs_out)

            self._spec_mu_log        = mu_log_model                   # (1, D_out)
            self._spec_ext_gate_raw  = ext_gate                       # (1,)
            self._spec_res_gate_raw  = res_gate                       # (1,)
            self._spec_max_khat      = 10.0   # same defaults as PyTorch
            self._spec_max_resid_dex = 0.5


            # ----- core forward in *normalized input* space -----
            def _forward_spec(x_file_norm):
                """
                x_file_norm: input in file's label_i order, normalized by norm_i
                             (i.e., exactly what the PyTorch model saw).

                Returns: log10 flux array (B, D_out), already including μ_log
                         and extinction+residual lanes.
                """
                import jax
                import jax.numpy as jnp

                x_file_norm = jnp.asarray(x_file_norm, dtype=jnp.float32)
                single = (x_file_norm.ndim == 1)
                if single:
                    x_file_norm = x_file_norm[None, :]

                Bsz = x_file_norm.shape[0]

                # indices: phys slice, Av, Rv (already set earlier in readNN)
                phys = x_file_norm[:, jnp.array(self._i_phys)]  # (B, d_phys)

                # Av, Rv as *normalized* inputs (matches training)
                Av = x_file_norm[:, self._i_av]   if hasattr(self, '_i_av') else jnp.zeros((Bsz,), dtype=x_file_norm.dtype)
                Rv = x_file_norm[:, self._i_rv]   if hasattr(self, '_i_rv') else jnp.full((Bsz,), 3.1, dtype=x_file_norm.dtype)

                # ----- stellar head f0: (Linear → SiLU → LN) ×3 → toK → B -----
                (f0_lin1, f0_lin2, f0_lin3, f0_toK, Bmat_) = self._spec_f0_layers
                (g1, b1_), (g2, b2_), (g3, b3_) = self._spec_ln_params

                z = nnx.silu(f0_lin1(phys))
                z = _layernorm_last(z, g1, b1_)
                z = nnx.silu(f0_lin2(z))
                z = _layernorm_last(z, g2, b2_)
                z = nnx.silu(f0_lin3(z))
                z = _layernorm_last(z, g3, b3_)
                zK = f0_toK(z)                # (B, K)
                base_log = zK @ Bmat_         # (B, D_out)
                base_log = base_log + self._spec_mu_log  # add μ_log

                # ----- extinction lane: khat([phys,Rv]) -----
                (kh_lin1, kh_lin2, kh_out) = self._spec_kh_layers
                kh_in = jnp.concatenate([phys, Rv[:, None]], axis=-1)
                zk = nnx.silu(kh_lin1(kh_in))
                zk = nnx.silu(kh_lin2(zk))
                k_hat = jax.nn.softplus(kh_out(zk))  # (B, D_out) ≥ 0

                max_k = self._spec_max_khat
                if max_k is not None:
                    k_hat = jnp.minimum(k_hat, max_k)

                # ----- residual lane: resid(full x) -----
                (rs_lin1, rs_out) = self._spec_rs_layers
                r_hat = rs_out(nnx.silu(rs_lin1(x_file_norm)))  # (B, D_out)

                max_r = self._spec_max_resid_dex
                if max_r is not None:
                    r_hat = jnp.clip(r_hat, -max_r, max_r)

                # ----- gates -----
                g_ext = jax.nn.sigmoid(self._spec_ext_gate_raw)  # (1,)
                g_res = jax.nn.sigmoid(self._spec_res_gate_raw)  # (1,)

                # Av here is still normalized (matches how PyTorch saw it)
                ext_term = (-0.4 * Av[:, None]) * k_hat * g_ext
                r_hat = r_hat * g_res

                y_log = base_log + ext_term + r_hat
                return y_log[0] if single else y_log

            self._eval_core_spec = _forward_spec
            self.eval = self.evalSpec

    def _read_flux_emulator(self, nnh5, requested_version=None):
        """
        FlxEm v1 (cwcflux) networks:

            log10 H_nu = s_bol(Teff) + z(theta) @ B + mu          (mode 'bol')
            z = toK( [Linear -> SiLU -> LayerNorm -> FiLM(theta)] x N  (x) )

        with x = (theta - x_mu) / x_sd, theta in label_i order
        ((logt, logg, feh, afe) for the CWC v2.0 models and
        (logt, logg, feh, afe, vmic, y, mlt) for CWC v3.0; the number of
        inputs and the layer widths are taken from the file),
        FiLM: h <- (1 + gamma(x)) * h + beta(x),
        B a fixed PCA basis, and s_bol = 4 log Teff + log10(sigma/4pi).
        Dust is applied exactly per pixel with the G23 coefficients stored in
        /extinction (A(lam)/A(V) = a + b (1/Rv - 1/3.1)).
        """
        import json
        meta = nnh5['meta'].attrs
        version = int(meta.get('nn_version', 1))
        if requested_version is not None and requested_version != version:
            raise ValueError(
                f"nntype 'FlxEm_v{requested_version}' requested but the file is "
                f"FlxEm v{version}; use nntype='FlxEm_v{version}' or 'FlxEm'")
        if version not in FLXEM_VERSIONS:
            raise NotImplementedError(
                f"FlxEm v{version} not supported by this Payne (have {FLXEM_VERSIONS})")
        self.flxem_version = version

        # nntype / cwcversion / nnversion of the model: from the file's
        # metadata, else from its name; a tag the caller asked for has to agree
        ftags = parse_specnn_filename(self.nnpath)
        asked = {'cwcversion': self.cwcversion, 'nnversion': self.nnversion}
        self.nntype = str(meta.get('nntype', meta.get('nn_family', 'FlxEm')))
        for tag in ('cwcversion', 'nnversion'):
            found = meta.get(tag, ftags.get(tag, None))
            found = None if found is None else str(found)
            if (asked[tag] is not None) and (found is not None) and (asked[tag] != found):
                raise ValueError(
                    f"{tag}='{asked[tag]}' requested but {self.nnpath} is {tag}='{found}'")
            setattr(self, tag, found if found is not None else asked[tag])
        mode = str(meta['mode'])
        film = str(meta['film'])
        n_layers = len(json.loads(meta['hidden']))
        if mode not in ('direct', 'bol') or film not in ('theta', 'None'):
            raise NotImplementedError(
                f"FlxEm v1 mode={mode!r}, film={film!r} not supported in JAX")

        f32 = lambda a: jnp.asarray(a, dtype=jnp.float32)
        P = {k: f32(nnh5['model'][k][()]) for k in nnh5['model'].keys()}
        ext_a = f32(nnh5['extinction/a'][()])
        ext_b = f32(nnh5['extinction/b'][()])
        x_mu, x_sd = P['x_mu'], P['x_sd']

        self.D_in = len(self.label_i)
        self.D_out = len(self.label_o)
        self.flux_meta = {k: meta[k] for k in meta.keys()}
        self.input_ranges = json.loads(meta['input_ranges']) if 'input_ranges' in meta else {}

        def lin(name, h):
            return h @ P[name + '.weight'].T + P[name + '.bias']

        def intrinsic(x_file):
            """x_file: (B, D_in) raw labels in label_i order -> (B, L) log10 H_nu."""
            x = (x_file - x_mu) / x_sd
            h = x
            for i in range(n_layers):
                h = jax.nn.silu(lin(f'lins.{i}', h))
                h = _layernorm_last(h, P[f'norms.{i}.weight'], P[f'norms.{i}.bias'])
                if film == 'theta':
                    gb = lin(f'films.{i}.net.2', jax.nn.silu(lin(f'films.{i}.net.0', x)))
                    gamma, beta = jnp.split(gb, 2, axis=-1)
                    h = (1.0 + gamma) * h + beta
            y = lin('toK', h)
            y = (y @ P['B'] if 'B' in P else y) + P['mu']
            if mode == 'bol':
                y = y + (P['bol_a'] * x[:, 0] + P['bol_b'])[:, None]
            return y

        self._flux_intrinsic = intrinsic
        self._ext_a, self._ext_b = ext_a, ext_b
        self.eval = self.evalFlux

    def evalFlux(self, x):
        """
        Evaluate a FlxEm model.

        x : the labels in the order self.inpars, or a batch of them:
            [Teff, logg, FeH, aFe, vmic, Av, Rv] for the CWC v2.0 models
            (vmic is ignored, it is fixed at 2 km/s in that grid) and
            [Teff, logg, FeH, aFe, vmic, Y, alpha_mlt, Av, Rv] for CWC v3.0.
        Returns log10 H_nu (reddened by Av, Rv), shape (L,) or (B, L).
        """
        x_i = jnp.asarray(x, dtype=jnp.float32)
        single = (x_i.ndim == 1)
        xb = x_i[None, :] if single else x_i
        X = self._build_input_spec_from_teff_order(xb)      # (B, D_in), label_i order
        y = self._flux_intrinsic(X)
        av, rv = xb[:, -2:-1], xb[:, -1:]      # always the last two inputs
        y = y - 0.4 * av * (self._ext_a + self._ext_b * (1.0 / rv - 1.0 / 3.1))
        return y[0] if single else y

    def evalSpec(self, x):
        """
        Evaluate SpectralMLP_v1 model.

        Parameters
        ----------
        x : array-like
            Canonical spectral input order:
                [Teff, logg, FeH, aFe, vmic, Av, Rv]
            or (B, 7) batch of those.

        Returns
        -------
        y_den : jnp.ndarray
            Predicted log10(flux) per wavelength in label_o order.
            If `self.normed` is True and output norms exist, this is
            *denormalized* using norm_o (i.e., back to the training
            log-flux scale).
        """

        x_i = jnp.asarray(x, dtype=jnp.float32)
        single = (x_i.ndim == 1)

        # 1) caller → file input order (Teff→log10 if needed, vmic mapped)
        x_for_file = self._build_input_spec_from_teff_order(x_i)

        # 2) normalize inputs with dict norms (label_i order)
        if self.normed:
            mi = jnp.array([self.norm_i[l][0] for l in self.label_i], dtype=jnp.float32)
            si = jnp.array([self.norm_i[l][1] for l in self.label_i], dtype=jnp.float32)
            si = jnp.where(si == 0.0, 1.0, si)
            if single:
                x_norm = (x_for_file - mi) / si
            else:
                x_norm = (x_for_file - mi[None, :]) / si[None, :]
        else:
            x_norm = x_for_file

        # 3) forward core (already in model order & normalized)
        y = self._eval_core_spec(x_norm)   # (B,D_out) or (D_out,) if single

        # 4) denormalize outputs with dict norms (label_o order)
        if self.normed:
            mo = jnp.array([self.norm_o[l][0] for l in self.label_o], dtype=jnp.float32)
            so = jnp.array([self.norm_o[l][1] for l in self.label_o], dtype=jnp.float32)
            if y.ndim == 1:
                y_den = y * so + mo
            else:
                y_den = y * so[None, :] + mo[None, :]
        else:
            y_den = y

        # 5) squeeze if single
        if single and (y_den.ndim == 2) and (y_den.shape[0] == 1):
            return y_den[0]
        return y_den

class modpred(object):
    """docstring for modpred"""
    def __init__(self, nnpath=None, nntype='MLP_v0', norm=True,
                 cwcversion=None, nnversion=None, setup=None):
        super(modpred, self).__init__()

        # nnpath is the NN file, or a directory to search with the tags
        self.nnpath = find_specnn(
            nnpath, nntype=nntype, cwcversion=cwcversion,
            nnversion=nnversion, setup=setup)

        self.normed = norm

        self.anns = Net(nnpath=self.nnpath,nntype=nntype,normed=self.normed,
                        cwcversion=cwcversion,nnversion=nnversion)
        self.inlabels   = self.anns.label_i
        self.outlabels  = self.anns.label_o
        self.wavelength = self.anns.wavelengths_A
        self.resolution = self.anns.resolution

        # layout of the input vector of pred / predspec
        self.inpars     = self.anns.inpars
        self.extrapars  = self.anns.extrapars

        # tags that identify the model
        self.nntype     = self.anns.nntype
        self.cwcversion = self.anns.cwcversion
        self.nnversion  = self.anns.nnversion

    def pred(self,inpars):
        # model is in F_nu, convert to F_lambda
        C_A_PER_S = 2.99792458e18
        f_nu = 10.0**self.anns.eval(inpars)
        f_lambda = f_nu * (C_A_PER_S / (self.wavelength ** 2)) * (4.0 * jnp.pi)
        return f_lambda
    
    def predspec(self, pars):
        """
        pars: the labels in the order self.inpars,
              [Teff, logg, feh, afe, vmic, <extra labels>, Av, Rv]
        """

        if isinstance(pars,list):
            pars = jnp.asarray(pars)
        
        # make copy of input array so that the code doesn't change inplace
        pars = jnp.copy(pars)

        # make the prediction
        y_i = self.pred(pars)        
        
        return y_i