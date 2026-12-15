# #!/usr/bin/env python
# -*- coding: utf-8 -*-

import jax
from jax import lax
import jax.numpy as np
from datetime import datetime

from .fitutils import polycalc

# log10 (R_sun / pc)^2, converts a surface flux F_lambda into the observed
# flux f_lambda = F_lambda * (R/dist)^2 for R in R_sun and dist in pc
LOG_RSUN_PC_SQ = 2.0 * np.log10(6.957E+10 / 3.0856775814913673E+18)

def _avrv_spec_layout(nntype):
    """True for spectral NNs whose genspec pars carry [..., Av, Rv, ...]
    (MLP_v* and the FlxEm family: 'FlxEm', 'FlxEm_v<N>', alias 'FluxEmulator')."""
    return (nntype in ('MLP_v0', 'MLP_v1', 'MLP_v2', 'FluxEmulator')
            or (isinstance(nntype, str) and nntype.startswith('FlxEm')))

class GenMod(object):
    """docstring for GenMod"""
    def __init__(self, *arg, **kwargs):
        super(GenMod, self).__init__()
        self.verbose = kwargs.get('verbose',False)
        
    def _initspecnn(self,nnpath=None,**kwargs):
        """
        Initialize the spectral NN.

        nnpath : the NN file, or (FlxEm) a directory holding
            cwc_{cwcversion}_{nntype}_{setup}_{nnversion}.h5
        nntype (or NNtype) : architecture, e.g. 'FlxEm'
        cwcversion : CWC grid the NN was trained on, e.g. 'v3.0'
        nnversion  : training run of the NN, e.g. 'v1'
        setup      : instrument setup, e.g. 'APOGEE_R25000_15100-17000';
            only used to find the file when nnpath is a directory

        With a file, cwcversion and nnversion are optional and are checked
        against the file when given. These tags are separate from the ones
        given to _initphotnn. Afterwards:

        self.sNNtype, self.scwcversion, self.snnversion : tags of the model
        self.specextrapars : labels the NN takes besides Teff, logg, FeH,
            aFe and vmic, as the genspec keywords that set them
            (['Y', 'alpha_mlt'] for CWC v3.0, [] for CWC v2.0)
        self.specpars : names of the genspec pars before the pc terms
        """
        from .fitutils import polycalc
        
        self.scwcversion = None
        self.snnversion = None
        self.specextrapars = []

        self.sNNtype = kwargs.get('nntype',kwargs.get('NNtype',None))
        if self.sNNtype is None:
            self.sNNtype = 'LinNet'

        if self.sNNtype == 'YST1' or self.sNNtype == 'LinNet':
            # if NNtype == 'PC':
            #     from Payne.predict.predictspec_multi import PayneSpecPredict
            # else:
            #     from Payne.predict.ystpred import PayneSpecPredict

            # carbon_bool = kwargs.get('carbon_bool',False)

            from .predictspec import PayneSpecPredict
            # initialize the Payne Spectrum Predictor
            Cnnpath = kwargs.get('Cnnpath',None)
            if Cnnpath is None:
                self.PP = PayneSpecPredict(nnpath=nnpath,NNtype=self.sNNtype)
            else:
                self.PP = PayneSpecPredict(nnpath=nnpath,Cnnpath=Cnnpath,NNtype=self.sNNtype)
        elif _avrv_spec_layout(self.sNNtype):
            from .predictspec import PayneSpecPredictNew
            self.PP = PayneSpecPredictNew(
                nnpath=nnpath,nntype=self.sNNtype,
                cwcversion=kwargs.get('cwcversion',None),
                nnversion=kwargs.get('nnversion',None),
                setup=kwargs.get('setup',None),
                )
            self.scwcversion = self.PP.cwcversion
            self.snnversion = self.PP.nnversion
            # labels the NN takes beyond [Teff, logg, FeH, aFe, vmic], read
            # from the NN file; they are genspec keywords
            from .specNN import SPEC_LABEL_KWARGS
            self.specextrapars = [SPEC_LABEL_KWARGS.get(kk,kk) for kk in self.PP.extrapars]

            print(f"[ThePayne] Initialized spectral NN with:")
            print(f"[ThePayne] type: {self.sNNtype}, cwcversion: {self.scwcversion}, nnversion: {self.snnversion}")
            print(f"[ThePayne] input labels: {self.PP.modpars}")
            print(f"[ThePayne] file: {self.PP.nnpath}")
        else:
            raise IOError('NNtype not recognized')

        # names of the genspec pars, before the pc terms
        self.specpars = ['Teff','logg','FeH','aFe','vrad','vrot','vmic','inst_R']
        if _avrv_spec_layout(self.sNNtype):
            self.specpars += ['Av','Rv']

    def _initphotnn(self, filterarray, nnpath=None, **kwargs):
        """
        Initialize the photometric NNs in the directory nnpath.

        nntype (or NNtype) : architecture, e.g. 'MLP_v2'
        cwcversion : CWC grid the NNs were trained on, e.g. 'v2.0'
        nnversion  : training run of the NNs, e.g. 'v5'

        These tags are separate from the ones given to _initspecnn.
        Afterwards:

        self.pNNtype, self.pcwcversion, self.pnnversion : tags of the NNs
        self.photextrapars : labels the NNs take besides Teff, logg, FeH,
            aFe, Av and Rv, as the genphot keywords that set them
            (['vmic', 'Y', 'alpha_mlt'] for CWC v3.0, [] for CWC v2.0)
        """
        self.pcwcversion = None
        self.pnnversion = None
        self.photextrapars = []
        self.filterarray = filterarray
        self.pNNtype = kwargs.get('nntype', kwargs.get('NNtype', "LinNet"))

        if (self.pNNtype is None) or (self.pNNtype == 'LinNet'):
            from .predictsed import FastPayneSEDPredict
            self.fppsed = FastPayneSEDPredict(
                usebands=self.filterarray, nnpath=nnpath,
            )
        elif self.pNNtype in ('MLP_v0', 'MLP_v1', 'MLP_v2'):
            self.pcwcversion = kwargs.get('cwcversion','v1.0')
            self.pnnversion = kwargs.get('nnversion',None)
            # older names of the photometric tags
            self.cwcversion = self.pcwcversion
            self.nnversion = self.pnnversion
            from .predictsed import PayneSEDPredict
            self.fppsed = PayneSEDPredict(
                usesys=self.filterarray, nnpath=nnpath, nntype=self.pNNtype,
                cwcversion=self.cwcversion, nnversion=self.nnversion,
                norm=kwargs.get('norm', True),
                singlefile=kwargs.get('singlefile', None),
            )
            # the training run found, when none was asked for
            self.pnnversion = self.nnversion = self.fppsed.nnversion
            # labels the NNs take beyond [Teff, logg, FeH, aFe, Av, Rv],
            # read from the NN files; they are genphot keywords
            self.photextrapars = list(self.fppsed.extrapars)
        else:
            raise IOError('NNtype not recognized')

        print(f"[ThePayne] Initialized photometric NN with:")
        print(f"[ThePayne] type: {self.pNNtype}, cwcversion: {self.pcwcversion}, nnversion: {self.pnnversion}")
        print(f"[ThePayne] extra labels: {self.photextrapars}")
        print(f"[ThePayne] filters {self.filterarray}")
        print(f"[ThePayne] files: {self.fppsed.flist}")

        if self.filterarray is None:
            self.filterarray = self.fppsed.filternames
            
    def genspec(self,pars,outwave=None,verbose=False,modpoly=False,
                normalize=False,logR=None,dist=None,Y=None,alpha_mlt=None):
        """
        Predict a spectrum on outwave.

        pars : [Teff, logg, FeH, aFe, vrad, vrot, vmic, inst_R, pc0, pc1, ...]
            or, for NNs with Av/Rv inputs (MLP_v*, FlxEm*),
            [Teff, logg, FeH, aFe, vrad, vrot, vmic, inst_R, Av, Rv, pc0, pc1, ...]
            The layout does not depend on the labels the NN was trained on.

        Y, alpha_mlt : helium mass fraction and mixing length, for NNs
            trained on them (CWC v3.0; self.specextrapars lists the ones
            the loaded NN takes). When None, alpha_mlt = 2.03 and Y follows
            from FeH and aFe through the enrichment law dY/dZ = 1.32 with
            Y = 0.2735 at solar composition (specNN.default_helium). A NN
            that was not trained on them ignores them, as the CWC v2.0 NNs
            ignore vmic.

        For FlxEm NNs the model is F_lambda in erg/s/cm^2/A, reddened by Av, Rv.
        By default this is the surface flux of the star.

        modpoly   : multiply the model by the Chebyshev polynomial pc0, pc1, ...
        normalize : divide the model by its mean before applying the polynomial
        logR, dist: if given (log10 R in R_sun, dist in pc), scale the model to
                    the observed flux, F_lambda * (R/dist)^2
        """
        # define parameters from pars array
        Teff = pars[0]
        logg = pars[1]
        FeH  = pars[2]
        aFe = pars[3]
        
        indict = {}
        indict['teff']   = Teff
        indict['logg']   = logg
        indict['feh']    = FeH
        indict['afe']    = aFe
        
        if _avrv_spec_layout(self.sNNtype):
            radvel = pars[4]
            rotvel = pars[5]
            vmic = pars[6]
            inst_R = pars[7]
            av = pars[8]
            rv = pars[9]
            pcindstart = 10

            indict['av']     = av
            indict['rv']     = rv

            # labels only some NNs take; None gives the default in getspec
            indict['Y'] = Y
            indict['alpha_mlt'] = alpha_mlt

        else:
            radvel = pars[4]
            rotvel = pars[5]
            vmic = pars[6]
            inst_R = pars[7]
            pcindstart = 8

        indict['rad_vel'] = radvel
        indict['rot_vel'] = rotvel
        indict['vmic']   = vmic
        indict['inst_R'] = inst_R
        indict['outwave'] = outwave
        indict['verbose'] = False

        # if verbose:
        #     jax.debug.print('Teff   = {}'.format(Teff))
        #     jax.debug.print('log(g) = {}'.format(logg))
        #     jax.debug.print('[Fe/H] = {}'.format(FeH))
        #     jax.debug.print('[a/Fe] = {}'.format(aFe))
        #     jax.debug.print('Vrad   = {}'.format(radvel))
        #     jax.debug.print('Vstar  = {}'.format(rotvel))
        #     jax.debug.print('Vmic   = {}'.format(vmic))
        #     # print('InstR  = {}'.format(inst_R))
        #     if self.sNNtype in ('MLP_v0', 'MLP_v1', 'MLP_v2'):
        #         jax.debug.print('Av     = {}'.format(av))
        #         jax.debug.print('Rv     = {}'.format(rv))        

        # predict model flux at model wavelengths
        modwave_i,modflux_i = self.PP.getspec(**indict)
        # modwave_i,modflux_i = self.PP.getspec(
        #     Teff=Teff,logg=logg,feh=FeH,afe=aFe,rad_vel=radvel,rot_vel=rotvel,
        #     inst_R=inst_R,vmic=vmic,
        #     outwave=outwave, verbose=True)       

        def modpolyfn(wave):            
            polycoef = pars[pcindstart:]
            polycoef += [0]
            epoly = polycalc(polycoef,wave)
            return epoly

        def modpolydefault(wave):
            return np.ones(len(wave))

        # divide the model by its mean, before the polynomial so pc0 sets the scale
        modflux_i = modflux_i / np.where(normalize, np.mean(modflux_i), 1.0)

        # scale the surface flux to the observed flux using the radius and distance
        if (logR is None) != (dist is None):
            raise ValueError('genspec needs both logR and dist to scale the flux')
        if logR is not None:
            if not _avrv_spec_layout(self.sNNtype):
                raise ValueError(f'logR and dist need a NN that predicts F_lambda, not {self.sNNtype}')
            modflux_i = modflux_i * 10.0**(LOG_RSUN_PC_SQ + 2.0*logR - 2.0*np.log10(dist))

        # if polynomial normalization is turned on then multiply model by it
        epoly = lax.cond(modpoly,modpolyfn,modpolydefault,modwave_i)
        
        # now multiply the model by the polynomial normalization poly
        modflux_i = modflux_i*epoly

        return modwave_i,modflux_i

    def _photextra(self,vmic,Y,alpha_mlt):
        # keywords for the labels only some photometric NNs take
        if len(self.photextrapars) == 0:
            return {}
        return {'vmic':vmic,'Y':Y,'alpha_mlt':alpha_mlt}

    def genphot(self,pars,rvfree=False,verbose=False,
                vmic=None,Y=None,alpha_mlt=None):
        """
        Predict the photometry.

        pars : [Teff, logg, FeH, aFe, logR, Dist, Av] or, with rvfree,
            [Teff, logg, FeH, aFe, logR, Dist, Av, Rv]
            The layout does not depend on the labels the NNs were trained on.

        vmic, Y, alpha_mlt : microturbulence, helium mass fraction and
            mixing length, for NNs trained on them (CWC v3.0;
            self.photextrapars lists the ones the loaded NNs take). When
            None, vmic = 1 km/s, alpha_mlt = 2.03 and Y follows from FeH
            and aFe as in genspec. NNs that were not trained on them
            ignore them.
        """
        # define parameters from pars array
        Teff = pars[0]
        logg = pars[1]
        FeH  = pars[2]
        aFe  = pars[3]
        logR = pars[4]
        Dist = pars[5]
        Av   = pars[6]

        Rv = lax.cond(rvfree,lambda _:pars[7],lambda _ :3.1,None)

        logTeff = np.log10(Teff)

        logL = 2.0*logR + 4.0*(logTeff - np.log10(5770.0))

        # create parameter dictionary
        photpars = {}
        photpars['logt'] = logTeff
        photpars['logg'] = logg
        photpars['feh']  = FeH
        photpars['afe']  = aFe
        photpars['logl'] = logL
        photpars['dist'] = Dist
        photpars['av']   = Av
        photpars['rv']   = Rv

        # create filter list and arrange photometry to this list

        # sed = self.ppsed.sed(filters=filterlist,**photpars)
        sed = self.fppsed.sed(**photpars,**self._photextra(vmic,Y,alpha_mlt))

        # old NN return list of BCs, newer models return dictionaries
        if isinstance(sed,dict):
            outdict = sed
        else:
            outdict = {ff_i:sed_i for sed_i,ff_i in zip(sed,self.filterarray)}

        return outdict

    def genphot_scaled(self,pars,verbose=False,
                       vmic=None,Y=None,alpha_mlt=None):
        # define parameters from pars array
        Teff = pars[0]
        logg = pars[1]
        FeH  = pars[2]
        aFe  = pars[3]
        logA = pars[4]
        Av   = pars[5]
        # Rv   = pars[6]

        logTeff = np.log10(Teff)

        # create parameter dictionary
        photpars = {}
        photpars['logt'] = logTeff
        photpars['logg'] = logg
        photpars['feh']  = FeH
        photpars['afe']  = aFe
        photpars['logA'] = logA
        photpars['av']   = Av
        photpars['rv']   = 3.1 #Rv

        # create filter list and arrange photometry to this list
        sed = self.fppsed.sed(**photpars,**self._photextra(vmic,Y,alpha_mlt))

        outdict = {ff_i:sed_i for sed_i,ff_i in zip(sed,self.filterarray)}

        return outdict
