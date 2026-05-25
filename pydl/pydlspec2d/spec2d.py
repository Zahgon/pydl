# Licensed under a 3-clause BSD style license - see LICENSE.rst
# -*- coding: utf-8 -*-
"""This module corresponds to the spec2d directory in idlspec2d.
"""
from warnings import warn
import numpy as np
from scipy.special import erf
from astropy import log
from astropy.io import ascii
from astropy.utils.data import get_pkg_data_filename
from . import Pydlspec2dException, Pydlspec2dUserWarning
from .. import smooth
from ..pydlutils.bspline import iterfit
from ..pydlutils.image import djs_maskinterp
from ..pydlutils.math import djs_median
from ..pydlutils.sdss import sdss_flagval
from ..pydlutils.trace import traceset2xy, xy2traceset
from ..goddard.astro import vactoair


def aesthetics(flux, invvar, method='traditional'):
    """Add nice values to a spectrum where it is masked.

    Parameters
    ----------
    flux : :class:`numpy.ndarray`
        The spectrum to clean up.
    invvar : :class:`numpy.ndarray`
        Inverse variance of the spectrum.
    method : { 'traditional', 'noconst', 'mean', 'damp', 'nothing' }, optional
        Apply this method to clean up the spectrum.  Default is 'traditional'.

    Returns
    -------
    :class:`numpy.ndarray`
        A cleaned-up spectrum.
    """
    badpts = invvar == 0
    if badpts.any():
        if method == 'traditional':
            newflux = djs_maskinterp(flux, invvar == 0, const=True)
        elif method == 'noconst':
            newflux = djs_maskinterp(flux, invvar == 0)
        elif method == 'mean':
            newflux = flux.copy()
            goodpts = invvar > 0
            newflux[~goodpts] = newflux[goodpts].mean()
        elif method == 'damp':
            damp_len = 250  # damping length in pixels
            goodpts = invvar.nonzero()[0]
            nflux = flux.size
            mingood = goodpts.min()
            maxgood = goodpts.max()
            newflux = djs_maskinterp(flux, invvar == 0, const=True)
            pixels = np.arange(nflux, dtype='f')
            if mingood > 0:
                damp1 = float(min(mingood, damp_len))
                newflux *= 0.5*(1.0+erf((pixels-mingood)/damp1))
            if maxgood < (nflux - 1):
                damp2 = float(min(maxgood, damp_len))
                newflux *= 0.5*(1.0+erf((maxgood-pixels)/damp2))
        elif method == 'nothing':
            newflux = flux.copy()
        else:
            raise Pydlspec2dException("Unknown method: {0}".format(method))
        return newflux
    else:
        return flux


def combine1fiber(inloglam, objflux, newloglam, objivar=None, verbose=False,
                  **kwargs):
    """Combine several spectra of the same object, or resample a single spectrum.

    Parameters
    ----------
    inloglam : :class:`numpy.ndarray`
        Vector of log wavelength.
    objflux : :class:`numpy.ndarray`
        Input flux.
    newloglam : :class:`numpy.ndarray`
        Output wavelength pixels, vector of log wavelength.
    objivar : :class:`numpy.ndarray`, optional
        Inverse variance of the flux.
    verbose : :class:`bool`, optional
        If ``True``, set log level to DEBUG.

    Returns
    -------
    :class:`tuple` of :class:`numpy.ndarray`
        The resulting flux and inverse variance.

    Raises
    ------
    :exc:`ValueError`
        If input dimensions don't match.
    """
    pass


def filter_thru(flux, waveimg=None, wset=None, mask=None,
                filter_prefix='sdss_jun2001', toair=False):
    """Compute throughput in SDSS filters.

    Parameters
    ----------
    flux : array-like
        Spectral flux.
    waveimg : array-like, optional
        Full wavelength solution, with the same shape as `flux`.
    wset : :class:`~pydl.pydlutils.trace.TraceSet`, optional
        A trace set containing the wavelength solution.  Must be specified
        if `waveimg` is not specified.
    mask : array-like, optional
        Interpolate over pixels where `mask` is non-zero.
    filter_prefix : :class:`str`, optional
        Specifies a set of filter curves.
    toair : :class:`bool`, optional
        If ``True``, convert the wavelengths to air from vacuum before computing.

    Returns
    -------
    array-like
        Integrated flux in the filter bands.

    Raises
    ------
    :exc:`ValueError`
        If neither `waveimg` nor `wset` are set.
    """
    nTrace, nx = flux.shape
    if filter_prefix != 'sdss_jun2001':
        raise ValueError("Filters other than {0} are not available!".format('sdss_jun2001'))
    ffiles = [_get_pkg_filename_compat('data/filters/{0}_{1}_atm.dat'.format(filter_prefix, f),
                                       package='pydl.pydlutils') for f in 'ugriz']
    if waveimg is None and wset is None:
        raise ValueError("Either waveimg or wset must be specified!")
    if waveimg is None:
        pixnorm, logwave = traceset2xy(wset)
        waveimg = 10**logwave
    if toair:
        newwaveimg = vactoair(waveimg)
    else:
        newwaveimg = waveimg
    logwave = np.log10(newwaveimg)
    diffx = np.outer(np.ones((nTrace,), dtype=flux.dtype), np.arange(nx-1, dtype=flux.dtype))
    diffy = logwave[:, 1:] - logwave[:, 0:nx-1]
    diffset = xy2traceset(diffx, diffy, ncoeff=4, xmin=0, xmax=nx-1)
    pixnorm, logdiff = traceset2xy(diffset)
    logdiff = np.absolute(logdiff)
    if mask is not None:
        flux_interp = djs_maskinterp(flux, mask, axis=0)
    res = np.zeros((nTrace, len(ffiles)), dtype=flux.dtype)
    for i, f in enumerate(ffiles):
        filter_data = ascii.read(f, comment='#.*', names=('lam', 'respt',
                                 'resbig', 'resnoa', 'xatm'))
        filtimg = logdiff * np.interp(newwaveimg.flatten(),
                                      filter_data['lam'].data,
                                      filter_data['respt'].data).reshape(logdiff.shape)
        if mask is not None:
            res[:, i] = (flux_interp * filtimg).sum(1)
        else:
            res[:, i] = (flux * filtimg).sum(1)
        sumfilt = filtimg.sum(1)
        res[:, i] = res[:, i] / (sumfilt + (sumfilt <= 0).astype(sumfilt.dtype))
    return res


def _get_pkg_filename_compat(filename, package):
    """Astropy 1.0.x/LTS does not accept the 'package' argument.
    """
    try:
        f = get_pkg_data_filename(filename, package=package)
    except TypeError:
        from pkg_resources import resource_filename
        f = resource_filename(package, filename)
    return f
