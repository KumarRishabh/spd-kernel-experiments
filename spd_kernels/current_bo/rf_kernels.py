"""Frozen-proposal RF kernels on the real SPD symmetric space.

This uses the published shifted-Laplacian GOE proposal and corrects the
lower-factor QR convention found in the installed GeometricKernels code.
Rejection is Rao--Blackwellized into smooth nonnegative weights. Row
normalization is the normalize=True consistent finite ratio approximation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np
from scipy.special import gammaincinv


@dataclass(frozen=True,eq=False,repr=False)
class FeatureBank:
    phases: np.ndarray
    goe_eigenvalues: np.ndarray
    uniforms: np.ndarray
    rho: np.ndarray


def prepare_bank(dimension,count=2048,seed=431):
    from geometric_kernels.spaces import SymmetricPositiveDefiniteMatrices
    streams=[np.random.RandomState(int(s.generate_state(1)[0])) for s in np.random.SeedSequence(seed).spawn(3)]
    _,phases=SymmetricPositiveDefiniteMatrices(dimension).random_phases(streams[0],count)
    raw=streams[1].normal(size=(count,dimension,dimension))
    goe=np.linalg.eigvalsh((raw+raw.swapaxes(-1,-2))/2)
    uniforms=streams[2].uniform(size=count)
    while np.any(uniforms == 0):
        zero = uniforms == 0
        uniforms[zero] = streams[2].uniform(size=int(np.sum(zero)))
    rho=np.arange(1,dimension+1)-(dimension+1)/2
    arrays=[np.asarray(phases),goe,uniforms,rho]
    for array in arrays:
        array.setflags(write=False)
    return FeatureBank(*arrays)


def spectrum(bank,parameters):
    return _spectrum(bank,parameters['nu'],float(parameters['ell']))


@lru_cache(maxsize=64)
def _nu_scale(bank,nu):
    if nu is None:
        return np.ones(len(bank.uniforms)), np.zeros(len(bank.uniforms))
    gamma=gammaincinv(nu,bank.uniforms)
    step=1e-4
    logplus=np.log(gammaincinv(nu*np.exp(step),bank.uniforms))
    logminus=np.log(gammaincinv(nu*np.exp(-step),bank.uniforms))
    return np.sqrt(nu/gamma),.5*(1-(logplus-logminus)/(2*step))


@lru_cache(maxsize=64)
def _spectrum(bank,nu,ell):
    multiplier,_=_nu_scale(bank,nu)
    lam=bank.goe_eigenvalues*multiplier[:,None]/ell
    logweights=np.zeros(len(lam))
    slope=np.zeros_like(lam)
    for i in range(lam.shape[1]):
        for j in range(i+1,lam.shape[1]):
            delta=lam[:,i]-lam[:,j]
            logweights+=np.log(np.tanh(np.pi*np.abs(delta)))
            z=2*np.pi*delta
            partial=np.zeros_like(z)
            mask=np.abs(z)<600
            partial[mask]=2*np.pi/np.sinh(z[mask])
            slope[:, i] += partial
            slope[:, j] -= partial
    # A common global weight scale cancels in normalized feature vectors.
    rootweights=np.exp((logweights-logweights.max())/2)
    return lam,rootweights,slope


def point_geometry(points,bank):
    points=np.asarray(points,float)
    transformed=bank.phases[None].swapaxes(-1,-2)@points[:,None]@bank.phases[None]
    factors=np.linalg.cholesky((transformed+transformed.swapaxes(-1,-2))/2)
    return np.log(np.diagonal(factors,axis1=-2,axis2=-1)),factors


def inverse_upper(factors):
    inverse=np.zeros_like(factors)
    for i in range(factors.shape[-1]-1,-1,-1):
        inverse[:,i,i]=1/factors[:,i,i]
        for j in range(i+1,factors.shape[-1]):
            inverse[:,i,j]=-np.sum(factors[:,i,i+1:j+1]*inverse[:,i+1:j+1,j],axis=1)/factors[:,i,i]
    return inverse


def log_geometry(points, bank):
    """Use the upper Cholesky representative of an SPD matrix X.

    The QR factor for gH depends on g.T@g. Taking g=chol(X).T therefore
    yields the same log diagonal as chol(H.T@X@H).
    """
    return point_geometry(points, bank)[0]


def features(h,bank,parameters,parameter_gradient=False):
    lam,weights,weight_slope=spectrum(bank,parameters)
    waves=np.exp(np.einsum('nmd,md->nm',h,bank.rho[None]+1j*lam))
    complex_features=waves*weights
    raw=np.concatenate([complex_features.real,complex_features.imag],axis=-1)
    norm=np.linalg.norm(raw,axis=-1,keepdims=True)
    value=raw/norm
    if not parameter_gradient:
        return value
    spectral_derivatives=dict(ell=-lam)
    if parameters['nu'] is not None:
        _,slope=_nu_scale(bank,parameters['nu'])
        spectral_derivatives['nu']=lam*slope[:,None]
    partials={}
    for name,ds in spectral_derivatives.items():
        dlogweights=.5*np.sum(weight_slope*ds,axis=-1)
        derivative_complex=complex_features*(dlogweights[None]+1j*np.einsum('nmd,md->nm',h,ds))
        derivative_raw=np.concatenate([derivative_complex.real,derivative_complex.imag],axis=-1)
        partials[name]=(derivative_raw-value*np.sum(value*derivative_raw,axis=-1,keepdims=True))/norm
    return value,partials


def prepare_geometry(points,method,bank):
    points=np.asarray(points,float)
    return RFGeometry(method,points,bank,log_geometry(points,bank))


@dataclass(eq=False,repr=False)
class RFGeometry:
    method: str
    points: np.ndarray
    bank: FeatureBank
    logs: np.ndarray
    _cache: dict = field(default_factory=dict,init=False)
    _point_cache: tuple | None = field(default=None,init=False)
    _raw_features: dict = field(default_factory=dict,init=False)

    @property
    def dimension(self):
        return self.points.shape[-1]

    def _features(self,parameters,derivatives=False):
        key=parameters['nu'],float(parameters['ell']),derivatives
        if key not in self._cache:
            if len(self._cache) > 8:
                self._cache.clear()
            self._cache[key]=features(self.logs,self.bank,parameters,derivatives)
        return self._cache[key]

    def gram(self,parameters,derivatives=False):
        if not derivatives:
            phi=self._features(parameters)
            with np.errstate(all='ignore'):
                value = phi @ phi.T
            if not np.isfinite(value).all():
                raise FloatingPointError('Nonfinite RF Gram')
            return value
        phi,feature_derivatives=self._features(parameters,True)
        with np.errstate(all='ignore'):
            partials={name:partial@phi.T+phi@partial.T for name,partial in feature_derivatives.items()}
        with np.errstate(all='ignore'):
            value = phi @ phi.T
        if not np.isfinite(value).all() or any(not np.isfinite(x).all() for x in partials.values()):
            raise FloatingPointError('Nonfinite RF covariance derivative')
        return value,partials

    def cross(self,point,parameters,gradient=False):
        train=self._features(parameters)
        point = np.asarray(point, float)
        pointkey = point.tobytes()
        key=parameters['nu'],float(parameters['ell']),pointkey
        if not gradient and key in self._raw_features:
            with np.errstate(all='ignore'):
                return train @ self._raw_features[key]
        if self._point_cache is None or self._point_cache[0]!=pointkey:
            h,factors=point_geometry(point[None],self.bank)
            self._point_cache=pointkey,h,factors
        _,h,factors=self._point_cache
        if not gradient:
            phi=features(h,self.bank,parameters)[0]
            with np.errstate(all='ignore'):
                value = train @ phi
            if not np.isfinite(value).all():
                raise FloatingPointError('Nonfinite RF cross covariance')
            return value
        lam,weights,_=spectrum(self.bank,parameters)
        waves=np.exp(np.einsum('md,md->m',h[0],self.bank.rho[None]+1j*lam))*weights
        raw = np.r_[waves.real, waves.imag]
        norm = np.linalg.norm(raw)
        phi = raw / norm
        v=self.bank.phases@inverse_upper(factors[0].swapaxes(-1,-2))
        log_derivative=.5*(v*(self.bank.rho[None]+1j*lam)[:,None])@v.swapaxes(-1,-2)
        derivative_complex=waves[:,None,None]*log_derivative
        draw=np.concatenate([derivative_complex.real,derivative_complex.imag],axis=0)
        dphi=(draw-phi[:,None,None]*np.einsum('f,fij->ij',phi,draw)[None])/norm
        with np.errstate(all='ignore'):
            value = train @ phi
        derivative=np.einsum('nf,fij->nij',train,dphi,optimize=True)
        if not np.isfinite(value).all() or not np.isfinite(derivative).all():
            raise FloatingPointError('Nonfinite RF candidate derivative')
        return value,derivative

    def prime_raw_candidates(self,points,parameters,block=16):
        """Batch feature geometry without changing the solver's raw points."""
        self._raw_features.clear()
        for start in range(0,len(points),block):
            subset=points[start:start+block]
            phi=features(log_geometry(subset,self.bank),self.bank,parameters)
            for point,value in zip(subset,phi):
                self._raw_features[parameters['nu'],float(parameters['ell']),point.tobytes()]=value
