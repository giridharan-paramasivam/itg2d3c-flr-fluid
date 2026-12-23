import numpy as np
import cupy as cp


def eigvals_by_growth_rate(matrix, batch_size=32768):
    """Return batched matrix eigenvalues sorted by descending imaginary part."""
    matrix = cp.asarray(matrix)
    flat_matrix = matrix.reshape(-1, matrix.shape[-2], matrix.shape[-1])
    eigenvalues = cp.empty(
        (flat_matrix.shape[0], flat_matrix.shape[-1]),
        dtype=matrix.dtype,
    )

    for start in range(0, flat_matrix.shape[0], batch_size):
        stop = min(start + batch_size, flat_matrix.shape[0])
        eigenvalues[start:stop] = cp.linalg.eigvals(flat_matrix[start:stop])

    eigenvalues = eigenvalues.reshape(matrix.shape[:-2] + (matrix.shape[-1],))
    order = cp.argsort(-eigenvalues.imag, axis=-1)
    sorted_eigenvalues = cp.take_along_axis(eigenvalues, order, axis=-1)
    return cp.asnumpy(sorted_eigenvalues)

def init_linmats(kx, ky, pars):
    # Initializing the linear matrices
    kapn, kapt, kapb, Gamma, tau, kz, H, nu, chi, n_hyper = [
        cp.asarray(pars[l], dtype=cp.float32)
        for l in ['kapn', 'kapt', 'kapb', 'Gamma', 'tau', 'kz', 'H', 'nu', 'chi', 'n_hyper']
    ]
    kx = cp.asarray(kx)
    ky = cp.asarray(ky)
    kpsq = kx**2 + ky**2
    kpsq = cp.where(kpsq == 0, 1e-10, kpsq)
        
    sigk = cp.abs(ky) > 0
    Lk = tau*sigk + kpsq
    Ck = nu*kpsq**n_hyper + H*sigk*kpsq**(-2)
    CHP = (Gamma - 1)*chi*sigk*cp.abs(kz)
    lm = cp.zeros(kx.shape + (3, 3), dtype=cp.complex64)
    lm[..., 0, 0] = -Gamma*kapb*ky - 1j*CHP - 1j*Ck
    lm[..., 0, 1] = Gamma*kz
    lm[..., 0, 2] = (kapn + kapt)*ky - Gamma*(kapn + kapt)*ky*kpsq + 1j*CHP*(tau + kpsq)
    lm[..., 1, 0] = kz
    lm[..., 1, 1] = -1j*Ck
    lm[..., 1, 2] = kz
    lm[..., 2, 0] = -kapb*ky/Lk
    lm[..., 2, 1] = kz/Lk
    lm[..., 2, 2] = (kapn*ky - (kapn + kapt)*ky*kpsq - kapb*ky)/Lk - 1j*Ck

    return lm

def linfreq(kx, ky, pars):
    lm = init_linmats(kx, ky, pars)
    return eigvals_by_growth_rate(lm)

def gam_max(kx, ky, kapn, kapt, kapb, Gamma, tau, kz, H, nu, chi,n_hyper=1):
    base_pars = {'kapn': kapn, 'kapt': kapt, 'kapb': kapb,
        'Gamma': Gamma, 'tau': tau, 'kz': kz, 'H': H, 'nu': nu, 'chi': chi, 'n_hyper': n_hyper}

    om = linfreq(kx, ky, base_pars)
    gam = om.imag[..., 0]
    return np.max(gam)

def ky_max(kx, ky, kapn, kapt, kapb, Gamma, tau, kz, H, nu, chi, n_hyper=1):
    base_pars = {'kapn': kapn, 'kapt': kapt, 'kapb': kapb,
        'Gamma': Gamma, 'tau': tau, 'kz': kz, 'H': H, 'nu': nu, 'chi': chi, 'n_hyper': n_hyper}

    if isinstance(ky, cp.ndarray):
        ky = ky.get()
    om = linfreq(kx, ky, base_pars)
    gam = om.imag[..., 0]
    index = np.unravel_index(np.argmax(gam), gam.shape)
    return np.asarray(ky)[index]

def perp_real_frequency(kx, ky, kapn, kapt, kapb, Gamma, tau, H, nu, chi, n_hyper=1):
    """Compute Re(lambda) from the linear matrix with k_parallel = 0."""
    perp_pars = {
        'kapn': kapn, 'kapt': kapt, 'kapb': kapb,
        'Gamma': Gamma, 'tau': tau, 'kz': 0.0, 'H': H, 'nu': nu, 'chi': chi, 'n_hyper': n_hyper
    }
    
    omega = linfreq(kx, ky, perp_pars)

    # linfreq sorts eigenvalues by decreasing growth rate.
    return omega[..., 0].real
