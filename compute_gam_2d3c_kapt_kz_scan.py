#%% Import modules
import gc
import os
import numpy as np
import cupy as cp
import h5py
from modules.gamma_2d3c import eigvals_by_growth_rate

#%% Define Functions

def init_kspace_grid(Nx,Ny,Lx,Ly):
    dkx=2*np.pi/Lx
    dky=2*np.pi/Ly
    kxl=np.r_[np.arange(0,Nx//2),np.arange(-Nx//2,0)]*dkx
    kyl=np.r_[np.arange(0,Ny//2+1)]*dky
    kx,ky=np.meshgrid(kxl,kyl,indexing='ij')
    return kx,ky

def init_linmats(pars,kx,ky):    
    # Initializing the linear matrices
    kapn,kapt,kapb,Gamma,tau,kz,H,nu,chi = [
        cp.asarray(pars[l], dtype=cp.float32) for l in ['kapn','kapt','kapb','Gamma','tau','kz','H','nu','chi']
    ]
    kx = cp.asarray(kx)
    ky = cp.asarray(ky)
    kz = cp.ones_like(kx) * kz
    kpsq = kx**2 + ky**2
    kpsq = cp.where(kpsq == 0, 1e-10, kpsq)
        
    sigk = cp.abs(ky)>0
    Lk=tau*sigk+kpsq
    Ck=nu*kpsq**3+H*sigk*kpsq**(-2)
    CHP=(Gamma-1)*chi*sigk*cp.abs(kz)
    lm=cp.zeros(kx.shape+(3,3),dtype=cp.complex64)
    lm[:,:,0,0]=-Gamma*kapb*ky-1j*CHP-1j*Ck
    lm[:,:,0,1]=Gamma*kz
    lm[:,:,0,2]=(kapn+kapt)*ky-Gamma*(kapn+kapt)*ky*kpsq+1j*CHP*tau
    lm[:,:,1,0]=kz
    lm[:,:,1,1]=-1j*Ck
    lm[:,:,1,2]=kz
    lm[:,:,2,0]=-kapb*ky/Lk
    lm[:,:,2,1]=kz/Lk
    lm[:,:,2,2]=(kapn*ky-(kapn+kapt)*ky*kpsq-kapb*ky)/Lk-1j*Ck

    return lm

def linfreq(pars, kx, ky):
    lm = init_linmats(pars, kx, ky)
    return eigvals_by_growth_rate(lm)

#%% Initialize

Npx,Npy=1024,1024
Nx,Ny=2*int(Npx/3),2*int(Npy/3)
Lx,Ly=64*np.pi,64*np.pi
kx,ky=init_kspace_grid(Nx,Ny,Lx,Ly)
kapb=0.02 #2*rho_i/L_B
kapn=0.2 #rho_i/L_n
Gamma=5/3
tau=1.
H=0*1e-5
nu=0*1e-6
chi=0*0.1
base_pars={'kapb':kapb,
    'kapn':kapn,
    'Gamma':Gamma,
    'tau':tau,#Ti/Te
    'chi':chi,
    'H':H,
    'nu':nu}

kapt_vals=np.round(np.arange(0.,4.0+0.1,0.1), 2)
kz_vals=np.round(np.arange(0.,0.5+0.005,0.005), 3)

n_kapt=len(kapt_vals)
n_kz=len(kz_vals)
n_ky=ky.shape[1]

datadir='data_linear/'
os.makedirs(datadir, exist_ok=True)

#%% Compute

# Create datasets
with h5py.File(datadir + 'gammax_vals_kapt_kz_scan_itg2d3c.h5', 'w') as fl:
    shape = (n_kapt, n_kz)
    fl.create_dataset('gammax_vals', shape, dtype=np.float64)
    fl.create_dataset('Dturb_vals', shape, dtype=np.float64)
    fl.create_dataset('Dturbky', (n_kapt, n_kz, n_ky), dtype=np.float64)
    fl.create_dataset('kapt_vals', data=kapt_vals, dtype=np.float64)
    fl.create_dataset('kz_vals', data=kz_vals, dtype=np.float64)
    fl.create_dataset('ky_vals', data=ky[0, :], dtype=np.float64)
    for name, value in {
        'kapb': kapb,
        'kapn': kapn,
        'Gamma': Gamma,
        'tau': tau,
        'H': H,
        'nu': nu,
        'chi': chi,
    }.items():
        fl.create_dataset(name, data=value, dtype=np.float64)

kpsq = kx**2 + ky**2
nonzero_k = kpsq > 0
    
for i in range(len(kapt_vals)):
    base_pars['kapt']=kapt_vals[i] #rho_i/L_T
    for j in range(len(kz_vals)):
        base_pars['kz']=kz_vals[j]
        print(f'Computing for kapt={kapt_vals[i]}, kz={kz_vals[j]}')

        # Compute om
        om=linfreq(base_pars,kx,ky)
        gam=om.imag[:,:,0]
        Dturb_field=np.full_like(gam, -np.inf)
        np.divide(gam, kpsq, out=Dturb_field, where=nonzero_k)

        # Store growth-rate and turbulent-diffusivity reductions
        with h5py.File(datadir + 'gammax_vals_kapt_kz_scan_itg2d3c.h5', 'a', libver='latest') as fl:
            # fl.swmr_mode = True
            fl['gammax_vals'][i, j] = np.max(gam)
            fl['Dturb_vals'][i, j] = np.max(Dturb_field)
            fl['Dturbky'][i, j, :] = np.max(Dturb_field, axis=0)
            fl.flush()
        gc.collect()