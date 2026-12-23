#%% Import libraries

import os
import numpy as np
import cupy as cp
import h5py as h5
from modules.mlsarray import slicelist,init_kgrid
from modules.mlsarray import irft2 as original_irft2, rft2 as original_rft2, irft as original_irft, rft as original_rft
from modules.gamma_2d3c import gam_max   
from modules.gsol import gsol
from modules.gsol import callbacks
from modules.h5tools import save_data
from functools import partial
from modules.basics import format_exp, round_to_nsig, ceil_to_nsig
from time import time

#%% Parameters

Npx,Npy=1024,1024
Lx,Ly=64*np.pi,64*np.pi
kapt=2.0
kapn=0.2
kapb=0.02
Gamma=5.0/3.0
tau=1.0
kz=0.06
n_hyper=3

Nx,Ny=2*(Npx//3),2*(Npy//3)
sl=slicelist(Nx,Ny)
slbar=np.s_[int(Ny/2)-1:int(Ny/2)*int(Nx/2)-1:int(Ny/2)]
kx,ky=init_kgrid(sl,Lx,Ly)
kpsq=kx**2+ky**2
Nk=kx.size
dk=float(ky[0])
sigk=cp.sign(ky)
Lk=sigk+kpsq

nu=1e-1
H=0*4e-5 #1e-5,4e-5
chi=0*np.sqrt(8/np.pi)

dtshow=1.0
gammax=gam_max(kx,ky,kapn,kapt,kapb,Gamma,tau,kz,H,nu,chi,n_hyper)
dtstep,dtsavecb=round_to_nsig((512/Npx)*0.002/gammax,1),round_to_nsig(0.02/gammax,1)
t0,t1=0.0,round(500/gammax,0)
wecontinue=True

output_dir = f"data/{Npx}/"
os.makedirs(output_dir, exist_ok=True)
fname = output_dir + f'out_2d3c_hyper_L_{Lx / np.pi:g}_kapt_{str(kapt).replace(".", "_")}_kz_{str(kz).replace(".", "_")}_nu_{format_exp(nu)}.h5'
if not os.path.exists(fname):
    wecontinue=False

#%% Functions

irft2 = partial(original_irft2,Npx=Npx,Npy=Npy,sl=sl)
rft2 = partial(original_rft2,sl=sl)
irft = partial(original_irft,Npx=Npx,sl=sl)
rft = partial(original_rft,sl=sl)

def init_fields(kx,ky,w=10.0,A=1e-6):
    Phik=A*cp.exp(-kx**2/2/w**2-ky**2/2/w**2)*cp.exp(1j*2*np.pi*cp.random.rand(kx.size).reshape(kx.shape))
    Pk=A*cp.exp(-kx**2/2/w**2-ky**2/2/w**2)*cp.exp(1j*2*np.pi*cp.random.rand(kx.size).reshape(kx.shape))
    Vk=A*cp.exp(-kx**2/2/w**2-ky**2/2/w**2)*cp.exp(1j*2*np.pi*cp.random.rand(kx.size).reshape(kx.shape))
    
    Pk[slbar]=0
    Vk[slbar]=0
    Phik[slbar]=0   
    zk = cp.vstack((Pk, Vk, Phik))
    return zk

def fsavecb(t,y,flag):
    Pk = y[0,:]
    Vk = y[1,:]
    Phik = y[2,:]
    Omk = -kpsq*Phik
    vy = irft2(1j*kx*Phik) 
    P = irft2(Pk)
    V = irft2(Vk)
    Om = irft2(Omk)
    if flag=='fields':
        save_data(fl,'fields',ext_flag=True,Omk=Omk.get(),Vk=Vk.get(),Pk=Pk.get(),t=t)
    elif flag=='zonal':
        vbar = cp.mean(vy,1)
        Pbar = cp.mean(P,1)
        Vbar = cp.mean(V,1)
        Ombar = cp.mean(Om,1)
        save_data(fl,'zonal',ext_flag=True,vbar=vbar.get(),Ombar=Ombar.get(),Vbar=Vbar.get(),Pbar=Pbar.get(),t=t)
    elif flag=='fluxes':
        vx = irft2(-1j*ky*Phik) #ExB flow: x comp
        wx = irft2(-1j*ky*Pk) #diamagnetic flow: x comp
        Q = cp.mean(P*vx,1)
        Qbox = cp.mean(Q)
        Rphi = cp.mean(vy*vx,1)
        Rd = cp.mean(vy*wx,1)
        Rz = cp.mean(V*vx,1)
        save_data(fl,'fluxes',ext_flag=True,Q=Q.get(),Qbox=Qbox.get(),Rphi=Rphi.get(),Rd=Rd.get(),Rz=Rz.get(),t=t)
    save_data(fl,'last',ext_flag=False,zk=y.get(),t=t,dt=r.hlast,tnexts=r.cbs.tnexts)

def fshowcb(t,y):
    Pk = y[0,:]
    Vk = y[1,:]
    Phik = y[2,:]
    vx = irft2(-1j*ky*Phik)
    P = irft2(Pk)
    Qbox = cp.mean(P*vx)
    Ktot = np.sum(kpsq*np.abs(Phik)**2)
    Kbar = np.sum((kx[slbar]*np.abs(Phik[slbar]))**2)
    print('t=',round(t,3),', ',round_to_nsig(time()-ct, 3),' secs elapsed.', end=' ')
    print(f'Kbar/Ktot={Kbar/Ktot*100:.3g}%, Qbox={Qbox.get():.3g}')

lm=np.zeros(kx.shape+(3,3),dtype=complex)
CHP=(Gamma-1)*chi*sigk*cp.abs(kz)
Ck = nu*kpsq**n_hyper+sigk*H/kpsq**2

lm[:,0,0]=(Gamma*1j*ky*kapb-CHP-Ck).get()
lm[:,0,1]=(-Gamma*1j*sigk*kz).get()
lm[:,0,2]=(-(kapn+kapt)*1j*ky+Gamma*1j*ky*(kapn+kapt)*kpsq+CHP*tau).get()
lm[:,1,0]=(-1j*sigk*kz).get()
lm[:,1,1]=(-Ck).get()
lm[:,1,2]=(-1j*sigk*kz).get()
lm[:,2,0]=(kapb*1j*ky/Lk).get()
lm[:,2,1]=(-1j*sigk*kz/Lk).get()
lm[:,2,2]=((-kapn+(kapn+kapt)*kpsq)*1j*ky/Lk-Ck).get()

def rhs_nl(t,y):
    # y has shape (3, Nk) as complex128
    dzkdt = cp.zeros_like(y)
    Pk = y[0,:]  # Direct 2D row indexing
    Vk = y[1,:]
    Phik = y[2,:]
    dPkdt = dzkdt[0,:]
    dVkdt = dzkdt[1,:]
    dPhikdt = dzkdt[2,:]
    
    dxphi = irft2(1j*kx*Phik)
    dyphi = irft2(1j*ky*Phik)
    dxV = irft2(1j*kx*Vk)
    dyV = irft2(1j*ky*Vk)
    dxP = irft2(1j*kx*Pk)
    dyP = irft2(1j*ky*Pk)
    nOmg = irft2(Lk*Phik)

    nl_dia = kx**2*rft2(dxphi*dyP) - ky**2*rft2(dyphi*dxP) + kx*ky*rft2(dyphi*dyP - dxphi*dxP)
    dPkdt[:] += rft2(dyphi*dxP-dxphi*dyP)+Gamma*nl_dia
    dVkdt[:] += rft2(dyphi*dxV-dxphi*dyV)
    dPhikdt[:] += (1j*kx*rft2(dyphi*nOmg)-1j*ky*rft2(dxphi*nOmg)) / Lk
    dPhikdt[:] += nl_dia / Lk  

    return dzkdt

#%% Run the simulation    

print(f'nu={nu}, chi={chi:.3g}, kapn={kapn}, kapt={kapt}, kapb={kapb}')

if(wecontinue):
    fl=h5.File(fname,'r+',libver='latest')
    fl.swmr_mode = True
    zk = cp.array(fl['last/zk'][()])
    t0 = fl['last/t'][()]
    tnexts = fl['last/tnexts'][()]
    dtstep = fl['last/dt'][()]
else:
    fl = h5.File(fname,'w',libver='latest')
    fl.swmr_mode = True
    zk = init_fields(kx,ky)
    tnexts = None
    save_data(fl,'data',ext_flag=False,kx=kx.get(),ky=ky.get(),t0=t0,t1=t1)
    save_data(fl,'params',ext_flag=False,Npx=Npx,Npy=Npy,Lx=Lx,Ly=Ly,kapn=kapn,kapt=kapt,kapb=kapb,Gamma=Gamma,tau=tau,kz=kz,H=H,nu=nu,chi=chi,n_hyper=n_hyper,gammax=gammax)

ct=time()
fcbs=[fshowcb,partial(fsavecb,flag='fields'), partial(fsavecb,flag='zonal'), partial(fsavecb,flag='fluxes')]
dtcbs=[dtshow,10*dtsavecb,dtsavecb,dtsavecb]
cbs=callbacks(dtcbs,fcbs,tnexts)
r=gsol(rhs_nl, t0, zk, t1, lm, dtstep, callbacks=cbs, sv="etdrk4cp", maxstep=1.0, tol=1e-8)
r.run()
fl.close()
