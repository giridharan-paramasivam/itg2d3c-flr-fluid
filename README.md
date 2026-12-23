# itg2d3c-flr-fluid

Pseudospectral solver for 2D3C fluid ITG with FLR nonlinearities.

Initialize the submodules with:

```bash
git submodule update --init --recursive
```

The code requires a CUDA-capable GPU and CuPy with `cupy.linalg.eigvals` support. The growth-rate calculation uses CuPy on the GPU.

The [`requirements.txt`](requirements.txt) file contains the Python dependencies. The versions may need to be adjusted for different environments. Install them with:

```bash
python -m pip install -r requirements.txt
```

Run the simulations with:

```bash
python itg2d3c_hyper.py
python itg2d3c_ST_hyper.py
```

[`itg2d3c_hyper.py`](itg2d3c_hyper.py) solves the potential-vorticity-conserving 2D3C fluid ITG system with hyperviscosity (retaining the FLR terms in both the potential and pressure equations) using a CuPy implementation of the [ETDRK4 scheme](https://doi.org/10.1137/S1064827502410633).

[`itg2d3c_ST_hyper.py`](itg2d3c_ST_hyper.py) solves the variant without the FLR terms in the pressure equation for comparison, using the same ETDRK4 scheme.

## Parameters

Simulation parameters are saved in the `params` group while `kx`, `ky`, `t0`, and `t1` are saved in the `data` group.

`Npx`, `Npy` are the padded resolutions.

`Lx`, `Ly` are the box sizes normalized by the ion gyroradius.

`kapn` and `kapt` are the inverse density and temperature gradient length scales normalized by the ion gyroradius.

`kapb` is twice the magnetic field gradient length scale normalized by the ion gyroradius. Twice because it also includes the curvature, which equals the grad-B term in the electrostatic limit.

`Gamma` is the specific heat ratio.

`tau` is the ion-to-electron temperature ratio.

`kz` is the constant parallel wavenumber used to couple the parallel ion velocity to the pressure and electrostatic potential equations.

`n_hyper` is the hyperviscosity order. Thus, `n_hyper=3` corresponds to $\nabla^6$.

`kx` and `ky` are the radial and poloidal (binormal) wavenumbers in the $k_y \geq 0$ domain, excluding $(k_x, k_y) = (0, 0)$. These are generated using the [`mlsarray`](mlsarray) submodule.

`nu` is the hyperviscosity coefficient used for all three fields.

`H` is the hypoviscosity coefficient (set to `0` by default).

`chi` is the Hammett–Perkins Landau damping closure coefficient (set to `0` by default).

`gammax` is the maximum linear growth rate of the system. It is computed using the `gam_max` function in [`modules/gamma_2d3c.py`](modules/gamma_2d3c.py#L55), which uses CuPy to calculate the growth rates of the linearized system.

`dtstep` is the initial time step for the solver.

`dtshowcb` is the callback interval for the function that prints the progress of the solver.

`dtsavecb` is the callback interval for saving the radial zonal profiles and fluxes; full Fourier fields are saved at `10 * dtsavecb`.

`t0` is the initial time and `t1` is the time up to which the simulation is executed.

`wecontinue`, when set to `True`, resumes a simulation from `last/` if `fname` already exists.

`fname` is the path to the HDF5 output file under `data/{Npx}/`, which by default encodes `Lx/pi`, `kapt`, `kz`, and `nu`.

## Output

The `data` group stores `kx`, `ky`, `t0`, and `t1`. The `params` group stores the simulation parameters. The diagnostic groups store time series of:

- `fields`: `Omk`, `Vk`, `Pk`, and `t`
- `zonal`: `vbar`, `Ombar`, `Vbar`, `Pbar`, and `t`
- `fluxes`: `Q`, `Qbox`, `Rphi`, `Rd`, `Rz`, and `t`

The `last` group stores the latest solver state (`zk`, `t`, `dt`, and `tnexts`) for restarting.
