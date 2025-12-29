/*
 * include/poisson_init.cuh
 */

#pragma once

#include "grid3d.cuh"
#include "idx3d.cuh"
#include "poisson_system.cuh"

#include <cuda_runtime.h>

// Runs once to fill the linear system arrays
template <typename Real>
__global__ void initPoissonSystemKernel(PoissonSystemDevice<Real> sys, int ni,
                                        int nj, int nk, Real cx, Real cy,
                                        Real cz, Real p_west, int id_mid,
                                        Real source_strength) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.z * blockDim.z + threadIdx.z;

  if (i >= ni || j >= nj || k >= nk)
    return;

  int id = idx3D(i, j, k, ni, nj, nk);

  // Starting default coefficients
  Real aw = cx;
  Real ae = cx;
  Real as_ = cy;
  Real an = cy;
  Real al = cz;
  Real ah = cz;
  Real su = Real(0);
  Real phi = Real(0);

  // Neumann BC: kill flux by zeroing those coefficients
  if (i == 0)
    aw = Real(0);
  if (i == ni - 1)
    ae = Real(0);
  if (j == 0)
    as_ = Real(0);
  if (j == nj - 1)
    an = Real(0);
  if (k == 0)
    al = Real(0);
  if (k == nk - 1)
    ah = Real(0);

  // Dirichlet BC: at west boundary i = 0, p = p_west
  if (i == 0) {
    Real aw_orig = cx;      // original west coefficient
    su += aw_orig * p_west; // add boundary value
    aw = Real(0);           // no west flux

    sys.ap[id] = aw_orig + ae + as_ + an + al + ah;
    phi = p_west; // initial guess at boundary
  } else {
    sys.ap[id] = aw + ae + as_ + an + al + ah;
  }

  // Initialize system
  sys.aw[id] = aw;
  sys.ae[id] = ae;
  sys.as_[id] = as_;
  sys.an[id] = an;
  sys.al[id] = al;
  sys.ah[id] = ah;
  sys.su[id] = su;
  sys.phi[id] = phi;

  // Point source in the middle: add to su
  if (id == id_mid) {
    sys.su[id] += source_strength;
  }
}

// Set up constants: coeffs, BCs and source strength, launch init kernel
template <typename Real>
void initPoissonSystemDevice(const Grid3DDevice<Real> &g,
                             PoissonSystemDevice<Real> &sys) {
  int ni = g.ni;
  int nj = g.nj;
  int nk = g.nk;

  Real dx = static_cast<Real>(g.dx);
  Real dy = static_cast<Real>(g.dy);
  Real dz = static_cast<Real>(g.dz);

  // Coefficients from finite volume discretization
  Real cx = dy * dz / dx;
  Real cy = dx * dz / dy;
  Real cz = dx * dy / dz;

  // Dirichlet value at west boundary
  Real p_west = Real(2.0);

  // Middle cell index (for point source location)
  int ni2 = ni / 2;
  int nj2 = nj / 2;
  int nk2 = nk / 2;

  int id_mid = idx3D(ni2, nj2, nk2, ni, nj, nk);

  // Point source strength
  Real source_strength = Real(100.0) * dx * dy * dz;

  dim3 block(8, 8, 8);
  dim3 gridDim((ni + block.x - 1) / block.x, (nj + block.y - 1) / block.y,
               (nk + block.z - 1) / block.z);

  initPoissonSystemKernel<<<gridDim, block>>>(sys, ni, nj, nk, cx, cy, cz,
                                              p_west, id_mid, source_strength);
}

// MPI-local initialization with ghost layers in i-direction.
// The local domain has size ni_local and is offset by i_start in the global domain.
template <typename Real>
__global__ void initPoissonSystemKernelMPI(PoissonSystemDevice<Real> sys,
                                           int ni_local, int nj, int nk,
                                           int ni_global, int i_start, Real cx,
                                           Real cy, Real cz, Real p_west,
                                           int i_mid, int j_mid, int k_mid,
                                           Real source_strength) {
  int i_local = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.z * blockDim.z + threadIdx.z;

  if (i_local >= ni_local || j >= nj || k >= nk)
    return;

  int i_global = i_start + i_local;
  int ni_alloc = ni_local + 2;
  int id = idx3D(i_local + 1, j, k, ni_alloc, nj, nk);

  Real aw = cx;
  Real ae = cx;
  Real as_ = cy;
  Real an = cy;
  Real al = cz;
  Real ah = cz;
  Real su = Real(0);
  Real phi = Real(0);

  // Neumann BCs on global boundaries
  if (i_global == 0)
    aw = Real(0);
  if (i_global == ni_global - 1)
    ae = Real(0);
  if (j == 0)
    as_ = Real(0);
  if (j == nj - 1)
    an = Real(0);
  if (k == 0)
    al = Real(0);
  if (k == nk - 1)
    ah = Real(0);

  // Dirichlet BC on west boundary: i_global = 0
  if (i_global == 0) {
    Real aw_orig = cx;
    su += aw_orig * p_west;
    aw = Real(0);
    sys.ap[id] = aw_orig + ae + as_ + an + al + ah;
    phi = p_west;
  } else {
    sys.ap[id] = aw + ae + as_ + an + al + ah;
  }

  sys.aw[id] = aw;
  sys.ae[id] = ae;
  sys.as_[id] = as_;
  sys.an[id] = an;
  sys.al[id] = al;
  sys.ah[id] = ah;
  sys.su[id] = su;
  sys.phi[id] = phi;

  if (i_global == i_mid && j == j_mid && k == k_mid) {
    sys.su[id] += source_strength;
  }
}

// Initialize local system with global offsets (for MPI domain decomposition).
template <typename Real>
void initPoissonSystemDeviceMPI(const Grid3DDevice<Real> &g, int i_start,
                                int ni_local, PoissonSystemDevice<Real> &sys) {
  int ni_global = g.ni;
  int nj = g.nj;
  int nk = g.nk;

  Real dx = static_cast<Real>(g.dx);
  Real dy = static_cast<Real>(g.dy);
  Real dz = static_cast<Real>(g.dz);

  Real cx = dy * dz / dx;
  Real cy = dx * dz / dy;
  Real cz = dx * dy / dz;

  Real p_west = Real(2.0);

  int i_mid = ni_global / 2;
  int j_mid = nj / 2;
  int k_mid = nk / 2;

  Real source_strength = Real(100.0) * dx * dy * dz;

  dim3 block(8, 8, 8);
  dim3 gridDim((ni_local + block.x - 1) / block.x,
               (nj + block.y - 1) / block.y,
               (nk + block.z - 1) / block.z);

  initPoissonSystemKernelMPI<<<gridDim, block>>>(
      sys, ni_local, nj, nk, ni_global, i_start, cx, cy, cz, p_west, i_mid,
      j_mid, k_mid, source_strength);
}
