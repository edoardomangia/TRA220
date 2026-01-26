/*
 * poisson_solver.cuh
 */

#pragma once

#include "grid3d.cuh"
#include "poisson_init.cuh"
#include "poisson_system.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <mpi.h>
#include <type_traits>
#include <utility>

template <typename T>
constexpr const char *type_label() {
  if constexpr (std::is_same_v<T, __half>) {
    return "half";
  } else if constexpr (std::is_same_v<T, float>) {
    return "float";
  } else if constexpr (std::is_same_v<T, double>) {
    return "double";
  } else {
    return "unknown";
  }
}

// Actual updater of phis, run for nIter
template <typename Real>
__global__ void
PoissonKernel(const Real *__restrict__ phi_old, Real *__restrict__ phi_new,
              const Real *__restrict__ aw, const Real *__restrict__ ae,
              const Real *__restrict__ as_, const Real *__restrict__ an,
              const Real *__restrict__ al, const Real *__restrict__ ah,
              const Real *__restrict__ su, const Real *__restrict__ ap, int ni,
              int nj, int nk) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.z * blockDim.z + threadIdx.z;

  if (i >= ni || j >= nj || k >= nk)
    return;

  // Strides follow NumPy C-order flattening: k fastest, then j, then i.
  const int sx = nj * nk; // stride when moving in i-direction
  const int sy = nk;      // stride when moving in j-direction
  const int sz = 1;       // stride when moving in k-direction

  int idx = (i * nj + j) * nk + k;

  Real phiC = phi_old[idx];

  // Boundaries check
  Real phiE = (i + 1 < ni) ? phi_old[idx + sx] : phiC;
  Real phiW = (i - 1 >= 0) ? phi_old[idx - sx] : phiC;
  Real phiN = (j + 1 < nj) ? phi_old[idx + sy] : phiC;
  Real phiS = (j - 1 >= 0) ? phi_old[idx - sy] : phiC;
  Real phiH = (k + 1 < nk) ? phi_old[idx + sz] : phiC;
  Real phiL = (k - 1 >= 0) ? phi_old[idx - sz] : phiC;

  // Compute and update
  Real numerator = ae[idx] * phiE + aw[idx] * phiW + an[idx] * phiN +
                   as_[idx] * phiS + ah[idx] * phiH + al[idx] * phiL + su[idx];

  phi_new[idx] = numerator / ap[idx];
}

template <typename Real>
void iterPoissonSolver(const Grid3DDevice<Real> &g, Real *h_phi, int nIter) {
  const int ni = g.ni;
  const int nj = g.nj;
  const int nk = g.nk;

  const std::size_t N = static_cast<std::size_t>(ni) * nj * nk;
  const std::size_t bytes = N * sizeof(Real);

  // Allocate and initialize Poisson system
  PoissonSystemDevice<Real> sys;
  allocatePoissonSystemDevice<Real>(ni, nj, nk, sys);
  initPoissonSystemDevice<Real>(g, sys);

  // Set up phi buffers
  // sys.phi contains the initial guess from initPoissonSystemDevice
  Real *d_phi_old = sys.phi;
  Real *d_phi_new = nullptr;

  cudaMalloc(&d_phi_new, bytes);
  cudaMemcpy(d_phi_new, d_phi_old, bytes, cudaMemcpyDeviceToDevice);

  // Launch
  dim3 block(8, 8, 8);
  dim3 gridDim((ni + block.x - 1) / block.x, (nj + block.y - 1) / block.y,
               (nk + block.z - 1) / block.z);

  // Timing
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  // Iterations
  for (int it = 0; it < nIter; ++it) {
    PoissonKernel<Real><<<gridDim, block>>>(d_phi_old, d_phi_new, sys.aw,
                                            sys.ae, sys.as_, sys.an, sys.al,
                                            sys.ah, sys.su, sys.ap, ni, nj, nk);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      std::cerr << "PoissonKernel launch failed at iter " << it << ": "
                << cudaGetErrorString(err) << "\n";
      break;
    }
    std::swap(d_phi_old, d_phi_new);
  }

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  std::cout << "GPU Poisson solve: " << ms << " ms (" << ni << " " << nj
            << " " << nk << ") - (" << nIter << ") - (" << type_label<Real>()
            << ")\n";

  // back to host
  cudaMemcpy(h_phi, d_phi_old, bytes, cudaMemcpyDeviceToHost);

  // Clean
  cudaFree(d_phi_new);
  freePoissonSystemDevice<Real>(sys);
}

template <typename Real>
__global__ void
PoissonKernelLocal(const Real *__restrict__ phi_old, Real *__restrict__ phi_new,
                   const Real *__restrict__ aw, const Real *__restrict__ ae,
                   const Real *__restrict__ as_, const Real *__restrict__ an,
                   const Real *__restrict__ al, const Real *__restrict__ ah,
                   const Real *__restrict__ su, const Real *__restrict__ ap,
                   int ni_local, int nj, int nk) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int j = blockIdx.y * blockDim.y + threadIdx.y;
  int k = blockIdx.z * blockDim.z + threadIdx.z;

  if (i >= ni_local || j >= nj || k >= nk)
    return;

  const int sx = nj * nk;
  const int sy = nk;
  const int sz = 1;

  int idx = ((i + 1) * nj + j) * nk + k;

  Real phiC = phi_old[idx];

  Real phiE = phi_old[idx + sx];
  Real phiW = phi_old[idx - sx];
  Real phiN = (j + 1 < nj) ? phi_old[idx + sy] : phiC;
  Real phiS = (j - 1 >= 0) ? phi_old[idx - sy] : phiC;
  Real phiH = (k + 1 < nk) ? phi_old[idx + sz] : phiC;
  Real phiL = (k - 1 >= 0) ? phi_old[idx - sz] : phiC;

  Real numerator = ae[idx] * phiE + aw[idx] * phiW + an[idx] * phiN +
                   as_[idx] * phiS + ah[idx] * phiH + al[idx] * phiL + su[idx];

  phi_new[idx] = numerator / ap[idx];
}

inline MPI_Datatype mpi_type_for_float() { return MPI_FLOAT; }
inline MPI_Datatype mpi_type_for_double() { return MPI_DOUBLE; }
inline MPI_Datatype mpi_type_for_half() { return MPI_UNSIGNED_SHORT; }

template <typename Real> inline MPI_Datatype mpi_type_for();
template <> inline MPI_Datatype mpi_type_for<float>() {
  return mpi_type_for_float();
}
template <> inline MPI_Datatype mpi_type_for<double>() {
  return mpi_type_for_double();
}
#ifdef __CUDACC__
template <> inline MPI_Datatype mpi_type_for<__half>() {
  return mpi_type_for_half();
}
#endif

template <typename Real>
void exchange_halos(Real *d_phi, int ni_local, int nj, int nk, int rank,
                    int size, MPI_Comm comm) {
  int left = (rank > 0) ? rank - 1 : MPI_PROC_NULL;
  int right = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;
  int plane = nj * nk;
  MPI_Datatype dtype = mpi_type_for<Real>();

  Real *send_left = d_phi + plane * 1;
  Real *recv_left = d_phi + plane * 0;
  Real *send_right = d_phi + plane * ni_local;
  Real *recv_right = d_phi + plane * (ni_local + 1);

  MPI_Sendrecv(send_left, plane, dtype, left, 0, recv_right, plane, dtype,
               right, 0, comm, MPI_STATUS_IGNORE);
  MPI_Sendrecv(send_right, plane, dtype, right, 1, recv_left, plane, dtype,
               left, 1, comm, MPI_STATUS_IGNORE);
}

template <typename Real>
void iterPoissonSolverMPI(const Grid3DDevice<Real> &g, int i_start,
                          int ni_local, Real *h_phi_local, int nIter,
                          MPI_Comm comm) {
  const int ni_global = g.ni;
  const int nj = g.nj;
  const int nk = g.nk;
  const int ni_alloc = ni_local + 2;

  const std::size_t N_alloc =
      static_cast<std::size_t>(ni_alloc) * nj * nk;
  const std::size_t bytes_alloc = N_alloc * sizeof(Real);
  const std::size_t N_local = static_cast<std::size_t>(ni_local) * nj * nk;
  const std::size_t bytes_local = N_local * sizeof(Real);

  PoissonSystemDevice<Real> sys;
  allocatePoissonSystemDevice<Real>(ni_alloc, nj, nk, sys);

  cudaMemset(sys.aw, 0, bytes_alloc);
  cudaMemset(sys.ae, 0, bytes_alloc);
  cudaMemset(sys.as_, 0, bytes_alloc);
  cudaMemset(sys.an, 0, bytes_alloc);
  cudaMemset(sys.al, 0, bytes_alloc);
  cudaMemset(sys.ah, 0, bytes_alloc);
  cudaMemset(sys.ap, 0, bytes_alloc);
  cudaMemset(sys.su, 0, bytes_alloc);
  cudaMemset(sys.phi, 0, bytes_alloc);

  initPoissonSystemDeviceMPI<Real>(g, i_start, ni_local, sys);

  Real *d_phi_old = sys.phi;
  Real *d_phi_new = nullptr;
  cudaMalloc(&d_phi_new, bytes_alloc);
  cudaMemcpy(d_phi_new, d_phi_old, bytes_alloc, cudaMemcpyDeviceToDevice);

  dim3 block(8, 8, 8);
  dim3 gridDim((ni_local + block.x - 1) / block.x,
               (nj + block.y - 1) / block.y,
               (nk + block.z - 1) / block.z);

  int rank = 0;
  int size = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start);

  for (int it = 0; it < nIter; ++it) {
    if (size > 1) {
      cudaError_t sync_err = cudaDeviceSynchronize();
      if (sync_err != cudaSuccess) {
        std::cerr << "cudaDeviceSynchronize failed before halo exchange at iter "
                  << it << ": " << cudaGetErrorString(sync_err) << "\n";
        break;
      }
      exchange_halos<Real>(d_phi_old, ni_local, nj, nk, rank, size, comm);
    }
    PoissonKernelLocal<Real><<<gridDim, block>>>(
        d_phi_old, d_phi_new, sys.aw, sys.ae, sys.as_, sys.an, sys.al, sys.ah,
        sys.su, sys.ap, ni_local, nj, nk);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
      std::cerr << "PoissonKernelLocal launch failed at iter " << it << ": "
                << cudaGetErrorString(err) << "\n";
      break;
    }
    std::swap(d_phi_old, d_phi_new);
  }

  cudaEventRecord(stop);
  cudaEventSynchronize(stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  if (rank == 0) {
    std::cout << "GPU Poisson solve (MPI): " << ms << " ms (" << ni_global << " "
              << nj << " " << nk << ") - (" << nIter << ") - ("
              << type_label<Real>() << ")\n";
  }

  // Copy out local interior (skip ghost layers)
  for (int i = 0; i < ni_local; ++i) {
    std::size_t offset_dev =
        static_cast<std::size_t>(i + 1) * nj * nk * sizeof(Real);
    std::size_t offset_host =
        static_cast<std::size_t>(i) * nj * nk * sizeof(Real);
    cudaMemcpy(reinterpret_cast<char *>(h_phi_local) + offset_host,
               reinterpret_cast<const char *>(d_phi_old) + offset_dev,
               static_cast<std::size_t>(nj) * nk * sizeof(Real),
               cudaMemcpyDeviceToHost);
  }

  cudaFree(d_phi_new);
  freePoissonSystemDevice<Real>(sys);
}
