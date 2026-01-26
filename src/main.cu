/*
 * main.cpp
 */

#include "gen_vti.hpp"
#include "grid3d.cuh"
#include "grid3d.hpp"
#include "poisson_solver.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <string>
#include <type_traits>
#include <vector>

template <typename T> inline double to_double(T v) {
  if constexpr (std::is_same_v<T, __half>) {
    return static_cast<double>(__half2float(v));
  } else {
    return static_cast<double>(v);
  }
}

template <typename Real> int run(int ni, int nj, int nk, int nIter) {
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  Real xmax = 1.0;
  Real ymax = 1.0;
  Real zmax = 1.0;

  // New grid
  Grid3DDevice<Real> grid_d =
      make_grid_device<Real>(ni, nj, nk, xmax, ymax, zmax);

  // Decompose along i-direction
  int base = ni / size;
  int rem = ni % size;
  int ni_local = base + (rank < rem ? 1 : 0);
  int i_start = (rank < rem) ? rank * ni_local : rem * (base + 1) + (rank - rem) * base;

  std::size_t N_local = static_cast<std::size_t>(ni_local) * nj * nk;
  std::vector<Real> phi_local(N_local, Real(0));

  iterPoissonSolverMPI<Real>(grid_d, i_start, ni_local, phi_local.data(), nIter,
                             MPI_COMM_WORLD);

  // Output directory (keep alongside Python/CuPy outputs)
  const std::filesystem::path outDir = std::filesystem::path("output");
  if (rank == 0) {
    std::filesystem::create_directories(outDir);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  if (size == 1) {
    Grid3D<Real> grid_h = make_grid_from_device(grid_d);
    std::ofstream out(outDir / "phi_cpp.bin", std::ios::binary);
    out.write(reinterpret_cast<const char *>(phi_local.data()),
              phi_local.size() * sizeof(Real));
    write_vti((outDir / "phi.vti").string(), grid_h, phi_local);
  } else {
    std::string fname = "phi_cpp_rank" + std::to_string(rank) + ".bin";
    std::ofstream out(outDir / fname, std::ios::binary);
    out.write(reinterpret_cast<const char *>(phi_local.data()),
              phi_local.size() * sizeof(Real));
  }

  return 0;
}

int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  MPI_Comm local_comm;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL,
                      &local_comm);
  int local_rank = 0;
  MPI_Comm_rank(local_comm, &local_rank);
  int world_rank = 0;
  int world_size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
  MPI_Comm_size(MPI_COMM_WORLD, &world_size);
  cudaSetDevice(local_rank);

  // Defaults
  int ni = 10, nj = 10, nk = 10;
  int nIter = 10000;
  std::string type = "half";

  if (argc >= 4) {
    ni = std::stoi(argv[1]);
    nj = std::stoi(argv[2]);
    nk = std::stoi(argv[3]);
  }
  if (argc >= 5) {
    nIter = std::stoi(argv[4]);
  }
  if (argc >= 6) {
    type = argv[5];
  }

  if (world_rank == 0) {
    std::cout << "RUN ni=" << ni << " nj=" << nj << " nk=" << nk
              << " niter=" << nIter << " type=" << type
              << " ranks=" << world_size << std::endl;
  }

  if (type == "float" || type == "float32") {
    int rc = run<float>(ni, nj, nk, nIter);
    MPI_Finalize();
    return rc;
  } else if (type == "double") {
    int rc = run<double>(ni, nj, nk, nIter);
    MPI_Finalize();
    return rc;
  } else {
    int rc = run<__half>(ni, nj, nk, nIter);
    MPI_Finalize();
    return rc;
  }
}
