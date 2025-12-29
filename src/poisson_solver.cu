/* 
 * poisson_solver.cu
 * Explicit instantiations for common types.
 */

#include "poisson_solver.cuh"

template void iterPoissonSolver<float>(const Grid3DDevice<float>&, float*, int);
template void iterPoissonSolver<double>(const Grid3DDevice<double>&, double*, int);

template void iterPoissonSolverMPI<float>(
    const Grid3DDevice<float>&, int, int, float*, int, MPI_Comm);
template void iterPoissonSolverMPI<double>(
    const Grid3DDevice<double>&, int, int, double*, int, MPI_Comm);
