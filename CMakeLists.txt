cmake_minimum_required(VERSION 3.18)
project(solver LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CUDA_ARCHITECTURES native)

find_package(CUDAToolkit REQUIRED)
find_package(MPI REQUIRED)

add_executable(run
    src/main.cu
    src/grid3d.cu
    src/poisson_system.cu
    src/poisson_init.cu
    src/poisson_solver.cu
    # src/gen_vti.cpp
) 
   
target_include_directories(run 
    PRIVATE 
        ${CMAKE_SOURCE_DIR}/include
        ${CUDAToolkit_INCLUDE_DIRS}
        ${MPI_CXX_INCLUDE_DIRS}
)

set_target_properties(run PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

target_link_libraries(run PRIVATE MPI::MPI_CXX)

add_library(mpi_profile SHARED
    src/mpi_profile.cpp
)

target_include_directories(mpi_profile
    PRIVATE
        ${MPI_CXX_INCLUDE_DIRS}
)

target_link_libraries(mpi_profile PRIVATE MPI::MPI_CXX)

set_target_properties(mpi_profile PROPERTIES OUTPUT_NAME "mpi_profile")
