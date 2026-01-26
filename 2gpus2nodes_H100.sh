#!/bin/bash

#SBATCH --job-name=TRA220

#SBATCH --partition=vera
#SBATCH --nodelist=vera-r05-[01-02]
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:H100:1

#SBATCH --time=00:20:00

#SBATCH --output=output/2gpus2nodes_H100.out
#SBATCH --open-mode=truncate

#SBATCH --account=c3se2025-2-17

set -euo pipefail

module purge
module load CMake/
module load CUDA/12.9.1
module load OpenMPI/5.0.8-GCC-14.3.0
module load UCX-CUDA/1.19.0-GCCcore-14.3.0-CUDA-12.9.1
module load matplotlib/3.10.5-gfbf-2025b
# module load CuPy

export OMPI_MCA_opal_cuda_support=1
export OMPI_MCA_pml=ucx
export UCX_MEMTYPE_CACHE=1
export UCX_TLS=rc,sm,self,cuda_copy,cuda_ipc
export UCX_PROFILE_MODE=log
export UCX_PROFILE_FILE=output/ucx_%h.prof

export UCX_LOG_LEVEL=info
export UCX_LOG_FILE=output/ucx_%h.log


echo
echo " --- Build --- "
echo


cd "$SLURM_SUBMIT_DIR"

mkdir -p output
rm -f output/*.csv output/*.prof output/*.txt output/*.bin output/*.vti \
  output/*.log output/*.png

rm -rf build
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="90"
cmake --build build -j "${SLURM_CPUS_PER_TASK:-16}"

MPI_PROFILE_LIB="${SLURM_SUBMIT_DIR}/build/libmpi_profile.so"
MPI_PROFILE_TEMPLATE="output/mpi_profile_%h_rank%r_pid%p.csv"
SOLVER_LOG="output/solver_times.log"
: > "${SOLVER_LOG}"


echo
echo " --- System Topology --- "
echo


srun --ntasks=2 --ntasks-per-node=1 --gpus-per-task=1 bash -c \
  'set -euo pipefail; \
   nvidia-smi topo -m; \
   ibstat'


echo
echo " --- GPU Static Info --- "
echo


# GPU logs per node
srun --ntasks=2 --ntasks-per-node=1 --gpus-per-task=1 bash -c \
  'set -euo pipefail; \
   MPI_PROFILE_LIB="'"${MPI_PROFILE_LIB}"'"; \
   MPI_PROFILE_TEMPLATE="'"${MPI_PROFILE_TEMPLATE}"'"; \
   SOLVER_LOG="'"${SOLVER_LOG}"'"; \
   GPU_QUERY_FIELDS_STATIC=( \
     name \
     index \
     compute_mode \
     compute_cap \
     inforom.power \
     power.management \
     power.limit \
     power.default_limit \
     power.min_limit \
     power.max_limit \
     enforced.power.limit \
     clocks.max.sm \
     clocks.max.mem \
     clocks.max.gr \
     temperature.gpu.tlimit \
     pcie.link.gen.max \
     pcie.link.gen.gpumax \
     pcie.link.gen.hostmax \
     pcie.link.width.max \
   ); \
   GPU_QUERY_STATIC="$(IFS=,; echo "${GPU_QUERY_FIELDS_STATIC[*]}")"; \
   nvidia-smi --query-gpu="${GPU_QUERY_STATIC}" --format=csv,noheader,nounits | \
     while IFS=',' read -r -a vals; do \
       idx="$(echo "${vals[0]}" | xargs)"; \
       echo; \
       echo "GPU ${idx}:"; \
       for i in "${!GPU_QUERY_FIELDS_STATIC[@]}"; do \
         field="${GPU_QUERY_FIELDS_STATIC[$i]}"; \
         value="$(echo "${vals[$i]}" | xargs)"; \
         echo "  ${field} : ${value}"; \
       done; \
     done; \
   echo; \
   echo " --- GPU Moving Info --- "; \
   echo; \
   GPU_QUERY_FIELDS_MOVING=(
     timestamp
     name
     index
     utilization.gpu
     utilization.memory
     utilization.encoder
     utilization.decoder
     memory.used
     memory.free
     clocks.sm
     clocks.mem
     clocks.video
     power.draw
     power.draw.instant
     power.draw.average
     temperature.gpu
     temperature.memory
     fan.speed
     pcie.link.gen.gpucurrent
     pcie.link.width.current
     pstate
     clocks_throttle_reasons.active
   ); \
   GPU_QUERY_MOVING="$(IFS=,; echo "${GPU_QUERY_FIELDS_MOVING[*]}")"; \
   mkdir -p output; \
   GPU_LOG_MOVING="output/2gpus2nodes_H100_${SLURMD_NODENAME}.csv"; \
   nvidia-smi --query-gpu="${GPU_QUERY_MOVING}" --format=csv -l 0.5 \
     > "${GPU_LOG_MOVING}" & LOGGER_PID=$!; \
   echo " --- Solver Runs --- "; \
   echo; \
   GRID_SIZE=( \
     "128 128 128" \
     "256 256 256" \
     "512 512 512" \
     "1024 1024 1024" \
     "2048 2048 2048" \
   ); \
   NITER=( \
     100 \
     500 \
     1000 \
     5000 \
     10000 \
     #50000 \
     #100000 \
   ); \
   TYPES=( \
     half \
     float \
     double \
   ); \
   for nxyz in "${GRID_SIZE[@]}"; do \
     read -r ni nj nk <<< "${nxyz}"; \
     for niter in "${NITER[@]}"; do \
       for dtype in "${TYPES[@]}"; do \
         env LD_PRELOAD="${MPI_PROFILE_LIB}" \
           MPI_PROFILE_FILE="${MPI_PROFILE_TEMPLATE}" \
           build/run "${ni}" "${nj}" "${nk}" "${niter}" "${dtype}" | \
           tee -a "${SOLVER_LOG}"; \
       done; \
     done; \
   done; \
   kill $LOGGER_PID'


echo " --- Data Statistics (stats.py) --- "
echo


shopt -s nullglob
MPI_PROFILE_FILES=(output/mpi_profile_*.csv)
if (( ${#MPI_PROFILE_FILES[@]} )); then
  python stats.py output/2gpus2nodes_H100_*.csv "${MPI_PROFILE_FILES[@]}" \
    --solver-log "${SOLVER_LOG}"
else
  python stats.py output/2gpus2nodes_H100_*.csv --solver-log "${SOLVER_LOG}"
fi

#if command -v ucx_read_profile >/dev/null 2>&1; then
#  for prof in output/ucx_*.prof; do
#    [ -f "${prof}" ] || continue
#    txt="${prof%.prof}.txt"
#    ucx_read_profile "${prof}" > "${txt}"
#    echo "wrote ${txt}"
#  done
#else
#  echo "ucx_read_profile not available; skipping UCX profile decode"
#fi

# srun python ref_CuPy.py --ni 64 --nj 64 --nk 64 --niter 200
# srun python ref_NumPy.py --ni 64 --nj 64 --nk 64 --niter 200
