#!/bin/bash

#SBATCH --job-name=TRA220

#SBATCH --partition=vera
#SBATCH --nodelist=vera-r07-[01-04]
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:A40:1

#SBATCH --time=00:00:20

#SBATCH --output=output/2gpus2nodes.out
#SBATCH --open-mode=truncate

#SBATCH --account=c3se2025-2-17

set -euo pipefail

module purge
module load CMake/
module load CUDA/12.9.1
module load OpenMPI/5.0.8-GCC-14.3.0
module load UCX-CUDA/1.19.0-GCCcore-14.3.0-CUDA-12.9.1
# module load CuPy

export OMPI_MCA_opal_cuda_support=1
export OMPI_MCA_pml=ucx
export UCX_MEMTYPE_CACHE=1
export UCX_TLS=rc,sm,self,cuda_copy,cuda_ipc
#export UCX_LOG_LEVEL=info
export UCX_PROFILE_MODE=log
export UCX_PROFILE_FILE=output/ucx_%h.prof

cd "$SLURM_SUBMIT_DIR"

mkdir -p output
rm -f output/*

rm -f build/CMakeCache.txt
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;86;90"
cmake --build build -j "${SLURM_CPUS_PER_TASK:-16}"

MPI_PROFILE_LIB="${SLURM_SUBMIT_DIR}/build/libmpi_profile.so"
MPI_PROFILE_TEMPLATE="output/mpi_profile_%h_rank%r_pid%p.csv"

# GPU logs per node
srun --ntasks=2 --ntasks-per-node=1 --gpus-per-task=1 bash -c \
  'MPI_PROFILE_LIB="'"${MPI_PROFILE_LIB}"'"; \
   MPI_PROFILE_TEMPLATE="'"${MPI_PROFILE_TEMPLATE}"'"; \
   GPU_QUERY_FIELDS_FIXED=(
     index
     module.power.draw.average
     module.power.draw.instant
     power.management
     power.limit
     power.default_limit
     power.min_limit
     power.max_limit
     enforced.power.limit
     clocks.max.sm
     clocks.max.mem
     clocks.max.gr
     temperature.gpu.tlimit
     compute_mode
     compute_cap
   ); \
   GPU_QUERY_FIXED="$(IFS=,; echo "${GPU_QUERY_FIELDS_FIXED[*]}")"; \
   echo "GPU static info:"; \
   nvidia-smi --query-gpu="${GPU_QUERY_FIXED}" --format=csv,noheader,nounits | \
     while IFS=',' read -r -a vals; do \
       idx="$(echo "${vals[0]}" | xargs)"; \
       echo "GPU ${idx}:"; \
       for i in "${!GPU_QUERY_FIELDS_FIXED[@]}"; do \
         field="${GPU_QUERY_FIELDS_FIXED[$i]}"; \
         value="$(echo "${vals[$i]}" | xargs)"; \
         echo "  ${field} : ${value}"; \
       done; \
     done; \
   GPU_QUERY_FIELDS_MOVING=(
     timestamp
     name
     index
     utilization.gpu
     utilization.memory
     utilization.encoder
     utilization.decoder
     memory.total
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
     pcie.link.gen.max
     pcie.link.gen.gpumax
     pcie.link.gen.hostmax
     pcie.link.width.current
     pcie.link.width.max
     inforom.power
     pstate
     clocks_throttle_reasons.active
   ); \
   GPU_QUERY_MOVING="$(IFS=,; echo "${GPU_QUERY_FIELDS_MOVING[*]}")"; \
   mkdir -p output; \
   GPU_LOG_MOVING="output/2gpus2nodes_${SLURMD_NODENAME}.csv"; \
   nvidia-smi --query-gpu="${GPU_QUERY_MOVING}" --format=csv -l 0.5 \
     > "${GPU_LOG_MOVING}" & LOGGER_PID=$!; \
   NXYZ_LIST=("64 64 64" "128 128 128"); \
   NITER_VALUES=(200 1200); \
   for nxyz in "${NXYZ_LIST[@]}"; do \
     read -r ni nj nk <<< "${nxyz}"; \
     for niter in "${NITER_VALUES[@]}"; do \
       env LD_PRELOAD="${MPI_PROFILE_LIB}" \
         MPI_PROFILE_FILE="${MPI_PROFILE_TEMPLATE}" \
         build/run "${ni}" "${nj}" "${nk}" "${niter}" float; \
     done; \
   done; \
   kill $LOGGER_PID'

shopt -s nullglob
MPI_PROFILE_FILES=(output/mpi_profile_*.csv)
if (( ${#MPI_PROFILE_FILES[@]} )); then
  python stats.py output/2gpus2nodes_*.csv "${MPI_PROFILE_FILES[@]}"
else
  python stats.py output/2gpus2nodes_*.csv
fi

if command -v ucx_read_profile >/dev/null 2>&1; then
  for prof in output/ucx_*.prof; do
    [ -f "${prof}" ] || continue
    txt="${prof%.prof}.txt"
    ucx_read_profile "${prof}" > "${txt}"
    echo "wrote ${txt}"
  done
else
  echo "ucx_read_profile not available; skipping UCX profile decode"
fi

# srun python ref_CuPy.py --ni 64 --nj 64 --nk 64 --niter 200
# srun python ref_NumPy.py --ni 64 --nj 64 --nk 64 --niter 200
