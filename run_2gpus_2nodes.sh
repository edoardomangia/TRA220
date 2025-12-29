#!/bin/bash

#SBATCH --job-name=TRA220

#SBATCH --partition=vera
#SBATCH --nodelist=vera-r07-[01-04]
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:A40:1

#SBATCH --time=00:00:20

#SBATCH --output=log_2gpus_2nodes.out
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

cd "$SLURM_SUBMIT_DIR"

rm -f build/CMakeCache.txt
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;86;90"
cmake --build build -j "${SLURM_CPUS_PER_TASK:-16}"

# Power logs per node (writes gpu_power.$HOSTNAME.log)
srun --ntasks=2 --ntasks-per-node=1 --gpus-per-task=1 bash -c \
  'nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,temperature.gpu,utilization.gpu \
    --format=csv -l 0.5 > gpu_power.$HOSTNAME.log & LOGGER_PID=$!; \
   build/run 64 64 64 200 float; kill $LOGGER_PID'

# srun python ref_CuPy.py --ni 64 --nj 64 --nk 64 --niter 200
# srun python ref_NumPy.py --ni 64 --nj 64 --nk 64 --niter 200
