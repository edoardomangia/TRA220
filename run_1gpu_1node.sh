#!/bin/bash

#SBATCH --job-name=TRA220

#SBATCH --partition=vera
#SBATCH --nodelist=vera-r07-[01-04]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:A40:1               

#SBATCH --time=00:00:20

#SBATCH --output=log_1gpu_1node.out 
#SBATCH --open-mode=truncate 

#SBATCH --account=c3se2025-2-17   

set -euo pipefail

module purge
module load CMake/
module load CUDA/12.9.1
module load OpenMPI/5.0.8-GCC-14.3.0
# module load CuPy            

cd "$SLURM_SUBMIT_DIR"

rm -f build/CMakeCache.txt
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;86;90"
cmake --build build -j "${SLURM_CPUS_PER_TASK:-16}"

# Power logs
nvidia-smi --query-gpu=timestamp,index,power.draw,power.limit,temperature.gpu,utilization.gpu \
    --format=csv -l 0.5 > gpu_power.log & LOGGER_PID=$!

srun build/run 64 64 64 100000 float

kill $LOGGER_PID



# .py scripts runs
# srun python ref_CuPy.py --ni 64 --nj 64 --nk 64 --niter 200
# srun python ref_NumPy.py --ni 64 --nj 64 --nk 64 --niter 200
