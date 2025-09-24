#!/bin/bash -l
#SBATCH --cpus-per-task=4
#SBATCH --mem=64GB
#SBATCH --job-name=detect_language
#SBATCH --output=/home/oyilmazel_umass_edu/lang_detect/out/detect_language_%j.out
#SBATCH -t 07:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH -C vram32

module load conda/latest
module load ffmpeg/7.0.2

# Might change this...
conda activate ytb

python /home/oyilmazel_umass_edu/lang_detect/detect_language.py
