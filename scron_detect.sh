#!/bin/bash -l

module load conda/latest
module load ffmpeg/7.0.2

# Might change this...
conda activate ytb

python /home/oyilmazel_umass_edu/lang_detect/detect_language.py
