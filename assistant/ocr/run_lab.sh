#!/bin/bash
# Runs the OCR on the lab PC's RTX A4000 (WSL2). Same as run_ocr.sh on the laptop, without bumblebee/optirun.
#   ./run_lab.sh                      every file in input/
#   ./run_lab.sh --only file.pdf      one file
#   ./run_lab.sh --input input_tests --output output_tests
cd "$(dirname "$0")"
source ../../env.sh
exec python main.py "$@"
