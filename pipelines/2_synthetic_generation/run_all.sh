#!/bin/bash
# Regenerates the synthetic datasets, validation, figures and documentation workbook into code/out/
# Run from this code/ folder:  bash run_all.sh
set -e
python generate.py 400 2026 out     # 400 rows per mode, seed 2026 -> identical files
python validate.py                  # literature anchors, physics checks, trends, learnability
python figs.py                      # fig1_mechanisms.png, fig2_synthetic_vs_real.png
python workbook.py                  # MFC_synthetic_documentation.xlsx
