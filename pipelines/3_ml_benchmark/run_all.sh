#!/bin/bash
# Run from the project folder (the one containing data/, code/).
set -e
mkdir -p data_in && cp data/MFC_Mode1_Electricity_Generation.csv data/MFC_Mode2_Wastewater_Treatment.csv data_in/
python code/train_models.py data_in .
python code/external_test.py data_in data/MFC_ML_ready_10features.csv data/MFC_targets_NOT_features.csv .
python code/make_figures.py .
python code/build_results_workbook.py .
