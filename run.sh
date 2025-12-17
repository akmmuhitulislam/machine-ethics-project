#!/bin/bash
python -m src.train_and_calibrate
python -m src.evaluate_policies
python -m src.sensitivity_analysis
