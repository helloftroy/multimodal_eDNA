#!/usr/bin/env python3
"""Compatibility wrapper for physiochem_model/catboost/train_catboost_physiochem.py."""

from pathlib import Path
import runpy


runpy.run_path(
    Path(__file__).resolve().parent / "catboost" / "train_catboost_physiochem.py",
    run_name="__main__",
)
