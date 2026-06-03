#!/usr/bin/env python3
"""Compatibility wrapper for tree_model/catboost/train_catboost_baseline.py."""

from pathlib import Path
import runpy


runpy.run_path(
    Path(__file__).resolve().parent / "catboost" / "train_catboost_baseline.py",
    run_name="__main__",
)
