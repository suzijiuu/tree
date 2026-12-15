"""Compatibility import for existing experiment processes using evaluation.metrics."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("evaluation.metrics")
