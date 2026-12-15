"""Compatibility import for existing experiment processes using data.feature_cache."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("data.feature_cache")
