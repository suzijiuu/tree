"""Compatibility import for existing experiment processes using model.leaf_forest."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("model.leaf_forest")
