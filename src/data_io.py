"""Compatibility import for existing experiment processes using data.data_io."""
import sys
from importlib import import_module

sys.modules[__name__] = import_module("data.data_io")
