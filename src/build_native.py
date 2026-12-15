"""Compatibility entry point for encoding.build_native."""
if __name__ == "__main__":
    from runpy import run_module
    run_module("encoding.build_native", run_name="__main__")
else:
    import sys
    from importlib import import_module
    sys.modules[__name__] = import_module("encoding.build_native")
