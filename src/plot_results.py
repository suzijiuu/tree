"""Compatibility entry point for evaluation.plot_results."""
if __name__ == "__main__":
    from runpy import run_module
    run_module("evaluation.plot_results", run_name="__main__")
else:
    import sys
    from importlib import import_module
    sys.modules[__name__] = import_module("evaluation.plot_results")
