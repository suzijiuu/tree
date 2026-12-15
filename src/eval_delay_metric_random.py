"""Compatibility entry point for evaluation.eval_delay_metric_random."""
if __name__ == "__main__":
    from runpy import run_module
    run_module("evaluation.eval_delay_metric_random", run_name="__main__")
else:
    import sys
    from importlib import import_module
    sys.modules[__name__] = import_module("evaluation.eval_delay_metric_random")
