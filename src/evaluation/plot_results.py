"""Replot saved test counts without encoding or model evaluation."""
import argparse
from pathlib import Path
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.plotting import render_comparison

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True);args=p.parse_args()
    render_comparison(args.manifest);print(args.manifest.parent)
if __name__=='__main__':main()
