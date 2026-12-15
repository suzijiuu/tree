"""Build the optional packed one-hot CPU XOR/popcount fallback."""
import subprocess
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.metric_forest import ROOT, output_path

def build():
    packed=output_path(ROOT/'build/libpacked_hamming.so')
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-shared','-fPIC',str(ROOT/'src/encoding/native/packed_hamming.cpp'),'-o',str(packed)],check=True)
    print(packed)
if __name__=='__main__':build()
