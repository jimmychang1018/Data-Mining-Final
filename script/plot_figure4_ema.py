"""Run from the repository root: python script/plot_figure4_ema.py"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.figure4_ema import main
if __name__=='__main__':main()
