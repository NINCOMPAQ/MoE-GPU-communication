"""Rebuild the integrated manuscript and compact figures without GPU work."""
from pathlib import Path
import os,subprocess
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
subprocess.run([str(ROOT/'bin/python'),'experiments/followup/paper_figures.py'],check=True)
results=ROOT/'experiments/results'
with (results/'project-paper-build.log').open('w') as log:
    for _ in range(3):subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','project-results.tex'],cwd=results,stdout=log,stderr=subprocess.STDOUT,check=True)
print('Rebuilt experiments/results/project-results.pdf')
