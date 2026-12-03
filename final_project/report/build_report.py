"""Build the submission PDF from the original experiment figures."""
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
FIGURE_DIRS = [ROOT.parent / 'results/figures', ROOT.parent / 'results/supplementary/figures', ROOT / 'figures']

def main():
    source = '\n'.join(p.read_text(encoding='utf-8') for p in sorted((ROOT / 'sections').glob('*.tex')))
    figures = sorted(set(re.findall(r'\\resultfigure\{([^}]+)\}', source)))
    missing = [name for name in figures if not any((folder / name).is_file() for folder in FIGURE_DIRS)]
    if missing:
        raise SystemExit('Missing original figures:\n' + '\n'.join(missing))
    for command in ('pdflatex', 'bibtex'):
        if not shutil.which(command):
            raise SystemExit(f'{command} not found. Install a LaTeX distribution and restart the terminal.')
    latex = ['pdflatex', '-interaction=nonstopmode', '-halt-on-error', '-jobname=main', r'\def\FinalSubmission{1}\input{main.tex}']
    for command in (latex, ['bibtex', 'main'], latex, latex):
        subprocess.run(command, cwd=ROOT, check=True)
    log = (ROOT / 'main.log').read_text(encoding='utf-8', errors='replace')
    if 'There were undefined references' in log or re.search(r'Citation .* undefined', log):
        raise SystemExit('Unresolved citations or references; check main.log.')
    target = ROOT / 'group1_final_project.pdf'
    shutil.copy2(ROOT / 'main.pdf', target)
    print(f'Built {target.name} with {len(figures)} original figure references. Review the PDF before submission.')

if __name__ == '__main__':
    main()
