# Final report build

Extract these files into `final_project/report/`, preserving the existing `figures/` directory and the original `results/` folders. Run from `final_project`:

```powershell
python report/build_report.py
```

The script checks all 22 required experimental figure files, then runs LaTeX and BibTeX and creates `report/group1_final_project.pdf`. It requires a working LaTeX installation on PATH. No experiments are executed and no checkpoints or data are modified. The pre-existing `main.tex` preview mode permits missing figures; the submission build does not.

Review the final PDF with its original figures, check page count and author names, and inspect any layout warnings in `report/main.log`. The supplied standalone preview uses placeholders because the original experimental PNGs are not included in this package.
