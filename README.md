# Machine Learning: Course Assignments

Code and reports for the assignments of the Machine Learning course, Department of Computer Engineering, Shahid Bahonar University of Kerman (SBUK).

## Assignments

| # | Folder | Topic | Main content |
|--:|--------|-------|--------------|
| 1 | [`ml-hw01-concept-learning`](ml-hw01-concept-learning) | Concept learning on EnjoySport | Find-S from scratch, a reproducible sample-complexity experiment, Candidate-Elimination traced by hand |
| 2 | [`ml-hw02-decision-trees-and-least-squares-error`](ml-hw02-decision-trees-and-least-squares-error) | Decision trees and least-squares linear regression | Normal equation, batch and incremental gradient descent from scratch on a housing dataset, a 20-seed experiment, decision trees (ID3, information gain) solved by hand |

Each new assignment is added as a new folder next to the existing ones, and a new row is added to this table.

## Repository layout

```
Machine-Learning-Fall-2026-SBUK/
├── README.md                      # this file: index of all assignments
├── .gitignore                     # shared by all assignments
├── ml-hw01-concept-learning/
│   ├── README.md
│   ├── run_all.py
│   ├── output.txt
│   ├── exercise_2_10_plot.png
│   ├── requirements.txt
│   └── Report.pdf
├── ml-hw02-decision-trees-and-least-squares-error/
│   ├── README.md
│   ├── run_all.py
│   ├── output.txt
│   ├── batch_gd_scaled.png
│   ├── incremental_gd_scaled.png
│   ├── requirements.txt
│   └── Report.pdf
└── ml-hw03-.../                   # next assignment
```

## Conventions

- **Folder names:** `ml-hwNN-short-topic`, all lowercase, words separated by hyphens, no spaces (for example `ml-hw02-decision-trees-and-least-squares-error`).
- **Self-contained folders:** every assignment has its own `README.md`, `requirements.txt` and run script, so it can be run without the other folders.
- **Reproducibility:** experiments use recorded random seeds, and each assignment's README says how to reproduce its results.

## Running an assignment

```bash
git clone https://github.com/mohammad1i/Machine-Learning-Fall-2026-SBUK.git
cd Machine-Learning-Fall-2026-SBUK/ml-hw02-decision-trees-and-least-squares-error
pip install -r requirements.txt
python run_all.py
```

Replace `ml-hw02-decision-trees-and-least-squares-error` with the folder of the assignment you want to run (for example `ml-hw01-concept-learning`).

## Author

GitHub: [@mohammad1i](https://github.com/mohammad1i)

*This repository contains student homework solutions, shared for reference. If you are taking this course, please write your own solutions.*
