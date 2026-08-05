# Student Academic Performance Analysis

A simple beginner Python project that analyzes which factors influence final grades and predicts student performance.

## Questions answered

- Does study time relate to final grades?
- Do absences relate to final grades?
- Does parental education relate to final grades?
- Does home internet access relate to final grades?
- Which variables correlate most with final grades?
- Can a model predict final grade and pass/fail status?
- Which of the required inputs is the strongest predictor?

## Dataset

Download the Student Performance dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/320/student+performance).

After downloading the ZIP file, unzip it and copy **student-mat.csv** into this project folder. This project uses semicolon-separated data, so do not open and resave the CSV before running the program.

## Setup

1. Download or clone this repository.
2. Put `student-mat.csv` in the same folder as `student_performance_analysis.py`.
3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the program:

```bash
python student_performance_analysis.py
```

## Files

- `student_performance_analysis.py` — all analysis, visualizations, and models. The code is written in a simple step-by-step style.
- `requirements.txt` — libraries to install.
- `charts/` — created automatically when the program runs; contains the seven charts.

## Models

The code uses these features: `studytime`, `absences`, `internet`, `failures`, and `age`.

- Linear Regression predicts the final grade, G3.
- Logistic Regression predicts pass or fail.
- Decision Tree predicts pass or fail.

A student passes when `G3 >= 10`.

## Important note

This analysis identifies relationships in one dataset. It does not prove that a factor causes a student’s grade to change.
