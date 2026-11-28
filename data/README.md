# Obtaining OULAD

1. Download the archive from the UCI Machine Learning Repository (dataset 349):
   https://archive.ics.uci.edu/dataset/349
   (direct link: https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip, about 45 MB).
2. Extract it so that the following 7 files are in `data/oulad/`:
   `studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv`, `vle.csv`, `assessments.csv`, `studentAssessment.csv`, `courses.csv`.
3. The pipeline checks the table sizes against the published version (for example, `studentVle.csv` must contain 10,655,280 rows).

Reference: J. Kuzilek, M. Hlosta, and Z. Zdrahal, "Open University Learning Analytics Dataset", *Scientific Data*, Vol. 4, Article No. 170171, 2017, doi: 10.1038/sdata.2017.171. Licence: CC-BY 4.0.
