<!-- Paste into SETUP.md. I did not have your SETUP.md, so replace the matching parts. -->

## What you get
EduLens groups students into **2 tiers** (High-Performing and At-Risk) with K-Means (K = 2).
The intervention list contains every At-Risk student plus every student with Grade F.

## Pages (12)
Navigation is a row of buttons at the top; upload and **Run Analysis** are in the sidebar.

| # | Page | Purpose |
|---|------|---------|
| 1 | Data Validation | File checks, preview, processing details |
| 2 | Class Overview | Quick summary of the class |
| 3 | Performance | Grades, scores, engagement indicators |
| 4 | At-Risk Students | Students needing attention |
| 5 | Cluster Analysis | How students were grouped |
| 6 | Model Evaluation | Clustering quality |
| 7 | Correlation Analysis | Pearson / Spearman between indicators |
| 8 | Classifier Comparison | Models that learn the groups |
| 9 | Explainability | Indicators that define the groups (SHAP) |
| 10 | Indicator Summary | Indicators compared across groups |
| 11 | Student Details | One student's profile |
| 12 | Export Reports | CSV downloads |

Both roles see all 12 pages. Faculty Member can download student results, intervention list and
class summary. Course Coordinator can download the intervention list and class summary only.

## Create a login
1. `python make_user.py` (username, display name, role numbers, password of at least 10 characters).
2. Paste the printed `[edulens.users.<name>]` block into `.streamlit/secrets.toml`.
3. Keep `.streamlit/secrets.toml` out of git (it is listed in `.gitignore`; rename `_gitignore` to `.gitignore`).

## Run and test
    pip install -r requirements.txt
    streamlit run app.py
    python test_backend_only.py     # expect 41/41 passed
    python test_edulens.py          # expect 56/56 passed

Minimum 4 student records (K-Means with K = 2 needs more than 2); 30 or more recommended.
