# EduLens setup

## 1. Install
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Prepare the OULAD data (once)
1. Download OULAD from https://analyse.kmi.open.ac.uk/open_dataset and unzip the CSV files.
2. Copy them into `data\oulad\` (studentInfo, studentRegistration, studentAssessment, assessments, studentVle, vle, courses).
3. Run:
   ```
   python oulad_prep.py
   ```
   About 20 to 60 seconds. It creates `data\oulad_processed\` with the small files the app loads:
   `oulad_student_level.parquet`, `oulad_weekly_clicks.parquet`, `oulad_assessment_detail.parquet` and a `.meta.json`.
4. Re-running does nothing unless the raw files changed. Use `python oulad_prep.py --force` to rebuild,
   `--csv` to also write a compressed CSV, `--check` to see whether it is up to date.

Do NOT commit the raw files. Add these lines to `.gitignore`:
```
data/oulad/
.streamlit/secrets.toml
```
The small processed files can be committed or shared; they are what the app needs.

## 3. Create accounts (there is no open sign-up)
```
python make_user.py
```
- Faculty / Admin: pick the role, set a password of at least 10 characters.
- Student: pick role 2 (Student) and enter the student's `id_student` from OULAD (for example 11391). That ID is the
  only profile the account can open. A Student account cannot also have a faculty role.
- Answer `Y` to let the script append the block to `.streamlit/secrets.toml` (created if missing), or paste it yourself.
- Only a salted PBKDF2-SHA256 hash is stored. On Streamlit Community Cloud, paste the same text into the app's Secrets box.

## 4. Run
```
streamlit run app.py
```
Sign in, then press **Load OULAD dataset** in the sidebar (students: **Load my data**; it also loads automatically).
The other dataset modes still work through **Upload** and **Run Analysis**.

## 5. Test
```
python test_edulens.py     # expect 55/55 passed
```
AppTest cannot click table rows or use the file uploader, so check those two by hand once in the browser.

## Folder structure
```
app.py  oulad_dashboard.py  cluster_engine.py  oulad_prep.py  make_user.py
pipeline.py  analysis.py  outcome_model.py  uci_dashboard.py  synthetic_dashboard.py
test_edulens.py  requirements.txt  README.txt  SETUP.md
data/oulad/                raw OULAD files (not committed)
data/oulad_processed/      small processed files (loaded by the app)
.streamlit/config.toml     theme
.streamlit/secrets.toml    your accounts (never commit)
```

## Limits to know about
- Silhouette on OULAD is about 0.29 to 0.37: groups overlap because behaviour is a continuum. The page says so.
- DBSCAN is reported as "not suitable" on this data; that is a measured result, not a missing feature.
- Students with no click record or no scored coursework cannot be clustered; they are listed separately with their real outcomes.
- Sessions last for the browser session; there is no password-reset screen (make a new account with make_user.py).
- The 5-failed-attempts lock is per browser session, not server-wide. Use HTTPS if exposed beyond the college network.
