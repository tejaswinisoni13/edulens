EduLens: Student Performance & Dropout Analytics
================================================

EduLens has four dataset modes. The first three are unchanged; OULAD is new.
  MTech / xAPI files   Upload a class CSV, press Run Analysis: K-Means risk tiers (High-Performing / At-Risk)
                       with the 4 original pages (Class Overview, Student Directory, At-Risk Students, Student Profile).
  Synthetic dataset    Upload the synthetic CSV: same 4 pages plus the "Academic & Risk Lab".
  UCI dropout dataset  Upload student_outcomes.csv (semicolon separated): supervised dropout prediction, 4 pages.
  OULAD (real)         Press "Load OULAD dataset" in the sidebar: no upload, loads in about a second.

OULAD mode (real Open University data, 32,593 student-course records)
  Source   Open University Learning Analytics Dataset (Kuzilek, Hlosta, Zdrahal, 2017, CC BY 4.0)
           https://analyse.kmi.open.ac.uk/open_dataset
  Why it is fast
     The raw studentVle.csv is about 433 MB (10.6 million click records). oulad_prep.py reads it ONCE, in chunks, and
     saves small processed files in data/oulad_processed/. The app only ever loads those small files (cached by
     Streamlit). oulad_prep.py runs again only if the raw files change, or with --force.
  Nothing is invented
     OULAD has no attendance data, so none is shown. Students with no click record show 0 clicks and are flagged
     (has_vle_record = False). Students with no scored coursework keep an EMPTY score, never 0.
     "Recorded outcome" (Distinction / Pass / Fail / Withdrawn) is the real result from the dataset.
     Clustering identifies groups of similar students. It does NOT predict dropout, and no page claims it does.

  Faculty / Admin pages (6)
     Class Overview             KPIs, recorded outcomes, score and click distributions, dataset source card
     Student Directory          Search and filter real records; click a row to open the profile
     At-Risk Students           K-Means "Potentially at-risk" group with the real recorded outcomes beside it
     Student Profile            Any student: indicators vs classmates, weekly engagement, score trend, suggestions
     Advanced Cluster Analysis  K-Means, Agglomerative (Ward) and DBSCAN compared with real metrics (see below)
     Learning Outcomes          Recorded outcomes by course, background and behaviour
  Interactive features (OULAD pages)
     Class Overview             click an outcome bar to focus every chart and the course table on that outcome
     At-Risk Students           drag a box or lasso on the scatter to select students, see them listed, open a profile
     Advanced Cluster Analysis  box / lasso select on the PCA plot: the selected students are compared with everyone
     Student Profile / My Profile   weekly engagement with the "middle half of class" band, radar of strengths and
                                weaknesses, "better than X% of the class" indicators
     Student Directory          score bars, sortable columns, click a row to open the profile
     Learning Outcomes          switch between % and counts, pick the measure to compare across outcomes

  Student page (1)
     My Profile                 Only the student's own record: performance trend, engagement, indicators, strengths,
                                weaknesses and suggested next steps

  Advanced Cluster Analysis page
     Algorithms     K-Means (K = 2 to 8), Agglomerative / Ward (fitted on a random sample, the rest join the nearest
                    group), DBSCAN (five eps values from the k-distance curve; reported as "not suitable" when it
                    cannot split the data, which is the honest result on this dataset).
     Metrics        Silhouette, Davies-Bouldin, Calinski-Harabasz and K-Means inertia / WCSS, all calculated from the
                    data on the same scaled features and the same evaluation sample. Nothing is hard-coded.
     K selection    Best average rank over the three scores, with the WCSS elbow shown as a cross-check; K can also be
                    set by hand.
     Features       Two sets: "Engagement + academic performance" and "Engagement only". Clicks are log-transformed,
                    then every feature is standardised. Final result, unregistration and exam score are never inputs.
     Views          Cluster sizes and distribution chart, PCA 2-D scatter, cluster-wise feature heatmap and medians,
                    interpretation text, K-selection curves, DBSCAN trials, dendrogram, and the real recorded outcome of
                    every group (checked afterwards, never used to build the groups).
     Speed          Results are cached on disk per setting, so a model is trained once, not on every page visit.

Using the sidebar (so no button surprises you)
  Navigation buttons (filled purple = the page you are on) change the page.
  Dashed buttons are actions: "Load OULAD dataset" and "Run Analysis (CSV)". Load OULAD stays on your current page;
  Run Analysis with no CSV chosen does nothing to the data that is already loaded.
  The module / presentation filter is remembered when you change pages.
  "Open profile" from the Directory or At-Risk list shows a "Back" button on the profile page.
  At-Risk Students asks before the one-minute first-time grouping; after that it opens instantly.

Roles
  Admin / Faculty             all pages and CSV exports
  Faculty Member / Course Coordinator   original role names, kept (cluster and outcome pages added)
  Student                     OULAD "My Profile" only. The student ID comes from the account (set by make_user.py),
                              never from a dropdown. Students cannot use the other datasets, which contain
                              student-level tables. There is no open sign-up: accounts are made with make_user.py.

Files
  app.py                   Streamlit app: login, roles, sidebar, routing to the dataset modes
  oulad_dashboard.py       NEW  OULAD pages (faculty and student)
  cluster_engine.py        NEW  K-Means / Ward / DBSCAN, metrics, PCA, profiles (no Streamlit code)
  oulad_prep.py            NEW  one-time preprocessing of the raw OULAD files
  make_user.py             Creates an account (now with student_id for students; can write secrets.toml)
  pipeline.py, analysis.py, outcome_model.py, uci_dashboard.py, synthetic_dashboard.py   unchanged
  test_edulens.py          Rewritten: OULAD, security, login and the original datasets

Tests
  python test_edulens.py       expect "55/55 passed" (about 10 seconds; builds its own small fake OULAD set)
  python cluster_engine.py     prints the cluster analysis for the real processed file
  python oulad_prep.py --check says whether the processed file is up to date
