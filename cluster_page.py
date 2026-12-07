"""Advanced Cluster Analysis for MTech, xAPI and synthetic data. OULAD keeps its own cluster_engine.py."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def prepare(df, features):
    X = df[[c for c in features if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.nunique() > 1]
    return X.fillna(X.median())


def cluster(X, k):
    """Run three algorithms on the same standardised features."""
    Z = StandardScaler().fit_transform(X)
    near = NearestNeighbors(n_neighbors=min(5, len(Z))).fit(Z).kneighbors(Z)[0][:, -1]
    labels = {
        "K-Means": KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Z),
        "Hierarchical (Ward)": AgglomerativeClustering(n_clusters=k).fit_predict(Z),
        "DBSCAN": DBSCAN(eps=max(float(np.percentile(near, 90)), 1e-6), min_samples=5).fit_predict(Z),
    }
    rows = []
    for name, lab in labels.items():
        keep = lab >= 0                      # DBSCAN marks outliers as -1
        groups = len(set(lab[keep]))
        row = {"Method": name, "Groups": groups, "Outliers": int((~keep).sum())}
        if 2 <= groups < keep.sum():
            row.update({"Silhouette (higher is better)": round(silhouette_score(Z[keep], lab[keep]), 3),
                        "Davies-Bouldin (lower is better)": round(davies_bouldin_score(Z[keep], lab[keep]), 3),
                        "Calinski-Harabasz (higher is better)": round(calinski_harabasz_score(Z[keep], lab[keep]), 1)})
        rows.append(row)
    return labels, pd.DataFrame(rows), PCA(n_components=2, random_state=42).fit_transform(Z)


def render(A, page_header, plot, style_fig, show_df):
    page_header("Advanced Cluster Analysis", "Compare three ways of grouping students with similar indicators", A)
    X = prepare(A["df"], A["features"])
    if len(X) < 10 or X.shape[1] < 2:
        st.warning("Cluster analysis needs at least 10 students and 2 indicators that vary.")
        return
    if len(X) < 50:
        st.warning(f"Only {len(X)} students: the groups may change a lot if a few records change.")
    c1, c2 = st.columns(2)
    k = c1.slider("Number of groups (K-Means and Hierarchical)", 2, min(6, len(X) - 1), 2, key="ac_k")
    with st.spinner("Grouping students..."):
        labels, scores, points = cluster(X, k)
    method = c2.selectbox("Show groups from", list(labels), key="ac_method")
    show_df(scores)
    lab = labels[method]
    names = np.array([f"Group {v + 1}" if v >= 0 else "Outlier" for v in lab])
    if method == "DBSCAN" and len(set(lab[lab >= 0])) < 2:
        st.info("DBSCAN could not split this data into separate groups, so it is not suitable with these settings.")

    left, right = st.columns(2)
    with left:
        pts = pd.DataFrame({"Component 1": points[:, 0], "Component 2": points[:, 1], "Group": names})
        plot(style_fig(px.scatter(pts, x="Component 1", y="Component 2", color="Group"), 380,
                       title="Students in two dimensions (PCA)", legend=True), "ac_scatter")
    with right:
        sizes = pd.Series(names).value_counts().sort_index().rename_axis("Group").reset_index(name="Students")
        plot(style_fig(px.bar(sizes, x="Group", y="Students", text="Students"), 380, title="Group sizes"), "ac_sizes")
    st.markdown("**Average indicator values in each group**")
    show_df(X.groupby(names).mean().round(2).T.rename_axis("Indicator").reset_index())
    st.caption("Groups are numbered, not ranked. They show similarity and do not predict dropout.")
