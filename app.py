import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, mean_squared_error,
    classification_report, confusion_matrix, r2_score
)

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("Student Academic Performance & Dropout Risk Prediction")
st.markdown(
    """
    **SRN:** PES1PG25CA131 &nbsp;|&nbsp; **Name:** Monish M.G &nbsp;|&nbsp;
    **Domain:** Education &nbsp;|&nbsp; **Goal:** Quality Education
    """
)
st.markdown("---")

# ─────────────────────────────────────────────
# LOAD & PREPROCESS DATA
# ─────────────────────────────────────────────
@st.cache_data
def load_and_preprocess():
    df = pd.read_csv('student-mat.csv', sep=';')

    # Feature Engineering: Create Dropout variable
    def dropout_logic(row):
        if (row['G3'] < 10 and row['absences'] > 10) or (row['failures'] >= 2):
            return "Yes"
        return "No"

    df['Dropout'] = df.apply(dropout_logic, axis=1)

    # Encode categorical columns
    df_encoded = df.copy()
    le = LabelEncoder()
    for col in df_encoded.columns:
        if df_encoded[col].dtype == 'object':
            df_encoded[col] = le.fit_transform(df_encoded[col])

    return df, df_encoded

df_raw, df = load_and_preprocess()

# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────
st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Go to section:",
    [
        "Dataset Overview",
        "Exploratory Data Analysis",
        "Feature Engineering",
        "K-Means Clustering",
        "Logistic Regression (Dropout)",
        "Random Forest (Grade Prediction)",
        "Decision Tree (Dropout)",
        "Predict New Student",
        "Model Comparison"
    ]
)

# ─────────────────────────────────────────────
# 1. DATASET OVERVIEW
# ─────────────────────────────────────────────
if section == "Dataset Overview":
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Students", df.shape[0])
    col2.metric("Total Features", df.shape[1])
    col3.metric("Dropout Students", df_raw[df_raw['Dropout'] == 'Yes'].shape[0])

    st.subheader("Raw Dataset (First 10 Rows)")
    st.dataframe(df_raw.head(10), use_container_width=True)

    st.subheader("Data Types & Missing Values")
    info_df = pd.DataFrame({
        "Data Type": df_raw.dtypes,
        "Missing Values": df_raw.isnull().sum(),
        "Unique Values": df_raw.nunique()
    })
    st.dataframe(info_df, use_container_width=True)

    st.subheader("Statistical Summary")
    st.dataframe(df_raw.describe(), use_container_width=True)

# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────
elif section == "Exploratory Data Analysis":
    st.header("Exploratory Data Analysis")

    # Grade Distribution
    st.subheader("Final Grade (G3) Distribution")
    fig = px.histogram(
        df_raw, x='G3', nbins=20,
        color_discrete_sequence=['steelblue'],
        title="Distribution of Final Grades (G3)"
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Dropout Distribution")
        dropout_counts = df_raw['Dropout'].value_counts()
        fig2 = px.pie(
            values=dropout_counts.values,
            names=dropout_counts.index,
            title="Dropout vs Non-Dropout",
            color_discrete_sequence=['#EF553B', '#00CC96']
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.subheader("Study Time vs Final Grade")
        fig3 = px.box(
            df_raw, x='studytime', y='G3',
            title="Study Time vs G3",
            color='studytime',
            color_discrete_sequence=px.colors.qualitative.Set2
        )
        st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Absences vs Final Grade")
    fig4 = px.scatter(
        df_raw, x='absences', y='G3',
        color='Dropout',
        title="Absences vs Final Grade (Colored by Dropout)",
        color_discrete_map={'Yes': 'red', 'No': 'green'}
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Correlation Heatmap")
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    corr = df[numeric_cols].corr()
    fig5, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(corr, annot=False, cmap='coolwarm', ax=ax, linewidths=0.5)
    st.pyplot(fig5)

# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING
# ─────────────────────────────────────────────
elif section == "Feature Engineering":
    st.header("Feature Engineering")

    st.markdown("""
    ### What is Feature Engineering?
    Feature engineering is the process of using domain knowledge to create new,
    meaningful variables from existing data to improve model performance.

    ---
    ### How was the `Dropout` variable created?

    Since the dataset has no built-in dropout label, we **engineered** one using
    academic and behavioral indicators:
    """)

    st.code("""
def dropout_logic(row):
    # A student is marked as dropout risk if:
    # - Final grade < 10 AND absences > 10
    # - OR they have 2 or more past failures
    if (row['G3'] < 10 and row['absences'] > 10) or (row['failures'] >= 2):
        return "Yes"
    return "No"

df['Dropout'] = df.apply(dropout_logic, axis=1)
    """, language='python')

    st.subheader("Engineered Feature Preview")
    st.dataframe(
        df_raw[['G3', 'absences', 'failures', 'Dropout']].head(20),
        use_container_width=True
    )

    st.subheader("Why these features?")
    feature_info = pd.DataFrame({
        "Feature": ["G3 (Final Grade)", "absences", "failures", "studytime", "G1, G2"],
        "Role": ["Target (Regression)", "Risk Indicator", "Risk Indicator", "Predictor", "Intermediate Grades"],
        "Reason": [
            "Primary outcome to predict",
            "High absences → poor engagement → dropout risk",
            "Repeated failures → strong dropout signal",
            "More study time → better performance",
            "Progressive grade tracking"
        ]
    })
    st.dataframe(feature_info, use_container_width=True)

# ─────────────────────────────────────────────
# 4. K-MEANS CLUSTERING
# ─────────────────────────────────────────────
elif section == "K-Means Clustering":
    st.header("K-Means Clustering")

    st.markdown("""
    ### Concept
    K-Means is an **unsupervised** algorithm that groups data points into **K clusters**
    based on feature similarity. No labels are used — the algorithm finds natural groupings.

    **Here:** Students are grouped into 3 clusters — High Performing, Average, At-Risk.
    """)

    # Elbow Method
    st.subheader("Step 1: Elbow Method — Choosing Optimal K")

    cluster_features = df[['studytime', 'absences', 'G1', 'G2']]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(cluster_features)

    inertia = []
    K_range = range(1, 11)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(scaled)
        inertia.append(km.inertia_)

    fig_elbow = px.line(
        x=list(K_range), y=inertia,
        markers=True,
        title="Elbow Method — Inertia vs K",
        labels={'x': 'Number of Clusters (K)', 'y': 'Inertia'}
    )
    fig_elbow.add_vline(x=3, line_dash="dash", line_color="red", annotation_text="K=3 chosen")
    st.plotly_chart(fig_elbow, use_container_width=True)

    # Apply KMeans
    st.subheader("Step 2: Apply K-Means with K=3")
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(scaled)

    # Label clusters based on mean G2
    cluster_means = df.groupby('Cluster')['G2'].mean()
    sorted_clusters = cluster_means.sort_values(ascending=False).index
    label_map = {sorted_clusters[0]: 'High Performing', sorted_clusters[1]: 'Average', sorted_clusters[2]: 'At-Risk'}
    df['Cluster_Label'] = df['Cluster'].map(label_map)

    col1, col2 = st.columns(2)
    with col1:
        cluster_count = df['Cluster_Label'].value_counts()
        fig_pie = px.pie(
            values=cluster_count.values,
            names=cluster_count.index,
            title="Cluster Distribution",
            color_discrete_sequence=['#00CC96', '#FFA15A', '#EF553B']
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        fig_scatter = px.scatter(
            df, x='absences', y='G2',
            color='Cluster_Label',
            title="Clusters: Absences vs G2",
            color_discrete_map={
                'High Performing': 'green',
                'Average': 'orange',
                'At-Risk': 'red'
            }
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.subheader("Cluster Summary Statistics")
    summary = df.groupby('Cluster_Label')[['studytime', 'absences', 'G1', 'G2', 'G3']].mean().round(2)
    st.dataframe(summary, use_container_width=True)

    st.code("""
# K-Means Clustering Code
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

cluster_features = df[['studytime', 'absences', 'G1', 'G2']]
scaler = StandardScaler()
scaled = scaler.fit_transform(cluster_features)

kmeans = KMeans(n_clusters=3, random_state=42)
df['Cluster'] = kmeans.fit_predict(scaled)
    """, language='python')

# ─────────────────────────────────────────────
# 5. LOGISTIC REGRESSION
# ─────────────────────────────────────────────
elif section == "Logistic Regression (Dropout)":
    st.header("Logistic Regression — Dropout Classification")

    st.markdown("""
    ### Concept
    Logistic Regression is a **supervised classification** algorithm. It models the
    probability that a student belongs to class **Dropout = Yes or No**.

    It uses the **sigmoid function** to output a probability between 0 and 1.
    """)

    st.latex(r"P(Y=1) = \frac{1}{1 + e^{-(\beta_0 + \beta_1 x_1 + \beta_2 x_2 + ...)}}")

    features = ['studytime', 'absences', 'failures', 'G1', 'G2']
    X = df[features]
    y = df['Dropout']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train)
    X_test_sc = sc.transform(X_test)

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_sc, y_train)
    y_pred = lr.predict(X_test_sc)

    acc = accuracy_score(y_test, y_pred)

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{acc * 100:.2f}%")
    col2.metric("Train Size", X_train.shape[0])
    col3.metric("Test Size", X_test.shape[0])

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig_cm, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Logistic Regression")
    st.pyplot(fig_cm)

    st.subheader("Classification Report")
    report = classification_report(y_test, y_pred, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().round(2), use_container_width=True)

    st.subheader("Feature Coefficients")
    coef_df = pd.DataFrame({'Feature': features, 'Coefficient': lr.coef_[0]})
    coef_df = coef_df.sort_values('Coefficient', ascending=True)
    fig_coef = px.bar(coef_df, x='Coefficient', y='Feature', orientation='h',
                      title="Feature Importance (Logistic Regression Coefficients)",
                      color='Coefficient', color_continuous_scale='RdBu')
    st.plotly_chart(fig_coef, use_container_width=True)

    st.code("""
from sklearn.linear_model import LogisticRegression

lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
    """, language='python')

# ─────────────────────────────────────────────
# 6. RANDOM FOREST
# ─────────────────────────────────────────────
elif section == "Random Forest (Grade Prediction)":
    st.header("Random Forest — Grade Prediction (Regression)")

    st.markdown("""
    ### Concept
    Random Forest is an **ensemble method** that builds many Decision Trees and
    averages their predictions. It reduces overfitting and improves accuracy.

    **Here it's used as a Regressor** to predict the continuous final grade **G3**.
    """)

    features_rf = ['studytime', 'absences', 'failures', 'G1', 'G2']
    X_rf = df[features_rf]
    y_rf = df['G3']

    X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(
        X_rf, y_rf, test_size=0.2, random_state=42
    )

    n_estimators = st.slider("Number of Trees (n_estimators)", 10, 300, 100, step=10)
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    rf.fit(X_train_rf, y_train_rf)
    rf_pred = rf.predict(X_test_rf)

    mse = mean_squared_error(y_test_rf, rf_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_rf, rf_pred)

    col1, col2, col3 = st.columns(3)
    col1.metric("MSE", f"{mse:.4f}")
    col2.metric("RMSE", f"{rmse:.4f}")
    col3.metric("R² Score", f"{r2:.4f}")

    st.subheader("Actual vs Predicted Grades")
    fig_pred = px.scatter(
        x=y_test_rf, y=rf_pred,
        labels={'x': 'Actual G3', 'y': 'Predicted G3'},
        title="Actual vs Predicted Final Grade"
    )
    fig_pred.add_shape(
        type='line', x0=0, y0=0, x1=20, y1=20,
        line=dict(color='red', dash='dash')
    )
    st.plotly_chart(fig_pred, use_container_width=True)

    st.subheader("Feature Importance")
    imp_df = pd.DataFrame({
        'Feature': features_rf,
        'Importance': rf.feature_importances_
    }).sort_values('Importance', ascending=True)

    fig_imp = px.bar(
        imp_df, x='Importance', y='Feature', orientation='h',
        title="Random Forest Feature Importances",
        color='Importance', color_continuous_scale='Greens'
    )
    st.plotly_chart(fig_imp, use_container_width=True)

    st.code("""
from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
predictions = rf.predict(X_test)
mse = mean_squared_error(y_test, predictions)
r2  = r2_score(y_test, predictions)
    """, language='python')

# ─────────────────────────────────────────────
# 7. DECISION TREE
# ─────────────────────────────────────────────
elif section == "Decision Tree (Dropout)":
    st.header("Decision Tree — Dropout Classification")

    st.markdown("""
    ### Concept
    A Decision Tree splits data recursively using the best feature at each node
    (by Gini impurity or Information Gain) to classify students into Dropout: Yes / No.

    It's **highly interpretable** — you can trace exactly why a prediction was made.
    """)

    features = ['studytime', 'absences', 'failures', 'G1', 'G2']
    X = df[features]
    y = df['Dropout']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    max_depth = st.slider("Max Tree Depth", 2, 10, 4)

    dt = DecisionTreeClassifier(random_state=42, max_depth=max_depth)
    dt.fit(X_train, y_train)
    dt_pred = dt.predict(X_test)

    acc = accuracy_score(y_test, dt_pred)
    col1, col2 = st.columns(2)
    col1.metric("Accuracy", f"{acc * 100:.2f}%")
    col2.metric("Tree Depth", max_depth)

    st.subheader("Decision Tree Visualization")
    fig_tree, ax = plt.subplots(figsize=(20, 8))
    plot_tree(
        dt,
        feature_names=features,
        class_names=['No Dropout', 'Dropout'],
        filled=True,
        rounded=True,
        ax=ax,
        fontsize=9
    )
    st.pyplot(fig_tree)

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, dt_pred)
    fig_cm, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig_cm)

    st.subheader("Feature Importance")
    imp_df = pd.DataFrame({
        'Feature': features,
        'Importance': dt.feature_importances_
    }).sort_values('Importance', ascending=True)

    fig_imp = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                     title="Decision Tree Feature Importances",
                     color='Importance', color_continuous_scale='Oranges')
    st.plotly_chart(fig_imp, use_container_width=True)

    st.code("""
from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier(max_depth=4, random_state=42)
dt.fit(X_train, y_train)
predictions = dt.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
    """, language='python')

# ─────────────────────────────────────────────
# 8. PREDICT NEW STUDENT
# ─────────────────────────────────────────────
elif section == "Predict New Student":
    st.header("Predict for a New Student")

    st.markdown("Enter a student's details below to get predictions from all three models.")

    col1, col2 = st.columns(2)
    with col1:
        studytime = st.slider("Study Time (1=low, 4=high)", 1, 4, 2)
        absences  = st.slider("Number of Absences", 0, 75, 5)
        failures  = st.slider("Past Failures", 0, 4, 0)
    with col2:
        G1 = st.slider("G1 (First Period Grade)", 0, 20, 12)
        G2 = st.slider("G2 (Second Period Grade)", 0, 20, 12)

    input_data = pd.DataFrame({
        'studytime': [studytime],
        'absences':  [absences],
        'failures':  [failures],
        'G1':        [G1],
        'G2':        [G2]
    })

    if st.button("🔮 Predict", type="primary"):

        features = ['studytime', 'absences', 'failures', 'G1', 'G2']
        X = df[features]
        y_dropout = df['Dropout']
        y_grade   = df['G3']

        X_train, X_test, y_train, y_test = train_test_split(X, y_dropout, test_size=0.2, random_state=42)
        X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X, y_grade, test_size=0.2, random_state=42)

        # Logistic Regression
        sc = StandardScaler()
        X_train_sc = sc.fit_transform(X_train)
        lr = LogisticRegression(max_iter=1000)
        lr.fit(X_train_sc, y_train)
        lr_pred = lr.predict(sc.transform(input_data))[0]
        lr_prob  = lr.predict_proba(sc.transform(input_data))[0]

        # Random Forest (Grade)
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train_rf, y_train_rf)
        rf_grade = rf.predict(input_data)[0]

        # Decision Tree
        dt = DecisionTreeClassifier(max_depth=4, random_state=42)
        dt.fit(X_train, y_train)
        dt_pred = dt.predict(input_data)[0]

        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Logistic Regression")
            label = "🔴 At Risk" if lr_pred == 1 else "🟢 Not at Risk"
            st.metric("Dropout Risk", label)
            st.metric("Dropout Probability", f"{lr_prob[1]*100:.1f}%")

        with col2:
            st.subheader("Random Forest")
            grade_color = "🟢" if rf_grade >= 10 else "🔴"
            st.metric("Predicted Final Grade (G3)", f"{grade_color} {rf_grade:.1f} / 20")

        with col3:
            st.subheader("Decision Tree")
            label2 = "🔴 At Risk" if dt_pred == 1 else "🟢 Not at Risk"
            st.metric("Dropout Risk", label2)

        # Dropout Logic Preview
        st.markdown("---")
        st.subheader("Dropout Rule Check")
        rule1 = G3_est = rf_grade < 10 and absences > 10
        rule2 = failures >= 2
        st.write(f"- G3 (predicted) < 10 AND absences > 10: **{'Yes ✅' if rule1 else 'No ❌'}**")
        st.write(f"- Past failures ≥ 2: **{'Yes ✅' if rule2 else 'No ❌'}**")
        st.write(f"- **Engineered Dropout Label would be: {'Yes 🔴' if (rule1 or rule2) else 'No 🟢'}**")

# ─────────────────────────────────────────────
# 9. MODEL COMPARISON
# ─────────────────────────────────────────────
elif section == "Model Comparison":
    st.header("Model Comparison")

    features = ['studytime', 'absences', 'failures', 'G1', 'G2']
    X = df[features]
    y_dropout = df['Dropout']
    y_grade   = df['G3']

    X_train, X_test, y_train, y_test = train_test_split(X, y_dropout, test_size=0.2, random_state=42)
    X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X, y_grade, test_size=0.2, random_state=42)

    # LR
    sc = StandardScaler()
    lr = LogisticRegression(max_iter=1000)
    lr.fit(sc.fit_transform(X_train), y_train)
    lr_acc = accuracy_score(y_test, lr.predict(sc.transform(X_test)))

    # DT
    dt = DecisionTreeClassifier(max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    dt_acc = accuracy_score(y_test, dt.predict(X_test))

    # RF Classifier for comparison
    rfc = RandomForestClassifier(n_estimators=100, random_state=42)
    rfc.fit(X_train, y_train)
    rfc_acc = accuracy_score(y_test, rfc.predict(X_test))

    # RF Regressor
    rfr = RandomForestRegressor(n_estimators=100, random_state=42)
    rfr.fit(X_train_rf, y_train_rf)
    rf_r2 = r2_score(y_test_rf, rfr.predict(X_test_rf))

    st.subheader("Classification Models (Dropout Prediction)")
    comp_df = pd.DataFrame({
        'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest (Classifier)'],
        'Accuracy (%)': [round(lr_acc*100, 2), round(dt_acc*100, 2), round(rfc_acc*100, 2)],
        'Task': ['Dropout Classification', 'Dropout Classification', 'Dropout Classification']
    })
    st.dataframe(comp_df, use_container_width=True)

    fig_bar = px.bar(
        comp_df, x='Model', y='Accuracy (%)',
        color='Model', title="Model Accuracy Comparison",
        text='Accuracy (%)',
        color_discrete_sequence=px.colors.qualitative.Set2
    )
    fig_bar.update_traces(textposition='outside')
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Regression Model (Grade Prediction)")
    st.metric("Random Forest Regressor — R² Score", f"{rf_r2:.4f}")

    st.subheader("Algorithm Summary Table")
    summary = pd.DataFrame({
        'Algorithm': ['K-Means', 'Logistic Regression', 'Random Forest', 'Decision Tree'],
        'Type': ['Unsupervised', 'Supervised', 'Supervised', 'Supervised'],
        'Task': ['Clustering', 'Classification', 'Regression', 'Classification'],
        'Output': ['Cluster Labels', 'Dropout Yes/No', 'Predicted G3 Grade', 'Dropout Yes/No'],
        'Strength': [
            'No labels needed, finds natural groups',
            'Interpretable, probability output',
            'High accuracy, handles non-linearity',
            'Visual, easy to explain'
        ]
    })
    st.dataframe(summary, use_container_width=True)
