"""A Time Management Framework for Student Commuters
Pollido, Arjay A. - Machine Learning, 1st Sem AY 2026-2027

Edit DATA_PATH and COLS below to match your CSSPA file. Without the file, synthetic demo data is used.
Figures are saved as fig1.png ... fig7.png in the folder "outputs" and also shown on screen.
"""


# A Time Management Framework for Student Commuters
# **Jupyter Notebook run demonstration** — Pollido, Arjay A. · Machine Learning, 1st Sem AY 2026–2027
# 
# This notebook reproduces, in order: data cleaning → EDA (Figures 1–4) → model training and tuning → evaluation (Table III, Figure 5) → prediction visualization (Figure 6) → comparison with Santiago & Fillone (2026) (Table IV, Figure 7).
# 
# **Before running:** put your CSSPA 2018 file next to this notebook and edit the `DATA_PATH` and `COLS` settings in the first code cell so the column names match your file. If the file is not found, the notebook falls back to **synthetic demo data** so the code still runs, but those numbers will *not* match your paper.


# 1. Setup and configuration

import os, warnings
import matplotlib
os.makedirs('outputs', exist_ok=True)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
                              GradientBoostingRegressor, GradientBoostingClassifier)
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, f1_score, roc_auc_score)
warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", font_scale=0.9)
RANDOM_STATE = 42

# ---- EDIT THESE TO MATCH YOUR CSV ------------------------------------------
DATA_PATH = "CSSPA_2018.csv"
COLS = dict(
    school_level="School_Level",        # values: "Primary" / "Secondary"
    transport="Transport_Mode",         # e.g. Walk, Bike, Car, Bus, Train
    travel_band="Travel_Time_Band",     # one-way band code 1..5 (<5, 5-10, 10-15, 15-20, 20+ min)
    age="Age",
    gender="Gender",
    region="Region",
    pa_days="PA_Days",                  # days/week with physical activity
    screen="Screen_Hours",              # screen time, hours/day
    bmi="BMI",
)
# one-way band -> interval midpoint in minutes (Section V-B of the paper)
BAND_MIDPOINTS = {1: 3.0, 2: 7.5, 3: 12.5, 4: 17.5, 5: 25.0}
EXTENDED_MIN = 30          # extended commute = 30+ minutes per day


# 2. Load data

def make_synthetic(n=6650, seed=RANDOM_STATE):
    """Stand-in data so the notebook runs without the CSSPA file. NOT real data."""
    r = np.random.default_rng(seed)
    lvl = r.choice(["Primary", "Secondary"], n, p=[0.233, 0.767])
    mode = r.choice(["Car", "Walk", "Bus", "Bike", "Train"], n, p=[.36, .28, .30, .03, .03])
    probs = {"Primary": [.35, .30, .17, .10, .08], "Secondary": [.15, .25, .22, .15, .23]}
    band = np.array([r.choice([1, 2, 3, 4, 5], p=probs[l]) for l in lvl], dtype=float)
    band[r.choice(n, 103, replace=False)] = np.nan          # missing targets
    return pd.DataFrame({
        COLS["school_level"]: lvl, COLS["transport"]: mode, COLS["travel_band"]: band,
        COLS["age"]: np.where(lvl == "Primary", r.integers(10, 14, n), r.integers(12, 19, n)),
        COLS["gender"]: r.choice(["Boy", "Girl"], n), COLS["region"]: r.choice(["ROI", "NI"], n, p=[.9, .1]),
        COLS["pa_days"]: np.clip(r.normal(4.1, 1.6, n), 0, 7).round(),
        COLS["screen"]: np.clip(r.normal(2.9, 1.2, n), 0, 10),
        COLS["bmi"]: r.normal(20.5, 3, n)})

if os.path.exists(DATA_PATH):
    raw = pd.read_csv(DATA_PATH); USING_SYNTHETIC = False
else:
    raw = make_synthetic(); USING_SYNTHETIC = True
    print("WARNING: %s not found -> using SYNTHETIC demo data. Numbers will not match the paper." % DATA_PATH)
print("Records:", len(raw), "| Columns:", raw.shape[1])
print(raw.head())


# 3. Data cleaning and feature engineering (Objective 1)
# One-way band → midpoint `t`, then daily round trip `D = 2 × t`.

print("Missing values per column:\n", raw.isnull().sum(), "\n")
print("Duplicate rows:", raw.duplicated().sum())

df = raw.drop_duplicates().copy()
df = df.dropna(subset=[COLS["travel_band"], COLS["school_level"]])        # remove missing commute targets
print("Valid commute observations:", len(df), "(paper: 6,547)")

df["t_oneway"] = df[COLS["travel_band"]].map(BAND_MIDPOINTS)
df["Daily"] = 2 * df["t_oneway"]                                          # D = 2 x t
df["Extended"] = (df["Daily"] >= EXTENDED_MIN).astype(int)                # binary classification target
df["Is_Secondary"] = (df[COLS["school_level"]] == "Secondary").astype(int)
df["PA_Screen_Ratio"] = df[COLS["pa_days"]] / (df[COLS["screen"]] + 1)    # lifestyle ratio
df["Tier"] = pd.cut(df["Daily"], [0, 15, 30, 100], labels=["Short (6-15)", "Moderate (25)", "Extended (35-50)"])
print(df[["Daily", "Extended", "Is_Secondary"]].describe().round(2))


# 4. Exploratory data analysis (Objective 1)

d = df["Daily"]
summary = pd.Series({"Mean": d.mean(), "Median": d.median(), "Mode": d.mode()[0],
                     "Std": d.std(), "Min": d.min(), "Max": d.max(), "Range": d.max() - d.min()})
print(summary.round(2).to_string())
print("\nBy school level (mean / median / mode):")
print(df.groupby(COLS["school_level"])["Daily"].agg(["count", "mean", "median", lambda s: s.mode()[0]]).round(2))
print("\nExtended-commute share: %.1f%%" % (100 * df["Extended"].mean()))


# Figure 1 — Distribution of daily round-trip commute

fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(d, bins=[4, 10, 20, 30, 40, 55], ax=ax, color="#1f4e79", edgecolor="white")
for val, name, c in [(d.mean(), "Mean", "red"), (d.median(), "Median", "green"), (d.mode()[0], "Mode", "orange")]:
    ax.axvline(val, color=c, ls="--", label="%s = %.2f min" % (name, val))
ax.set(title="Fig. 1  Daily round-trip commute duration (n = %d)" % len(df), xlabel="Minutes per day", ylabel="Students")
ax.legend(); plt.tight_layout(); plt.savefig('outputs/fig1.png', dpi=200); plt.show()


# Figure 2 — Primary vs. Secondary

lvl = COLS["school_level"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
tier_share = pd.crosstab(df[lvl], df["Tier"], normalize="index") * 100
tier_share.plot(kind="bar", ax=ax[0], rot=0, color=["#a6c0de", "#4f81bd", "#1f4e79"])
ax[0].set(title="(A) Commute tiers by school level", ylabel="% of students", xlabel="")
sns.boxplot(data=df, x=lvl, y="Daily", ax=ax[1], palette=["#a6c0de", "#1f4e79"])
ax[1].set(title="(B) Distributional spread", ylabel="Minutes per day", xlabel="")
fig.suptitle("Fig. 2  Primary vs. Secondary commute"); plt.tight_layout(); plt.savefig('outputs/fig2.png', dpi=200); plt.show()


# Figure 3 — By transport mode

tm = COLS["transport"]
g = df.groupby(tm)["Daily"].agg(["mean", "median", "count"]).sort_values("mean")
fig, ax = plt.subplots(figsize=(7, 4))
g[["mean", "median"]].plot(kind="bar", ax=ax, rot=0, color=["#1f4e79", "#bdbdbd"], edgecolor="black")
ax.set(title="Fig. 3  Mean and median daily commute by transport mode", ylabel="Minutes per day", xlabel="")
plt.tight_layout(); plt.savefig('outputs/fig3.png', dpi=200); plt.show(); print(g.round(2))


# Figure 4 — Weekday time budget across commute tiers

t = df.groupby("Tier")[[COLS["pa_days"], COLS["screen"], "Daily"]].mean()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
t[[COLS["pa_days"], COLS["screen"]]].plot(kind="bar", ax=ax[0], rot=0, color=["#4f81bd", "#e69f00"])
ax[0].set(title="(A) Physical activity (days/wk) and screen time (h/day)", xlabel="")
budget = pd.DataFrame({"Commute": t["Daily"] / 60, "Screen time": t[COLS["screen"]]})
budget["Other"] = 24 - budget.sum(axis=1)
(budget.div(24) * 100).plot(kind="bar", stacked=True, ax=ax[1], rot=0, color=["#1f4e79", "#e69f00", "#e0e0e0"])
ax[1].set(title="(B) Share of 24-hour weekday", ylabel="%", xlabel="")
fig.suptitle("Fig. 4  Time-budget trade-offs"); plt.tight_layout(); plt.savefig('outputs/fig4.png', dpi=200); plt.show()
extra = t.loc["Extended (35-50)", "Daily"] - t.loc["Short (6-15)", "Daily"]
print("Extra commute, Extended vs Short: %.0f min/day = %.2f h/week = %.0f h per 36-week year" % (extra, extra*5/60, extra*5*36/60))


# 5. Model setup — preprocessing, 80/20 stratified split (Objectives 2–3)

num = [COLS["age"], COLS["bmi"], "PA_Screen_Ratio", "Is_Secondary"]
cat = [COLS["transport"], COLS["gender"], COLS["region"]]
X = df[num + cat]; y_reg = df["Daily"]; y_clf = df["Extended"]

X_tr, X_te, yr_tr, yr_te, yc_tr, yc_te = train_test_split(
    X, y_reg, y_clf, test_size=0.20, stratify=y_clf, random_state=RANDOM_STATE)
print("train n =", len(X_tr), "| test n =", len(X_te), "| extended share train/test: %.3f / %.3f" % (yc_tr.mean(), yc_te.mean()))

def prep(scale=False):
    numeric = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(numeric), num),
                              ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                                ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat)])
def pipe(model, scale=False): return Pipeline([("prep", prep(scale)), ("m", model)])


# 6. Hyperparameter tuning — 5-fold GridSearchCV (Table II)

reg_search = {
 "Ridge Regression": (pipe(Ridge(), True), {"m__alpha": [0.1, 1.0, 10.0, 50.0]}),
 "Random Forest Regressor": (pipe(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)),
                             {"m__n_estimators": [100, 200], "m__max_depth": [6, 10, None]}),
 "Gradient Boosting Regressor": (pipe(GradientBoostingRegressor(random_state=RANDOM_STATE)),
                             {"m__n_estimators": [100, 150], "m__learning_rate": [0.05, 0.1], "m__max_depth": [3, 5]}),
}
clf_search = {
 "Logistic Regression": (pipe(LogisticRegression(max_iter=1000), True), {"m__C": [0.1, 1.0, 10.0]}),
 "Random Forest Classifier": (pipe(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
                             {"m__n_estimators": [100, 200], "m__max_depth": [6, 10, None]}),
 "Gradient Boosting Classifier": (pipe(GradientBoostingClassifier(random_state=RANDOM_STATE)),
                             {"m__n_estimators": [100, 150], "m__learning_rate": [0.05, 0.1], "m__max_depth": [3, 5]}),
}
best_reg, best_clf, tuning = {}, {}, []
for name, (p, grid) in reg_search.items():
    gs = GridSearchCV(p, grid, cv=5, scoring="neg_mean_absolute_error").fit(X_tr, yr_tr)
    best_reg[name] = gs; tuning.append(["Regression", name, gs.best_params_, round(-gs.best_score_, 2)])
for name, (p, grid) in clf_search.items():
    gs = GridSearchCV(p, grid, cv=5, scoring="roc_auc").fit(X_tr, yc_tr)
    best_clf[name] = gs; tuning.append(["Classification", name, gs.best_params_, round(gs.best_score_, 4)])
print(pd.DataFrame(tuning, columns=["Task", "Model", "Optimal parameters", "CV score (MAE min / AUC)"]))


# 7. Evaluation on the held-out test set (Table III)

rows = []
for name, gs in best_reg.items():
    p = gs.predict(X_te)
    rows.append(["Regression", name, round(-gs.best_score_, 2), round(mean_absolute_error(yr_te, p), 2),
                 "RMSE %.2f / R2 %.4f" % (np.sqrt(mean_squared_error(yr_te, p)), r2_score(yr_te, p))])
for name, gs in best_clf.items():
    pr = gs.predict_proba(X_te)[:, 1]; lab = (pr >= 0.5).astype(int)
    rows.append(["Classification", name, round(gs.best_score_, 4), "%.2f%% Acc" % (100*accuracy_score(yc_te, lab)),
                 "F1 %.4f / AUC %.4f" % (f1_score(yc_te, lab), roc_auc_score(yc_te, pr))])
table3 = pd.DataFrame(rows, columns=["Task", "Model", "5-fold CV", "Test MAE / Acc", "Test RMSE-R2 / F1-AUC"])
print(table3.to_string())


# **Sanity check for your defense:** an F1 score can never be above 1, and a classifier should be compared with the *majority-class baseline* (always predicting "not extended").

baseline_acc = 1 - yc_te.mean()
print("Majority-class baseline accuracy: %.2f%%" % (100 * baseline_acc))


# Figure 5 — Random Forest feature importance and error by commute tier

rf = best_reg["Random Forest Regressor"].best_estimator_
names = rf.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf.named_steps["m"].feature_importances_, index=names).sort_values().tail(10)
pred_rf = rf.predict(X_te)
mae_tier = pd.DataFrame({"actual": yr_te.values, "err": np.abs(yr_te.values - pred_rf)}).groupby("actual")["err"].mean()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
imp.plot(kind="barh", ax=ax[0], color="#1f4e79"); ax[0].set(title="(A) Top predictive features", xlabel="Importance")
mae_tier.plot(kind="bar", ax=ax[1], rot=0, color="#4f81bd", edgecolor="black")
ax[1].set(title="(B) MAE by actual daily commute tier", xlabel="Actual minutes/day", ylabel="MAE (min)")
fig.suptitle("Fig. 5  Tuned Random Forest Regressor"); plt.tight_layout(); plt.savefig('outputs/fig5.png', dpi=200); plt.show()

# group calibration (predicted vs actual by school level)
cal = pd.DataFrame({"level": X_te["Is_Secondary"].map({0: "Primary", 1: "Secondary"}).values,
                    "actual": yr_te.values, "pred": pred_rf})
calib = cal.groupby("level").agg(actual=("actual", "mean"), predicted=("pred", "mean"))
calib["MAE"] = cal.assign(e=(cal.actual - cal.pred).abs()).groupby("level")["e"].mean()
print(calib.round(2))


# 8. Figure 6 — Visualization of the model predictions

fig, ax = plt.subplots(1, 3, figsize=(13, 4))
x = np.arange(2)
ax[0].bar(x - .19, calib["predicted"], .36, label="Predicted", color="#1f4e79")
ax[0].bar(x + .19, calib["actual"], .36, label="Actual", color="#bdbdbd", edgecolor="black")
ax[0].set_xticks(x, calib.index); ax[0].set(title="(a) Predicted vs actual group means", ylabel="Minutes/day"); ax[0].legend()
r = table3[table3.Task == "Regression"]
ax[1].bar(r["Model"].str.replace(" Regress.*", "", regex=True), r["Test MAE / Acc"].astype(float), color=["#1f4e79", "#4f81bd", "#a6c0de"])
ax[1].set(title="(b) Test MAE (lower is better)", ylabel="MAE (min)")
auc = [roc_auc_score(yc_te, gs.predict_proba(X_te)[:, 1]) for gs in best_clf.values()]
ax[2].bar([n.replace(" Classifier", "") for n in best_clf], auc, color=["#1f4e79", "#4f81bd", "#a6c0de"])
ax[2].axhline(.5, ls="--", c="black"); ax[2].set(title="(c) Test ROC-AUC (dashed = chance)", ylim=(0, .8))
fig.suptitle("Fig. 6  Case-study prediction results"); plt.tight_layout(); plt.savefig('outputs/fig6.png', dpi=200); plt.show()


# 9. Comparison with Santiago & Fillone (2026), Region I, Philippines
# Their paper reports one-way travel time in bands (Table 2, n = 633) and the grade mix (Grade 6 = 351, Grade 10 = 282). We (1) convert their bands to daily round-trip minutes with the same midpoint method, and (2) apply **our model's predicted group means** to their grade mix. This is an illustrative comparison, not a run of the trained model on their student-level data (which we do not have).

# --- Santiago & Fillone (2026), Table 2: one-way travel time bands ----------
region = pd.DataFrame({
    "band": ["<10", "11-15", "16-30", "31-40", "41-50", "51-60", ">60"],
    "count": [339, 174, 80, 22, 8, 6, 4],
    "mid_oneway": [5.0, 13.0, 23.0, 35.5, 45.5, 55.5, 65.0]})      # 65 is an assumed midpoint for ">60"
N = region["count"].sum()
region["daily"] = 2 * region["mid_oneway"]
region["daily_capped"] = 2 * region["mid_oneway"].clip(upper=25)       # cap one-way at 25 min like our study

mean_open   = np.average(region["daily"], weights=region["count"])
mean_capped = np.average(region["daily_capped"], weights=region["count"])
ext_region  = region.loc[region["mid_oneway"] > 15, "count"].sum() / N * 100   # one-way > 15 min

# --- our model's group predictions applied to their grade mix -----------------
grade_mix = {"Primary": 351, "Secondary": 282}                          # Grade 6 -> primary, Grade 10 -> secondary
pred_mix = sum(calib.loc[k, "predicted"] * v for k, v in grade_mix.items()) / sum(grade_mix.values())

ext_case = 100 * df["Extended"].mean()
print("Region I respondents: %d" % N)
print("Region I mean daily commute: %.2f min (open top) | %.2f min (25-min cap)" % (mean_open, mean_capped))
print("Case-study prediction on Region I grade mix: %.2f min" % pred_mix)
print("Observed CSSPA 2018 mean: %.2f min" % d.mean())
print("Extended share: CSSPA %.1f%% vs Region I %.1f%%" % (ext_case, ext_region))
print(region)


# Table IV — Study design comparison

table4 = pd.DataFrame({
 "Aspect": ["Data period", "Location", "Sample", "Method", "Outcome", "Travel measures", "Performance", "Main finding"],
 "This case study": ["2018", "Ireland and Northern Ireland", "%d valid records" % len(df),
    "Ridge, Random Forest, Gradient Boosting", "Commute duration; extended commute",
    "Duration, mode, departure window", "MAE %.2f min; ROC-AUC %.4f" % (table3.iloc[1, 3], auc[2]),
    "School level is the strongest predictor of duration"],
 "Santiago & Fillone (2026)": ["Nov 2024 - Feb 2025", "Region I, Philippines", "633 (Grades 6 and 10)", "EFA, CFA, SEM",
    "Well-being and school satisfaction", "Travel time and distance", "CFI 0.981; TLI 0.971; RMSEA 0.054",
    "Travel affects well-being mainly through school satisfaction"]})
print(table4.to_string())


# Figure 7 — Comparison of predictions

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
labels = ["CSSPA 2018\nobserved", "Case-study prediction\n(Region I grade mix)", "Region I estimate\n(open top)", "Region I estimate\n(25-min cap)"]
vals = [d.mean(), pred_mix, mean_open, mean_capped]
b = ax[0].bar(labels, vals, color=["#1f4e79", "#a6c0de", "#e69f00", "#f5cf7a"], edgecolor="black")
ax[0].bar_label(b, fmt="%.1f"); ax[0].set(title="(a) Mean daily round-trip commute", ylabel="Minutes per day", ylim=(0, 32))
ax[0].tick_params(axis="x", labelsize=8)
b = ax[1].bar(["CSSPA 2018\n(Ireland)", "Region I 2024-25\n(Philippines)"], [ext_case, ext_region], color=["#1f4e79", "#e69f00"], edgecolor="black")
ax[1].bar_label(b, fmt="%.1f%%"); ax[1].set(title="(b) Students with extended commutes", ylabel="% of students", ylim=(0, 50))
fig.suptitle("Fig. 7  Comparison of CSSPA 2018 and Region I (2024-2025)"); plt.tight_layout(); plt.savefig('outputs/fig7.png', dpi=200); plt.show()


# 10. Notes and limits (read before presenting)
# - The two surveys use different travel-time bands, countries and age groups, so gaps are **approximate** and are not a change over time.
# - The Region I paper uses SEM (well-being), not prediction, so the comparison covers observed travel time and reported effects, not model accuracy.
# - Midpoints (including the assumed 65 min for ">60") are choices made here, not values reported by the original authors.
# - If `USING_SYNTHETIC` is `True`, replace the data file and rerun before quoting any number.
