import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
plt.style.use("dark_background")
WINE = "purple"
OTHER = "#8c8c8c"
TEAL = "#8dd3c7"
os.makedirs("figures", exist_ok=True)


def save(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=180)
    plt.close()
    print("saved", name)


import pandas as pd
df = pd.read_csv("personality_data.csv", sep="\t")
mnt_cols = ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
channel_cols = ["NumWebPurchases", "NumCatalogPurchases", "NumStorePurchases"]
raw_cols = [c for c in df.columns if c != "ID"]

clean = df.drop_duplicates(subset=raw_cols)
clean = clean.dropna(subset=["Income"])
clean = clean[clean["Income"] < 600000]
clean = clean[clean["Year_Birth"] >= 1940]
edu_map = {"graduation": "Graduation", "phd": "PhD", "master": "Master", "2n cycle": "2n Cycle", "basic": "Basic"}
clean["Education_clean"] = clean["Education"].str.strip().str.lower().map(edu_map)
marital_map = {"Married": "Married", "Together": "Together", "Single": "Single", "Alone": "Single",
               "Divorced": "Divorced", "Widow": "Widow"}
clean["Marital_clean"] = clean["Marital_Status"].str.strip().map(marital_map)
clean = clean.dropna(subset=["Marital_clean"])
clean = clean[clean[channel_cols].sum(axis=1) > 0]
clean = clean.copy()
clean["Age"] = 2014 - clean["Year_Birth"]
clean["TotalSpend"] = clean[mnt_cols].sum(axis=1)
clean["WineShare"] = clean["MntWines"] / clean["TotalSpend"]
clean["TotalPurchases"] = clean[channel_cols].sum(axis=1)
clean["CampaignsAccepted"] = clean[[f"AcceptedCmp{i}" for i in range(1, 6)]].sum(axis=1)
print("customers after cleaning:", len(clean))


implausible = ((clean["NumWebPurchases"] > 11) | (clean["NumCatalogPurchases"] > 11)
               | (clean["NumDealsPurchases"] > clean["TotalPurchases"]))
model_data = clean[~implausible & (clean["Income"] < 150000)].copy()
print("customers used for modeling:", len(model_data))


DEMOGRAPHICS = ["Income", "Age", "Kidhome", "Teenhome"]
CATEGORICAL = ["Education_clean", "Marital_clean"]
X = model_data[DEMOGRAPHICS + CATEGORICAL]
y = model_data["MntWines"]
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


import numpy as np
data = clean.copy()
data["Band"] = (data["Income"] // 10000 * 10000).clip(upper=100000)
bands = data.groupby("Band").agg(wine=("MntWines", "sum"), total=("TotalSpend", "sum"), n=("MntWines", "size"))
bands["share"] = 100 * bands["wine"] / bands["total"]
pooled = 100 * clean["MntWines"].sum() / clean["TotalSpend"].sum()
x = np.arange(len(bands))
plt.figure(figsize=(10, 5))
plt.title("Wine's share of spending by income band")
plt.plot(x, bands["share"], color=WINE, marker="o", linewidth=2)
for xi, v in zip(x, bands["share"]):
    plt.text(xi, v + 2, f"{v:.0f}%", ha="center")
plt.axhline(pooled, color="limegreen", linestyle="--", label=f"All customers = {pooled:.1f}%")
plt.xticks(x, [f"{b // 1000:.0f}k{'+' if b == 100000 else ''}\nn={n}" for b, n in zip(bands.index, bands["n"])], fontsize=8)
plt.xlabel("Yearly household income band (start of band) and number of customers")
plt.ylabel("Wine share of all spending in the band (%)")
plt.ylim(0, 72)
plt.grid(axis="y")
plt.legend(loc="lower right")
save("figure03_wine_share_by_income_band")


pretty = {"Income": "Income", "Age": "Age", "Kidhome": "Young kids at home", "Teenhome": "Teens at home",
          "Recency": "Days since last purchase", "NumDealsPurchases": "Discount purchases",
          "NumWebPurchases": "Web purchases", "NumCatalogPurchases": "Catalogue purchases",
          "NumStorePurchases": "Store purchases", "NumWebVisitsMonth": "Web visits / month",
          "CampaignsAccepted": "Campaigns accepted (1-5)"}
pearson = clean[list(pretty) + ["MntWines"]].corr(numeric_only=True)["MntWines"].drop("MntWines").sort_values()
yy = np.arange(len(pearson))
plt.figure(figsize=(9, 6))
plt.title("Pearson correlation of customer features with wine spending")
plt.barh(yy, pearson, height=0.6, color=WINE)
for yi, r in zip(yy, pearson):
    plt.text(r + (0.02 if r >= 0 else -0.02), yi, f"{r:.2f}", va="center", ha="left" if r >= 0 else "right")
plt.yticks(yy, [pretty[f] for f in pearson.index])
plt.axvline(0, color="white", linewidth=0.8)
plt.xlim(-0.8, 1)
plt.xlabel("Pearson r")
plt.grid(axis="x")
save("figure05_pearson_correlations")


from sklearn.linear_model import LinearRegression
inc_k = clean[["Income"]] / 1000
fit = LinearRegression().fit(inc_k, clean["MntWines"])
slope = fit.coef_[0]
r = clean[["Income", "MntWines"]].corr().loc["Income", "MntWines"]
line_x = np.linspace(0, inc_k["Income"].max(), 100).reshape(-1, 1)
plt.figure(figsize=(9, 5.6))
plt.title("Wine spending vs. yearly household income")
plt.scatter(inc_k["Income"], clean["MntWines"], s=10, alpha=0.5, color=WINE)
plt.plot(line_x, fit.predict(pd.DataFrame(line_x, columns=["Income"])), color="limegreen", linewidth=2, label="Least-squares fit")
plt.text(0.01, 0.98, f"slope = {slope:.1f} per 1,000 income\nr = {r:.2f},  R² = {r ** 2:.2f}", transform=plt.gca().transAxes,
         va="top", bbox=dict(boxstyle="round,pad=0.3", fc="black", ec="white"))
plt.xlabel("Yearly household income (thousands)")
plt.ylabel("Wine spending over 2 years")
plt.grid()
plt.legend(loc="lower right")
save("figure06_wine_vs_income")


from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
def polynomial_model(degree):
    prep = ColumnTransformer([("num", make_pipeline(StandardScaler(), PolynomialFeatures(degree, include_bias=False)), DEMOGRAPHICS),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return make_pipeline(prep, LinearRegression())


degrees = [1, 2, 3, 4]
train_r2, test_r2 = [], []
for d in degrees:
    m = polynomial_model(d).fit(X_train, y_train)
    train_r2.append(m.score(X_train, y_train))
    test_r2.append(m.score(X_test, y_test))
x = np.arange(len(degrees))
plt.figure(figsize=(10, 5))
plt.title("Train vs. test R² by polynomial degree, demographics only")
plt.bar(x - 0.2, train_r2, 0.4, color=WINE, label="Train")
plt.bar(x + 0.2, test_r2, 0.4, color=TEAL, label="Test")
for xi, tr, te in zip(x, train_r2, test_r2):
    plt.text(xi - 0.2, tr + 0.01, f"{tr:.2f}", ha="center", fontsize=9)
    plt.text(xi + 0.2, te + 0.01, f"{te:.2f}", ha="center", fontsize=9)
plt.xticks(x, [f"Demographics\ndegree {d}" for d in degrees])
plt.ylabel("R²")
plt.ylim(0, 1)
plt.grid(axis="y")
plt.legend()
save("figure07_train_vs_test_by_degree")


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import r2_score, mean_squared_error
BUYER_CUTOFF = 24


def two_part_prep():
    return ColumnTransformer([("income", make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False)), ["Income"]),
                              ("num", make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False)), DEMOGRAPHICS),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


class TwoPartModel:
    def fit(self, X, y):
        is_buyer = (y > BUYER_CUTOFF).astype(int)
        self.buyer = make_pipeline(two_part_prep(), LogisticRegression(max_iter=5000)).fit(X, is_buyer)
        self.amount = make_pipeline(two_part_prep(), LinearRegression()).fit(X[is_buyer == 1], y[is_buyer == 1])
        return self

    def predict(self, X):
        return self.buyer.predict_proba(X)[:, 1] * np.clip(self.amount.predict(X), 0, None)


def predicted_vs_actual(pred, title, subtitle, name):
    plt.figure(figsize=(7.5, 5.4))
    plt.suptitle(title)
    plt.title(subtitle)
    plt.scatter(y_test, pred, s=16, alpha=0.6, color=WINE)
    plt.plot([0, 1500], [0, 1500], color="white", linestyle="--", linewidth=1, label="Perfect prediction")
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.text(0.03, 0.95, f"test R² = {r2_score(y_test, pred):.2f}\nRMSE = {np.sqrt(mean_squared_error(y_test, pred)):.0f}",
             transform=plt.gca().transAxes, va="top", bbox=dict(boxstyle="round,pad=0.3", fc="black", ec="white"))
    plt.xlabel("Actual wine spending over 2 years")
    plt.ylabel("Predicted wine spending")
    plt.grid()
    plt.legend(loc="lower right")
    save(name)


two_part = TwoPartModel().fit(X_train, y_train)
two_part_test_r2 = r2_score(y_test, two_part.predict(X_test))
predicted_vs_actual(two_part.predict(X_test), "Two-part polynomial model: predicted vs. actual wine spending, test set",
                    "Demographics only", "figure08_two_part_predicted_vs_actual")


from sklearn.neural_network import MLPRegressor
nn_prep = lambda: ColumnTransformer([("num", StandardScaler(), DEMOGRAPHICS), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
ARCHITECTURES = [(16,), (32,), (64, 32), (128, 64, 32)]
SEEDS = [0, 1, 2, 3, 4]
nn_rows, loss_curves, nn_pred = [], {}, None
for size in ARCHITECTURES:
    tr, te = [], []
    for seed in SEEDS:

        net = make_pipeline(nn_prep(), MLPRegressor(hidden_layer_sizes=size, activation="relu", solver="adam",
                                                    max_iter=2000, random_state=seed)).fit(X_train, y_train)
        tr.append(net.score(X_train, y_train))
        te.append(net.score(X_test, y_test))
        if seed == 0:
            loss_curves[size] = net[-1].loss_curve_
            if size == (64, 32):
                nn_pred = net.predict(X_test)
    nn_rows.append({"train": np.median(tr), "test": np.median(te), "lo": min(te), "hi": max(te)})
nn = pd.DataFrame(nn_rows)


x = np.arange(len(ARCHITECTURES))
fig, ax = plt.subplots(figsize=(9, 5))
fig.suptitle("Neural network train vs. test R² by architecture, demographics only (median of 5 seeds)")
ax.bar(x - 0.2, nn["train"], 0.4, color=WINE, label="Train")
ax.bar(x + 0.2, nn["test"], 0.4, color=TEAL, label="Test")
ax.errorbar(x + 0.2, nn["test"], yerr=[nn["test"] - nn["lo"], nn["hi"] - nn["test"]], fmt="none", ecolor="white",
            capsize=4, label="Test, range of 5 seeds")
for xi, (tr, te, hi) in enumerate(zip(nn["train"], nn["test"], nn["hi"])):
    ax.text(xi - 0.2, tr + 0.02, f"{tr:.2f}", ha="center", fontsize=9)
    ax.text(xi + 0.2, hi + 0.02, f"{te:.2f}", ha="center", fontsize=9)
ax.axhline(two_part_test_r2, color="limegreen", linestyle="--", label="Two-part polynomial, test")
ax.set_xticks(x)
ax.set_xticklabels([str(s) for s in ARCHITECTURES])
ax.set_xlabel("hidden_layer_sizes")
ax.set_title(f"Two-part polynomial test R² = {two_part_test_r2:.2f}")
ax.set_ylabel("R²")
ax.set_ylim(0, 0.85)
ax.grid(axis="y")
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4)
plt.tight_layout(rect=(0, 0.07, 1, 1))
plt.savefig("figures/figure09_nn_train_vs_test.png", dpi=180)
plt.close()
print("saved figure09_nn_train_vs_test")


plt.figure(figsize=(9, 5))
plt.title("Neural network training loss by architecture, demographics only (seed 0)")
for size, color, style in zip(ARCHITECTURES, ["#e0b0e0", "#c070c0", "#a040a0", WINE], ["-", "--", "-.", ":"]):
    plt.plot(loss_curves[size], color=color, linewidth=2.2, linestyle=style, label=str(size))
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Training loss (log scale)")
plt.grid()
plt.legend(title="hidden_layer_sizes")
save("figure21_nn_loss_curves")


predicted_vs_actual(nn_pred, "Neural network: predicted vs. actual wine spending, test set",
                    "Demographics only, hidden_layer_sizes = (64, 32)", "figure22_nn_predicted_vs_actual")


q1, q3 = model_data["MntWines"].quantile([0.25, 0.75])
ends = model_data[(model_data["MntWines"] >= q3) | (model_data["MntWines"] <= q1)]
is_high = (ends["MntWines"] >= q3).astype(int)
Xa, Xb, ya, yb = train_test_split(ends[DEMOGRAPHICS + CATEGORICAL], is_high, test_size=0.2, random_state=42, stratify=is_high)
logit = make_pipeline(ColumnTransformer([("num", StandardScaler(), DEMOGRAPHICS), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]),
                      LogisticRegression(max_iter=1000)).fit(Xa, ya)
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(yb, logit.predict(Xb))
import seaborn as sns
correct = cm[0, 0] + cm[1, 1]
plt.figure(figsize=(6, 5))
plt.title(f"Test set: {correct} of {cm.sum()} correct ({correct / cm.sum():.0%})")
sns.heatmap([[1, 0], [0, 1]], annot=cm, fmt="d", cmap=["#2a2a2a", WINE], cbar=False, linewidths=1.5, linecolor="white",
            annot_kws={"fontsize": 28, "fontweight": "bold"},
            xticklabels=["Predicted low", "Predicted high"], yticklabels=["Actual low", "Actual high"])
save("figure10_confusion_matrix")


cats = {"Wine": "MntWines", "Meat": "MntMeatProducts", "Gold": "MntGoldProds", "Fish": "MntFishProducts",
        "Sweets": "MntSweetProducts", "Fruit": "MntFruits"}
totals = clean[list(cats.values())].sum()
share = (totals / totals.sum() * 100).values
wine = clean["MntWines"].sort_values(ascending=False).values
n = len(wine)
groups = [wine[i * n // 4:(i + 1) * n // 4] for i in range(4)]
q_share = [g.sum() / wine.sum() * 100 for g in groups]
q_labels = [f"Top 25%\n({groups[0].min()}+)", f"Next 25%\n({groups[1].min()}-{groups[1].max()})",
            f"Next 25%\n({groups[2].min()}-{groups[2].max()})", f"Bottom 25%\n({groups[3].max()} or less)"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Wine is half of what these customers spend, and a quarter of buyers bring in two thirds of it")
yy = np.arange(len(cats))[::-1]
ax1.barh(yy, share, color=[WINE] + [OTHER] * 5)
for yi, v in zip(yy, share):
    ax1.text(v + 1, yi, f"{v:.1f}%", va="center")
ax1.set_yticks(yy)
ax1.set_yticklabels(cats.keys())
ax1.set_xlim(0, 60)
ax1.set_xlabel("Share of all two-year spending (%)")
ax1.set_title("Spending by category")
ax1.grid(axis="x")
x = np.arange(4)
ax2.bar(x, q_share, color=[WINE, WINE, OTHER, OTHER])
for xi, v in zip(x, q_share):
    ax2.text(xi, v + 1.5, f"{v:.0f}%", ha="center")
ax2.set_xticks(x)
ax2.set_xticklabels(q_labels)
ax2.set_ylim(0, 75)
ax2.set_ylabel("Share of all wine spending (%)")
ax2.set_title("Wine buyers ranked by two-year wine spending")
ax2.grid(axis="y")
save("figure11_share_and_concentration")


data = clean[clean["Income"] < 150000].copy()
inc = data[["Income"]] / 10000
curve = make_pipeline(PolynomialFeatures(3), LinearRegression()).fit(inc, data["MntWines"])
data["above_expected"] = data["MntWines"] - curve.predict(inc)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
fig.suptitle("At the same income, education matters and marital status doesn't")
orders = {"Education_clean": ("Education", ["PhD", "Master", "Basic", "Graduation", "2n Cycle"]),
          "Marital_clean": ("Marital Status", ["Widow", "Divorced", "Together", "Single", "Married"])}
for ax, (col, (title, order)) in zip(axes, orders.items()):
    g = data.groupby(col)["above_expected"].agg(["mean", "std", "count"]).loc[order]
    err = 2 * g["std"] / np.sqrt(g["count"])
    holds_up = g["mean"].abs() > err
    yy = np.arange(len(g))[::-1]
    ax.barh(yy, g["mean"], color=[WINE if h else OTHER for h in holds_up])
    ax.errorbar(g["mean"], yy, xerr=err, fmt="none", ecolor="white", capsize=4)
    for yi, m, e in zip(yy, g["mean"], err):
        ax.text(105, yi, f"{m:+.0f} ± {e:.0f}", va="center")
    ax.axvline(0, color="white", linewidth=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{k} (n={c})" for k, c in zip(order, g["count"])])
    ax.set_title(title)
    ax.set_xlim(-110, 150)
    ax.set_xlabel("Two-year wine spending above / below what income predicts")
    ax.grid(axis="x")
plt.figtext(0.5, 0.01, "Purple = difference bigger than its margin of error (about ±2 standard errors). 2,023 customers with incomes under 150k.",
            ha="center", fontsize=9)
plt.tight_layout(rect=(0, 0.04, 1, 1))
plt.savefig("figures/figure12_income_adjusted_education_marital.png", dpi=180)
plt.close()
print("saved figure12_income_adjusted_education_marital")


data = clean.copy()
labels = ["<20k", "20-30k", "30-40k", "40-50k", "50-60k", "60-70k", "70-80k", "80-90k", "90k+"]
data["band"] = pd.cut(data["Income"], [0, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, np.inf], labels=labels, right=False)
med = data.groupby("band", observed=True)["MntWines"].agg(["median", "count"])
x = np.arange(len(med))
plt.figure(figsize=(10, 5.2))
plt.title("Wine buying takes off between 40k and 60k income")
plt.axvspan(2.5, 4.5, color="white", alpha=0.12)
plt.text(3.5, 820, "The jump: 92 → 496", ha="center")
plt.fill_between(x, med["median"], color=WINE, alpha=0.35)
plt.plot(x, med["median"], color=WINE, marker="o", linewidth=3)
for xi, m in enumerate(med["median"]):
    plt.text(xi, m + 25, f"{m:.0f}", ha="center")
plt.xticks(x, [f"{l}\n(n={c})" for l, c in zip(labels, med["count"])])
plt.xlabel("Yearly household income")
plt.ylabel("Median two-year wine spending")
plt.ylim(0, 880)
plt.grid(axis="y")
save("figure13_income_s_curve")


heavy, light = model_data[model_data["MntWines"] >= 508], model_data[model_data["MntWines"] <= 24]
traits = {"Income 60k or more": lambda d: d["Income"] >= 60000,
          "No young kids at home": lambda d: d["Kidhome"] == 0,
          "Accepted a past campaign": lambda d: d["CampaignsAccepted"] > 0}
h = [f(heavy).mean() * 100 for f in traits.values()]
l = [f(light).mean() * 100 for f in traits.values()]
yy = np.arange(len(traits))[::-1]
plt.figure(figsize=(10, 4.2))
plt.title("Heavy and light wine buyers barely overlap on income and young kids")
plt.hlines(yy, l, h, color="white", linewidth=2, alpha=0.6)
plt.scatter(l, yy, s=160, color=OTHER, zorder=3, label=f"Light buyers (bottom 25%, n={len(light)})")
plt.scatter(h, yy, s=160, color=WINE, zorder=3, label=f"Heavy buyers (top 25%, n={len(heavy)})")
for yi, hv, lv in zip(yy, h, l):
    plt.text(hv + 2, yi + 0.18, f"{hv:.0f}%")
    plt.text(lv - 2, yi + 0.18, f"{lv:.0f}%" if lv >= 1 else "<1%", ha="right")
plt.yticks(yy, traits.keys())
plt.xlim(-8, 105)
plt.ylim(-0.6, len(traits) - 0.3)
plt.xlabel("Share of the group (%)")
plt.grid(axis="x")
plt.legend(loc="lower right")
save("figure14_heavy_vs_light_traits")


profile = (model_data["Income"] >= 60000) & (model_data["Kidhome"] == 0)
cust = [profile.mean() * 100, (~profile).mean() * 100]
wine_share = model_data.loc[profile, "MntWines"].sum() / model_data["MntWines"].sum() * 100
spend = [wine_share, 100 - wine_share]
med = [model_data.loc[profile, "MntWines"].median(), model_data.loc[~profile, "MntWines"].median()]
x = np.arange(2)
plt.figure(figsize=(9, 5))
plt.title("A third of customers bring in two thirds of the wine spending")
plt.bar(x - 0.2, [cust[0], spend[0]], 0.4, color=WINE, label=f"60k+ income, no young kids (median wine {med[0]:.0f})")
plt.bar(x + 0.2, [cust[1], spend[1]], 0.4, color=OTHER, label=f"Everyone else (median wine {med[1]:.0f})")
for xi, (a, b) in enumerate(zip([cust[0], spend[0]], [cust[1], spend[1]])):
    plt.text(xi - 0.2, a + 1.5, f"{a:.0f}%", ha="center")
    plt.text(xi + 0.2, b + 1.5, f"{b:.0f}%", ha="center")
plt.xticks(x, ["Share of customers", "Share of all wine spending"])
plt.ylim(0, 85)
plt.ylabel("%")
plt.grid(axis="y")
plt.legend(loc="upper left")
save("figure15_profile_share")


data = clean.copy()
edges = data["Income"].quantile([0, 0.25, 0.5, 0.75, 1]).values
q_names = [f"Lowest 25%\n(up to {edges[1] / 1000:.1f}k)", f"Second 25%\n({edges[1] / 1000:.1f}k-{edges[2] / 1000:.1f}k)",
           f"Third 25%\n({edges[2] / 1000:.1f}k-{edges[3] / 1000:.1f}k)", f"Top 25%\n(over {edges[3] / 1000:.1f}k)"]
data["IncomeQuartile"] = pd.qcut(data["Income"], 4, labels=q_names)
panels = [("Education_clean", "Education", ["Basic", "Graduation", "2n Cycle", "Master", "PhD"],
           ["#f0d0f0", "#e0b0e0", "#c890c8", "#b060b0", WINE], ["", "", "//", "", ""], "figure17_education_within_income"),
          ("Marital_clean", "Marital status", ["Single", "Together", "Married", "Divorced", "Widow"],
           [WINE] * 5, ["", "//", "..", "xx", "\\\\"], "figure18_marital_within_income")]
for col, title, order, colors, hatches, name in panels:
    g = data.groupby(["IncomeQuartile", col], observed=True)["MntWines"].agg(["median", "count"]).unstack(col)
    x = np.arange(4)
    w = 0.16
    plt.figure(figsize=(10, 5.5))
    plt.title(f"Median wine spending by {title.lower()} within income quartiles")
    for k, (grp, color, hatch) in enumerate(zip(order, colors, hatches)):
        vals, counts = g["median"][grp].values, g["count"][grp].values
        plt.bar(x + (k - 2) * w, vals, w, color=color, hatch=hatch, edgecolor="white" if hatch else color, label=grp)
        for xi, v, c in zip(x, vals, counts):
            plt.text(xi + (k - 2) * w, v + 8, f"{v:.0f}{'*' if c < 20 else ''}", ha="center", fontsize=8)
    if (g["count"] < 20).any().any():
        plt.text(0.01, 0.97, "* fewer than 20 customers in the group", transform=plt.gca().transAxes, va="top", fontsize=8)
    plt.xticks(x, q_names)
    plt.xlabel("Yearly household income quartile")
    plt.ylabel("Median wine spending over 2 years")
    plt.grid(axis="y")
    plt.legend(title=title)
    save(name)


data = clean.copy()
data["AgeGroup"] = pd.cut(data["Age"], [0, 39, 54, 200], labels=["Under 40", "40-54", "55+"])
order = ["Single", "Together", "Married", "Divorced", "Widow"]
g = data.groupby(["Marital_clean", "AgeGroup"], observed=True)["MntWines"].agg(["mean", "std", "count"])
x = np.arange(len(order))
plt.figure(figsize=(10, 5.5))
plt.title("Mean wine spending by marital status within age groups")
for k, (age, color) in enumerate(zip(["Under 40", "40-54", "55+"], ["#e0b0e0", "#b060b0", WINE])):
    sub = g.xs(age, level="AgeGroup").loc[order]
    se = sub["std"] / np.sqrt(sub["count"])
    plt.bar(x + (k - 1) * 0.27, sub["mean"], 0.27, yerr=se, capsize=4, ecolor="white", color=color, label=age)
plt.xticks(x, order)
plt.xlabel("Marital status")
plt.ylabel("Mean wine spending over 2 years")
plt.grid(axis="y")
plt.legend(title="Age group", loc="upper left")
save("figure19_marital_within_age")


kept, bad = clean[~implausible], clean[implausible]
rng = np.random.default_rng(0)
plt.figure(figsize=(9, 6))
plt.title("Web vs. catalogue purchases: the 8 implausible records")
plt.scatter(kept["NumWebPurchases"] + rng.uniform(-0.25, 0.25, len(kept)), kept["NumCatalogPurchases"] + rng.uniform(-0.25, 0.25, len(kept)),
            s=10, alpha=0.4, color=WINE, label=f"Customers kept (n = {len(kept)})")
plt.scatter(bad["NumWebPurchases"], bad["NumCatalogPurchases"], s=80, marker="X", color="white", label=f"Implausible records (n = {len(bad)})")
for (wx, cx), cnt in bad.groupby(["NumWebPurchases", "NumCatalogPurchases"]).size().items():
    if cnt > 1:
        plt.text(wx + 0.6, cx, f"{cnt} records", va="center")
plt.axvline(11.5, color="white", linestyle=":", linewidth=1)
plt.axhline(11.5, color="white", linestyle=":", linewidth=1)
plt.text(11.8, 27, "normal counts\nstop at 11", va="top")
plt.xlabel("Web purchases (2 years)")
plt.ylabel("Catalogue purchases (2 years)")
plt.grid()
plt.legend(loc="center right")
save("figure20_implausible_records")

print("done: every figure is in the figures folder")
