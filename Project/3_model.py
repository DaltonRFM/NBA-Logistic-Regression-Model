"""Step 3: train on older seasons, test on newer ones, compare with baselines."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["elo_diff", "form_diff", "rest_diff", "b2b_diff"]
WARMUP = ["2018-19"]              # Elo is still learning who is good
TEST = ["2024-25", "2025-26"]     # don't tune anything on these


def main():
    games = pd.read_csv("data/games.csv")
    games = games[~games["SEASON"].isin(WARMUP)]
    is_test = games["SEASON"].isin(TEST)
    train, test = games[~is_test], games[is_test]
    print(f"Train: {len(train)} games   Test: {len(test)} games\n")

    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(train[FEATURES], train["home_win"])

    y = test["home_win"]
    predictions = {
        "Home-win rate": np.full(len(test), train["home_win"].mean()),
        "Elo only": test["elo_prob"].to_numpy(),
        "Logistic": model.predict_proba(test[FEATURES])[:, 1],
    }
    print(f"{'Model':<15}{'Accuracy':>10}{'Log loss':>10}{'Brier':>10}")
    for name, p in predictions.items():
        print(f"{name:<15}{accuracy_score(y, p > 0.5):>10.3f}"
              f"{log_loss(y, p):>10.4f}{brier_score_loss(y, p):>10.4f}")

    print("\nCoefficients (effect of a 1-standard-deviation change):")
    for name, c in zip(FEATURES, model[-1].coef_[0]):
        print(f"  {name:<10}{c:+.3f}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for name in ["Elo only", "Logistic"]:
        actual, predicted = calibration_curve(
            y, predictions[name], n_bins=10, strategy="quantile")
        ax.plot(predicted, actual, "o-", label=name)
    ax.set(xlabel="Predicted home win probability",
           ylabel="Actual home win rate", title="Calibration on test seasons")
    ax.legend()
    fig.savefig("data/calibration.png", dpi=150, bbox_inches="tight")
    print("\nSaved data/calibration.png")


if __name__ == "__main__":
    main()