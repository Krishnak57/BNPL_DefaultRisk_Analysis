"""Shared figure style so every chart uses the same color for the same model."""
import matplotlib as mpl

# Fixed categorical order (color follows the model, never its rank)
COLORS = {
    "Logistic Regression": "#257de0",            # blue
    "Decision Tree": "#f47230",                  # orange
    "Random Forest": "#00b894",                  # aqua
    "SVM (RBF)": "#f2a600",                      # yellow
    "Gradient Boosting (benchmark)": "#ee7fac",  # magenta
}
SHORT = {"Logistic Regression": "LR", "Decision Tree": "DT", "Random Forest": "RF",
         "SVM (RBF)": "SVM", "Gradient Boosting (benchmark)": "GB (benchmark)"}
TEXT = "#191919"
MUTED = "#666666"


def apply_style():
    mpl.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 2.0, "savefig.bbox": "tight",
    })
