from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import StandardScaler
from matplotlib.widgets import Button
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
RNG_SEED = 42
np.random.seed(RNG_SEED)

# ---------------------------
# Core functions
# ---------------------------

# Numerically stable sigmoid function
def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    z = np.clip(z, -250, 250)
    return 1.0 / (1.0 + np.exp(-z))

# Bernoulli negative log-likelihood with optional L2 regularization
def negative_log_likelihood(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    reg_lambda: float = 0.0,
) -> float:
    m = y.shape[0]
    z = X.dot(theta)
    p = sigmoid(z)
    eps = 1e-15
    p = np.clip(p, eps, 1 - eps)
    nll = -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) / m
    if reg_lambda and reg_lambda > 0:
        nll += (reg_lambda / (2.0 * m)) * np.sum(theta[1:] ** 2)
    return float(nll)

# Analytic gradient of the NLL with optional L2 regularization
def grad_negative_log_likelihood(
    theta: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    reg_lambda: float = 0.0,
) -> np.ndarray:
    m = y.shape[0]
    p = sigmoid(X.dot(theta))
    grad = - (X.T.dot(y - p)) / m
    if reg_lambda and reg_lambda > 0:
        reg = np.concatenate([[0.0], (reg_lambda / m) * theta[1:]])
        grad += reg
    return grad

# Optimization function with loss history tracking
def optimize_mle(
    X: np.ndarray,
    y: np.ndarray,
    initial_theta: Optional[np.ndarray] = None,
    reg_lambda: float = 0.0,
    method: str = "L-BFGS-B",
    maxiter: int = 400,
) -> Tuple[np.ndarray, List[float], dict]:
    n_features = X.shape[1]
    theta = initial_theta if initial_theta is not None else np.zeros(n_features)
    loss_history: List[float] = []
    loss_history.append(negative_log_likelihood(theta, X, y, reg_lambda))

    # callback to record loss each iteration
    def record_loss(theta_k):
        loss_history.append(negative_log_likelihood(theta_k, X, y, reg_lambda))

    # Set optimization options
    options = {"maxiter": maxiter, "disp": False}

    # Run optimization
    result = minimize(
        fun=lambda th, X_, y_, lam: negative_log_likelihood(th, X_, y_, lam),
        x0=theta,
        args=(X, y, reg_lambda),
        method=method,
        jac=lambda th, X_, y_, lam: grad_negative_log_likelihood(th, X_, y_, lam),
        callback=record_loss,
        options=options,
    )

    # Log optimization result
    if not result.success:
        logging.warning("Optimizer did not converge: %s", result.message)
    else:
        logging.info("Optimizer converged in %d iterations.", len(loss_history) - 1)

    return result.x, loss_history, result

# Expected revenue calculation
def calculate_expected_revenue(probabilities: np.ndarray, average_cart_value: float) -> Tuple[np.ndarray, float]:
    """Per-session expected revenue and cohort total expected revenue."""
    expected_revenues = probabilities * average_cart_value
    total_expected_revenue = float(np.sum(expected_revenues))
    return expected_revenues, total_expected_revenue


# ---------------------------
# Data loading & preprocessing
# ---------------------------

# Load UCI Online Shoppers dataset
def load_real_uci_data(url: Optional[str] = None) -> Optional[pd.DataFrame]:
    if url is None:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv"
    logging.info("Loading dataset from: %s", url)
    try:
        df = pd.read_csv(url)
        logging.info("Dataset loaded: %d rows, %d columns", df.shape[0], df.shape[1])
    except Exception as e:
        logging.error("Failed to load dataset: %s", e)
        return None
    return df

# Prepare feature matrix and target vector. Validate columns, handle missing values, and scale features.
def prepare_feature_matrix(
    df: pd.DataFrame,
    feature_col: str = "ProductRelated_Duration",
    target_col: str = "Revenue",
    scaler: Optional[StandardScaler] = None,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    if feature_col not in df.columns or target_col not in df.columns:
        raise KeyError(f"Required columns not found in DataFrame: {feature_col}, {target_col}")

    df_sub = df[[feature_col, target_col]].copy()
    initial_rows = df_sub.shape[0]
    df_sub = df_sub.dropna()
    dropped = initial_rows - df_sub.shape[0]
    if dropped > 0:
        logging.info("Dropped %d rows with missing values in selected columns.", dropped)

    X_raw = df_sub[feature_col].astype(float).to_numpy().reshape(-1, 1)
    y = df_sub[target_col].astype(int).to_numpy()

    if scaler is None:
        scaler = StandardScaler()
        scaler.fit(X_raw)
    X_scaled = scaler.transform(X_raw)

    X_design = np.hstack([np.ones((X_scaled.shape[0], 1)), X_scaled])

    return X_design, y, scaler

# Interactive plotting function with Previous/Next buttons
def interactive_plots(
    X_raw_seconds: np.ndarray,
    X_scaled: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    loss_history: List[float],
    avg_cart_value: float,
    scaler: StandardScaler,
):
    sns.set_theme(style="whitegrid")

    # Prepare smooth line data for the plots
    X_plot_scaled = np.linspace(X_scaled.min(), X_scaled.max(), 500)
    X_plot_mat = np.c_[np.ones(len(X_plot_scaled)), X_plot_scaled]
    y_plot_prob = sigmoid(np.dot(X_plot_mat, theta))
    X_plot_real_seconds = scaler.inverse_transform(X_plot_scaled.reshape(-1, 1)).ravel()
    expected_rev_curve = y_plot_prob * avg_cart_value
    iterations = list(range(len(loss_history)))

    # Compute final probabilities for ROC
    final_probabilities = sigmoid(np.dot(np.c_[np.ones(len(X_scaled)), X_scaled], theta))
    fpr, tpr, thresholds = roc_curve(y, final_probabilities)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(10, 6))
    plt.subplots_adjust(bottom=0.2)

    # Plot functions
    def plot_convergence(ax_local):
        ax_local.plot(iterations, loss_history, marker='o', color='purple', linewidth=2)
        ax_local.set_title('Optimization Convergence (NLL)')
        ax_local.set_xlabel('Iteration')
        ax_local.set_ylabel('Negative Log-Likelihood Loss')

    def plot_probability(ax_local):
        ax_local.scatter(X_raw_seconds, y, alpha=0.12, color='blue', label='Actual Visits')
        ax_local.plot(X_plot_real_seconds, y_plot_prob, color='red', linewidth=3, label='MLE Probability')
        ax_local.set_title('Purchase Probability vs. Duration')
        ax_local.set_xlabel('Product Related Duration (Seconds)')
        ax_local.set_ylabel('Probability of Purchase')
        ax_local.set_xlim(0, min(10000, X_raw_seconds.max() * 1.05))
        ax_local.legend()

    def plot_revenue(ax_local):
        ax_local.plot(X_plot_real_seconds, expected_rev_curve, color='green', linewidth=3)
        ax_local.fill_between(X_plot_real_seconds, expected_rev_curve, color='green', alpha=0.2)
        ax_local.set_title(f'Expected Revenue Curve (Avg Cart = ${avg_cart_value:.2f})')
        ax_local.set_xlabel('Product Related Duration (Seconds)')
        ax_local.set_ylabel('Expected Value ($)')
        ax_local.set_xlim(0, min(10000, X_raw_seconds.max() * 1.05))

    def plot_roc(ax_local):
        ax_local.plot(fpr, tpr, color='darkorange', linewidth=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
        ax_local.plot([0, 1], [0, 1], color='navy', linewidth=2, linestyle='--')
        ax_local.set_title('Receiver Operating Characteristic (ROC)')
        ax_local.set_xlabel('False Positive Rate')
        ax_local.set_ylabel('True Positive Rate')
        ax_local.set_xlim([0.0, 1.0])
        ax_local.set_ylim([0.0, 1.05])
        ax_local.legend(loc="lower right")

    plot_funcs = [plot_convergence, plot_probability, plot_revenue, plot_roc]
    state = {"idx": 0}

    # Update function to redraw the current plot
    def update_plot():
        ax.clear()
        plot_funcs[state["idx"]](ax)
        fig.canvas.draw_idle()

    # Button handler Next
    def next_plot(event):
        state["idx"] = (state["idx"] + 1) % len(plot_funcs)
        update_plot()

    # Button handler Previous
    def prev_plot(event):
        state["idx"] = (state["idx"] - 1) % len(plot_funcs)
        update_plot()

    # Create Button Axes
    axprev = plt.axes((0.7, 0.05, 0.1, 0.075))
    axnext = plt.axes((0.81, 0.05, 0.1, 0.075))

    # Initialize Buttons
    bnext = Button(axnext, 'Next')
    bnext.on_clicked(next_plot)
    bprev = Button(axprev, 'Previous')
    bprev.on_clicked(prev_plot)

    # Draw the first plot
    update_plot()
    plt.show()


# ---------------------------
# Main Initialization and Execution 
# ---------------------------

def main():
    df = load_real_uci_data()
    if df is None:
        logging.error("No data available. Exiting.")
        return

    try:
        X_design, y, scaler = prepare_feature_matrix(df, feature_col="ProductRelated_Duration", target_col="Revenue")
    except KeyError as e:
        logging.error("Data preparation error: %s", e)
        return

    X_scaled_only = X_design[:, 1].reshape(-1, 1)
    X_raw_seconds = scaler.inverse_transform(X_scaled_only).ravel()

    reg_lambda = 1e-3 
    method = "L-BFGS-B"  
    maxiter = 400

    logging.info("Starting MLE optimization (method=%s, reg_lambda=%g)...", method, reg_lambda)
    initial_theta = np.zeros(X_design.shape[1])

    optimal_theta, loss_history, result = optimize_mle(
        X_design, y, initial_theta=initial_theta, reg_lambda=reg_lambda, method=method, maxiter=maxiter
    )

    logging.info("Optimal parameters (scaled): Bias = %.6f, Weight = %.6f", optimal_theta[0], optimal_theta[1])

    final_probabilities = sigmoid(np.dot(X_design, optimal_theta))
    AVG_CART_VALUE = 75.00
    ind_revenue, total_revenue = calculate_expected_revenue(final_probabilities, AVG_CART_VALUE)
    logging.info("Total expected revenue from cohort: $%0.2f", total_revenue)

    print("\nModel summary:")
    print(f"  Bias (theta0): {optimal_theta[0]:.6f}")
    print(f"  Weight (theta1): {optimal_theta[1]:.6f}")
    print(f"  Final NLL: {loss_history[-1]:.6f}")

    fpr, tpr, _ = roc_curve(y, final_probabilities)
    roc_auc = auc(fpr, tpr)
    print(f"  ROC AUC: {roc_auc:.4f}")

    try:
        interactive_plots(X_raw_seconds, X_scaled_only.ravel(), y, optimal_theta, loss_history, AVG_CART_VALUE, scaler)
    except Exception as e:
        logging.error("Plotting failed: %s", e)


if __name__ == "__main__":
    main()