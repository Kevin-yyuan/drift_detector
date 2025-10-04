
import click
import pandas as pd
from scipy.stats import ks_2samp

# ANSI escape codes for terminal colors to make the output more readable.
GREEN = '[92m'
RED = '[91m'
RESET = '[0m'

@click.command()
@click.option('--train_path', required=True, type=str, help='Path to the baseline training data CSV.')
@click.option('--live_path', required=True, type=str, help='Path to the live data CSV for drift detection.')
@click.option('--alpha', default=0.05, type=float, help='Significance level for the statistical test.')
def drift_detector(train_path, live_path, alpha):
    """
    Detects data drift between two CSV files using the Kolmogorov-Smirnov (KS) test.
    
    The KS test is a non-parametric test that compares the cumulative distributions of two
    data samples. It is sensitive to differences in both location and shape of the empirical
    cumulative distribution functions of the two samples.
    """
    try:
        # Load the training and live datasets into pandas DataFrames.
        train_df = pd.read_csv(train_path)
        live_df = pd.read_csv(live_path)
    except FileNotFoundError as e:
        # Handle cases where one or both of the file paths are incorrect.
        print(f"{RED}Error: {e}{RESET}")
        return

    # Identify the numerical columns present in both DataFrames.
    # This ensures that we only compare features that exist in both datasets.
    train_cols = set(train_df.select_dtypes(include=['number']).columns)
    live_cols = set(live_df.select_dtypes(include=['number']).columns)
    common_cols = sorted(list(train_cols.intersection(live_cols)))

    # If no common numerical columns are found, exit the script with an error message.
    if not common_cols:
        print(f"{RED}Error: No common numerical columns found between the two CSV files.{RESET}")
        return

    # Print a header for the report with the file paths and significance level.
    print(f"Comparing '{train_path}' and '{live_path}'")
    print(f"Significance Level (alpha): {alpha}")
    print()

    # Prepare a formatted table for the results.
    print(f"{'Feature':<20} | {'P-Value':<15} | {'Drift Detected?':<15}")
    print("-" * 60)

    overall_drift_detected = False
    results = []

    # Iterate through each common numerical column to perform the KS test.
    for col in common_cols:
        # Perform the two-sample KS test on the column from the training and live data.
        # .dropna() is used to remove any missing values before the test.
        ks_stat, p_value = ks_2samp(train_df[col].dropna(), live_df[col].dropna())

        # Compare the p-value to the significance level (alpha).
        # If the p-value is less than alpha, we reject the null hypothesis that the two
        # distributions are the same, and conclude that drift has been detected.
        if p_value < alpha:
            drift_status = f"{RED}YES{RESET}"
            overall_drift_detected = True
        else:
            drift_status = f"{GREEN}NO{RESET}"

        results.append((col, p_value, drift_status))

    # Print the results for each feature in a formatted table.
    for col, p_value, drift_status in results:
        print(f"{col:<20} | {p_value:<15.6f} | {drift_status}")

    print("-" * 60)

    # Print a final summary of the drift detection results.
    if overall_drift_detected:
        print(f"{RED}Overall Result: Data drift DETECTED. Model retraining may be necessary.{RESET}")
    else:
        print(f"{GREEN}Overall Result: No significant data drift detected.{RESET}")

# Standard entry point for the script.
if __name__ == '__main__':
    drift_detector()
