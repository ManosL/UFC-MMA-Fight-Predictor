import argparse
import mlflow
from mlflow.entities import Run


REQUIRED_METRICS = [
    "mean_val_accuracy",
    "std_val_accuracy",
    "mean_baseline_val_accuracy",
    "mean_val_log_loss",
]


def compute_val_accuracy_lift(metrics: dict[str, float]) -> float:
    return metrics["mean_val_accuracy"] - metrics["mean_baseline_val_accuracy"]


def should_replace_best_run(
    current_best_run: Run,
    candidate_for_best_run: Run,
) -> bool:
    current_best_run_metrics = current_best_run.data.metrics
    candidate_for_best_run_metrics = candidate_for_best_run.data.metrics

    # A run logged before these metrics existed can not be compared
    if not all(metric in current_best_run_metrics for metric in REQUIRED_METRICS):
        return True

    current_best_run_lift = compute_val_accuracy_lift(current_best_run_metrics)
    candidate_for_best_run_lift = compute_val_accuracy_lift(candidate_for_best_run_metrics)

    # Differences smaller than the variation across the folds are treated as
    # noise. In that case, in either direction, the run with the more
    # reliable probabilities(lower log loss) wins.
    margin = max(
        current_best_run_metrics["std_val_accuracy"],
        candidate_for_best_run_metrics["std_val_accuracy"],
    )

    if abs(candidate_for_best_run_lift - current_best_run_lift) <= margin:
        return candidate_for_best_run_metrics["mean_val_log_loss"] < current_best_run_metrics["mean_val_log_loss"]

    return candidate_for_best_run_lift > current_best_run_lift


def main(
    experiment_name: str,
) -> str:
    experiment_runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        filter_string="attribute.status = 'FINISHED' AND tags.mlflow.parentRunId IS NULL",
        output_format='list'
    )

    best_run = experiment_runs[0]

    for run in experiment_runs[1:]:
        if should_replace_best_run(best_run, run):
            best_run = run

    return best_run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--experiment_name", "-e", help="MLflow Experiment Name")
    args = parser.parse_args()

    main(args.experiment_name)
