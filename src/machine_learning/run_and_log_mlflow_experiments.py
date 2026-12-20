import sys
import os
import argparse
from copy import deepcopy
import itertools
import mlflow

from typing import Any, Sequence

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.svm          import SVC
from sklearn.ensemble     import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.metrics import accuracy_score, log_loss

from common.minio_utils import MinioClient
from feature_extractors.constants import FIGHT_ID_COLUMN
from ml_helpers.io import (
    read_dataset_instance_from_minio,
    read_folds_from_dataset_instance,
    read_feature_extractor_from_dataset_instance
)

TRUSTED_TYPES = [
    'feature_extractors.basicPreprocessor.GeneralPreprocessingTransformer',
    'feature_extractors.customLabelEncoder.CustomLabelEncoder',
    'feature_extractors.differenceDataset.DifferenceDatasetTransformer',
    'feature_extractors.dropColumns.DropColumnsTransformer',
    'feature_extractors.minMaxScalerWrapper.MinMaxScalerWrapper',
    'sklearn.tree._tree.Tree',
    'numpy.dtype',
]

# TODO: DO EACH ELEMENT AS A CLASS(USE PYDANTIC)
# WHICH CAN HAVE A GENERATOR METHOD TO YIELD THE AVAILABLE
# EXPERIMENTS.
EXPERIMENTS_HYPERPARAMETERS = [
    (
        LogisticRegression,
        {
            "C": [0.001, 0.01, 0.1, 1.0],
            "max_iter": [1000],
        },
    ),
    (
        SVC,
        {
            "C": [0.1, 1.0],
            "kernel": ["rbf"],
            "gamma": ["scale"],
            "probability": [True],
        },
    ),
    (
        RandomForestClassifier,
        {
            "n_estimators": [300],
            "min_samples_leaf": [10, 30, 100],
            "max_features": ["sqrt", 0.3],
            "random_state": [42],
        },
    ),
    (
        HistGradientBoostingClassifier,
        {
            "learning_rate": [0.03, 0.1],
            "max_iter": [300],
            "max_depth": [3, None],
            "min_samples_leaf": [50, 200],
            "l2_regularization": [1.0],
            "early_stopping": [False],
            "random_state": [42],
        },
    ),
]


class MLflowRunInferencePipelineModel(mlflow.pyfunc.PythonModel):
    def __init__(
        self,
        extractor,
        predictor,
    ):
        self.extractor = deepcopy(extractor)
        self.predictor = deepcopy(predictor)

    def predict(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict = None
    ) -> pd.DataFrame:
        model_input_transformed = self.extractor.transform(model_input)
        model_input_transformed = model_input_transformed.drop(["Fight_ID"], axis=1)

        return self.predictor.predict(
            model_input_transformed            
        )

    def predict_proba(
        self,
        context: Any,
        model_input: pd.DataFrame,
        params: dict = None
    ) -> pd.DataFrame:
        model_input_transformed = self.extractor.transform(model_input)
        model_input_transformed = model_input_transformed.drop(["Fight_ID"], axis=1)

        return self.predictor.predict_proba(
            model_input_transformed            
        )



def main(
    ml_pipeline_run_id: str,
    feature_extractor_name: str,
    experiment_name: str,
) -> int:
    minio_client = MinioClient(
        'minio:9000',
        access_key=os.environ.get('MINIO_USERNAME'),
        secret_key=os.environ.get('MINIO_PASSWORD'),
        secure=False
    )

    bucket_name = os.environ.get("MINIO_ML_TRAINING_DATA_BUCKET_NAME")

    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)

    print(f"ML Pipeline Run ID: {ml_pipeline_run_id}")
    print(f"Feature Extractor Name: {feature_extractor_name}")
    print(f"Experiment Name: {experiment_name}")
    print(f"Experiment ID: {experiment.experiment_id}")
    sys.stdout.flush()

    processed_data_dir_path = os.path.join(ml_pipeline_run_id, feature_extractor_name)

    folds_dir_path = os.path.join(processed_data_dir_path, "splits/")

    all_data = read_dataset_instance_from_minio(
        minio_client,
        bucket_name,
        os.path.join(processed_data_dir_path, "all/")
    )

    all_data = prepare_fold_data_for_experiment(all_data)

    folds = read_folds_from_dataset_instance(
        minio_client,
        bucket_name,
        folds_dir_path
    )

    folds = [prepare_fold_data_for_experiment(fold_data) for fold_data in folds]

    extractor_obj = read_feature_extractor_from_dataset_instance(
        minio_client,
        bucket_name,
        processed_data_dir_path
    )

    for clf_ref, clf_hyperparameters_array in EXPERIMENTS_HYPERPARAMETERS:
        hyperparameters_experiments = [
            dict(zip(clf_hyperparameters_array.keys(), values))
            for values in itertools.product(*clf_hyperparameters_array.values())
        ]

        for curr_hyperparameters in hyperparameters_experiments:
            run_name = __get_clf_str_repr(clf_ref, curr_hyperparameters)
            run_name = f"{feature_extractor_name} + {run_name}"

            with mlflow.start_run(
                run_name=run_name,
                experiment_id=experiment.experiment_id
            ) as parent_run:
                parent_run_id = parent_run.info.run_id

                print(f"Started {run_name} with id {parent_run_id}")

                mlflow.log_params({
                    "feature_extractor": feature_extractor_name,
                    "classifier": clf_ref.__name__,
                })
                sys.stdout.flush()

                fold_experiments_args = [
                    (
                        clf_ref,
                        curr_hyperparameters,
                        experiment.experiment_id,
                        parent_run_id,
                        i+1,
                        fold
                    ) for i, fold in enumerate(folds)
                ]

                results = [run_fold_experiment(*curr_args) for curr_args in fold_experiments_args]

                train_accuracy_scores = [r[0] for r in results]
                val_accuracy_scores = [r[1] for r in results]
                baseline_val_accuracy_scores = [r[2] for r in results]
                val_log_loss_scores = [r[3] for r in results]

                _, _, X_train, _, y_train, _ = all_data

                clf_object = clf_ref(**curr_hyperparameters)
                clf_object.fit(X_train, y_train)

                mlflow.sklearn.log_model(
                    sk_model=MLflowRunInferencePipelineModel(
                        extractor=extractor_obj,
                        predictor=clf_object,
                    ), 
                    name="inference_pipeline", 
                    serialization_format="cloudpickle",
                )

                mlflow.log_metric("mean_train_accuracy", np.mean(train_accuracy_scores))
                mlflow.log_metric("std_train_accuracy", np.std(train_accuracy_scores))
                mlflow.log_metric("mean_val_accuracy", np.mean(val_accuracy_scores))
                mlflow.log_metric("std_val_accuracy", np.std(val_accuracy_scores))
                mlflow.log_metric("mean_baseline_val_accuracy", np.mean(baseline_val_accuracy_scores))
                mlflow.log_metric("mean_val_log_loss", np.mean(val_log_loss_scores))
                mlflow.log_metric("std_val_log_loss", np.std(val_log_loss_scores))

    return 0


def __get_clf_str_repr(clf_ref, clf_kwargs):
    arg_list_repr = ', '.join([f"{k}={v}" for k, v in clf_kwargs.items()])

    return f"{clf_ref.__name__}({arg_list_repr})"


def prepare_fold_data_for_experiment(
    fold_data: dict[str, pd.DataFrame],
) -> tuple[
        pd.Series,
        pd.Series,
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        pd.Series
    ]:
    X_train = fold_data["X_train"]
    X_test = fold_data["X_test"]
    y_train = fold_data["y_train"]
    y_test = fold_data["y_test"]

    ids_train = X_train[FIGHT_ID_COLUMN]
    ids_test = X_test[FIGHT_ID_COLUMN] if X_test is not None else None

    X_train = X_train.drop(FIGHT_ID_COLUMN, axis=1)
    X_test = X_test.drop(FIGHT_ID_COLUMN, axis=1) if X_test is not None else None

    y_train = y_train["Result"]
    y_test = y_test["Result"] if y_test is not None else None

    return ids_train, ids_test, X_train, X_test, y_train, y_test


def log_detailed_results(
    ids: Sequence[str],
    actual_labels: Sequence[str | int | float],
    predicted_labels: Sequence[str | int | float],
    file_path_in_run: str,
) -> None:
    detailed_df = pd.DataFrame(
        zip(list(ids), list(actual_labels), list(predicted_labels), strict=True),
        columns=["Fight_ID", "Actual Result", "Predicted Result"]
    )

    detailed_df_content = detailed_df.to_csv(index=False)

    mlflow.log_text(
        detailed_df_content,
        artifact_file=file_path_in_run
    )

    return


# TODO: MAKE PYDANTIC CLASSES
def run_fold_experiment(
    clf_ref,
    clf_experiment_hyperparameters: dict[str, any],
    experiment_id: str,
    parent_run_id: str,
    fold_id: int,
    fold: tuple[
        pd.Series,
        pd.Series,
        pd.DataFrame,
        pd.DataFrame,
        pd.Series,
        pd.Series
    ],
) -> tuple[float, float, float, float]:
    clf_object = clf_ref(**clf_experiment_hyperparameters)

    with mlflow.start_run(
        run_name=f"fold_{fold_id}",
        experiment_id=experiment_id,
        parent_run_id=parent_run_id,
        nested=True
    ):
        train_ids, test_ids, X_train, X_test, y_train, y_test = fold

        clf_object.fit(X_train, y_train)
        train_predictions = clf_object.predict(X_train)
        test_predictions = clf_object.predict(X_test)

        train_accuracy = accuracy_score(y_train, train_predictions)
        val_accuracy = accuracy_score(y_test, test_predictions)

        baseline_val_accuracy = y_test.value_counts(normalize=True).max()

        # Results that do not exist in the train side(e.g. no draws) have
        # no predicted probability, so they can not be scored
        known_labels_mask = y_test.isin(clf_object.classes_).to_numpy()
        val_log_loss = log_loss(
            y_test[known_labels_mask],
            clf_object.predict_proba(X_test[known_labels_mask]),
            labels=clf_object.classes_
        )

        log_detailed_results(
            train_ids,
            y_train,
            train_predictions,
            "train.csv"
        )

        log_detailed_results(
            test_ids,
            y_test,
            test_predictions,
            "test.csv"
        )

        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("val_accuracy", val_accuracy)
        mlflow.log_metric("baseline_val_accuracy", baseline_val_accuracy)
        mlflow.log_metric("val_log_loss", val_log_loss)

    return train_accuracy, val_accuracy, baseline_val_accuracy, val_log_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--ml_pipeline_run_id", "-v", help="Machine Learning Pipeline Run ID")
    parser.add_argument("--feature_extractor_name", "-f", help="Feature Extractor Dir Name")
    parser.add_argument("--experiment_name", "-e", help="MLflow Experiment Name")
    args = parser.parse_args()

    main(
        args.ml_pipeline_run_id, 
        args.feature_extractor_name, 
        args.experiment_name
    )
