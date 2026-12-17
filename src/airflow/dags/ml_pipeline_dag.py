from collections.abc import Sequence
from datetime import datetime, timezone
import os
import secrets
from airflow import DAG
from airflow.sdk import Param
from airflow.utils.task_group import TaskGroup
from airflow.operators.python import PythonVirtualenvOperator, PythonOperator
from airflow.operators.empty import EmptyOperator

MLFLOW_RUNS_TASK_MAX_ACTIVE_TIS = 1

def determine_version_id(param_version_id: str | None) -> str:
    default_version_id = f"{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H_%M_%S_%f')}_{secrets.token_hex(3)}"

    print(f"Resulting Version ID: {param_version_id or default_version_id}")
    return param_version_id or default_version_id


def get_machine_learning_requirements() -> Sequence[str]:
    with open("/opt/airflow/machine_learning/requirements.txt") as f:
        requirements = [l.strip() for l in f.readlines()
                        if not l.strip().startswith("#")]

    return requirements


def write_and_split_training_data_to_minio_venv(ml_pipeline_run_id: str, folds: int,) -> None:
    from write_and_split_training_data_to_minio import main

    main(ml_pipeline_run_id, int(folds))
    return


def apply_preprocessing_and_feature_engineering_venv(
    ml_pipeline_run_id: str,
    mlflow_experiment_name: str
) -> list[dict]:
    from apply_preprocessing_and_feature_engineering import main
    fixed_kwargs = {
        "ml_pipeline_run_id": ml_pipeline_run_id,
        "mlflow_experiment_name": mlflow_experiment_name,
    }

    extractor_names = main(ml_pipeline_run_id)
    return [fixed_kwargs | {"feature_extractor_name": name} for name in extractor_names]


def run_and_log_mlflow_experiments_for_extractor_venv(
    ml_pipeline_run_id: str,
    feature_extractor_name: str,
    mlflow_experiment_name: str,
) -> None:
    from run_and_log_mlflow_experiments import main

    main(ml_pipeline_run_id, feature_extractor_name, mlflow_experiment_name)
    return


def retrieve_best_run_id_venv(
    mlflow_experiment_name: str,
) -> None:
    from retrieve_best_run_id import main

    return main(mlflow_experiment_name)


def deploy_best_model_venv(
    best_run_id: str,
) -> None:
    from deploy_best_model import main

    return main(best_run_id)


with DAG(
    dag_id="ml_pipeline",
    params={
        "ml_pipeline_run_id": Param("", type=["null", "string"]),
        "folds": Param(5, type="integer"),
        "mlflow_experiment_name": Param("", type=["null", "string"]),
    },
    start_date=datetime(2025, 1, 1),
    schedule=None,
    catchup=False,
) as dag:
    ml_requirements = get_machine_learning_requirements()

    start_task = EmptyOperator(task_id="start_ml_pipeline")

    determine_version_id_task = PythonOperator(
        task_id="determine_version_id",
        python_callable=determine_version_id,
        op_kwargs={
            "param_version_id": "{{ params.ml_pipeline_run_id }}"
        }
    )

    write_and_split_training_data_to_minio_task = PythonVirtualenvOperator(
        task_id="write_and_split_training_data_to_minio",
        python_callable=write_and_split_training_data_to_minio_venv,
        op_kwargs={
            "ml_pipeline_run_id": "{{ ti.xcom_pull(task_ids='determine_version_id') or params.ml_pipeline_run_id }}",
            "folds": "{{ params.folds }}"
        },
        requirements=ml_requirements,
        system_site_packages=False,
    )

    apply_preprocessing_and_feature_engineering_task = PythonVirtualenvOperator(
        task_id="apply_preprocessing_and_feature_engineering",
        python_callable=apply_preprocessing_and_feature_engineering_venv,
        op_kwargs={
            "ml_pipeline_run_id": "{{ ti.xcom_pull(task_ids='determine_version_id') or params.ml_pipeline_run_id }}",
            "mlflow_experiment_name": "{{ ti.xcom_pull(task_ids='determine_version_id') or params.mlflow_experiment_name }}"
        },
        requirements=ml_requirements,
        system_site_packages=False,
    )

    run_and_log_mlflow_experiments_task = PythonVirtualenvOperator.partial(
        task_id="run_and_log_mlflow_experiments",
        python_callable=run_and_log_mlflow_experiments_for_extractor_venv,
        requirements=ml_requirements,
        system_site_packages=False,
        max_active_tis_per_dag=MLFLOW_RUNS_TASK_MAX_ACTIVE_TIS,
    ).expand(
        op_kwargs=apply_preprocessing_and_feature_engineering_task.output
    )

    retrieve_best_run_id_task = PythonVirtualenvOperator(
        task_id="retrieve_best_run_id",
        python_callable=retrieve_best_run_id_venv,
        op_kwargs={
            "mlflow_experiment_name": "{{ ti.xcom_pull(task_ids='determine_version_id') or params.mlflow_experiment_name }}"
        },
        requirements=ml_requirements,
        system_site_packages=False,
    )

    deploy_best_model_task = PythonVirtualenvOperator(
        task_id="deploy_best_model",
        python_callable=deploy_best_model_venv,
        op_kwargs={
            "best_run_id": "{{ ti.xcom_pull(task_ids='retrieve_best_run_id') }}"
        },
        requirements=ml_requirements,
        system_site_packages=False,
    )

    end_task = EmptyOperator(task_id="end_processing")

    start_task >> determine_version_id_task >> write_and_split_training_data_to_minio_task
    write_and_split_training_data_to_minio_task >> apply_preprocessing_and_feature_engineering_task
    apply_preprocessing_and_feature_engineering_task >> run_and_log_mlflow_experiments_task
    run_and_log_mlflow_experiments_task >> retrieve_best_run_id_task 
    retrieve_best_run_id_task  >> deploy_best_model_task >> end_task
