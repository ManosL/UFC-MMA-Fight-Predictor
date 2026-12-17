## Overview

In this README, I will explain how the ML Pipeline works and provide the necessary instructions to run it, inspect its results in MLflow and use the Predictor App.

## How the ML Pipeline Works

The ML Pipeline is the `ml_pipeline` DAG, which takes the data from the serving views and ends up with a deployed model that the Predictor App can use. The workflow is shown below:

![ML Pipeline](../../images/dags/ml_pipeline-graph.png)

### Writing & Splitting the Training Data

The first step reads the **ML_Fights** serving view and writes the whole dataset into the ML training data bucket in MinIO. Then, it splits the data into folds using a `TimeSeriesSplit` over the unique fight dates and writes each split next to the whole dataset, under the same run ID.

The splits are time-based because in reality we want to predict future fights using only the fights that happened before them. A random split would let the model train on fights that happened after the ones it is validated on, which gives an optimistic picture of its performance. Also, I split on dates and not on rows in order to keep all the fights of an event in the same side of the split.

### Preprocessing & Feature Engineering

In this step, I build different variants of the dataset, each one produced by a feature extractor. Each feature extractor is an sklearn Pipeline that has the following steps:

1. General preprocessing,
2. Doubling the dataset **(optional)**, where each fight is also added with the fighters swapped and the result inverted, in order for the model to not depend on which corner each fighter is. This is applied only on the train side of each split.
3. Computing the difference between the two fighters' stats **(optional)**, in order to have one feature per stat instead of two.
4. Dropping the columns that are not used as features.
5. Encoding the categorical features.
6. Scaling the features using MinMax scaling.

By combining the two optional steps, we get four possible variants: **GeneralProcessing**, **DoubleDataset**, **DifferenceDataset** and **DoubleDifferenceDataset**. Each extractor is fitted on every split and the resulting datasets are written back to MinIO. The extractor fitted on the whole dataset is also saved, because it will be part of the final inference model.

Finally, this task returns the names of the extractors, which are used to dynamically map the next task, i.e. one experiments task per extractor.

### Running & Logging the Experiments in MLflow

For each feature extractor, this step runs a set of classifiers with a grid search over their hyperparameters and logs everything into MLflow. The mapped tasks run one at a time, because the experiments are too heavy to run them in parallel on a local machine.

Each combination of extractor, classifier and hyperparameters creates a **parent run** that has one **nested run** per fold, where the classifier is trained and validated on that fold. The parent run aggregates the results of its folds and also refits the classifier on the whole dataset, in order to log it along with the fitted extractor as an `inference_pipeline` model. This way, the logged model can directly take the raw matchup data and return a prediction. What exactly is logged in each run is described in [Inspecting Results in MLflow](#inspecting-results-in-mlflow).

### Selecting & Deploying the Best Model

In the last two steps, the pipeline compares all the finished parent runs of the experiment and selects the best one. The selection rule is the following: the run with the highest mean validation accuracy wins, **but** if the improvement is smaller than 0.02, the run with the smaller gap between train and validation accuracy wins instead. The reason for this is that a very small improvement in validation accuracy is not worth a model that overfits more.

Then, the same rule is applied between the best run and the currently deployed model. Only if the new run is better, its model is registered in the MLflow Model Registry as a new version of **ufc_fight_predictor** and gets the **champion** alias, which is the one that the Predictor App uses. This way, rerunning the pipeline can never replace the deployed model with a worse one.

## Prerequisites

Before running anything in this README, you should have done the following:

- Set up and started the infrastructure by following the instructions in [docker/README.md](https://github.com/ManosL/UFC-MMA-Fight-Predictor/blob/master/docker/README.md). This also includes creating `src/machine_learning/streamlit/.streamlit/secrets.toml`, which is required by the Predictor App.
- Populated the warehouse by running the `full_dag` DAG from the [Airflow UI](http://localhost:8080) at least once. Otherwise, the **ML_Fights** view will be empty and the ML Pipeline will have nothing to train on.

## Running the ML Pipeline

The ML Pipeline is the `ml_pipeline` DAG, which can be triggered **only manually** from the [Airflow UI](http://localhost:8080). When you trigger it, you can specify the following parameters:

- `ml_pipeline_run_id`: If you leave it empty, a new ID is generated and the training data are written from scratch. If you set it to the ID of a previous run, the pipeline runs on the data of that run that already exist in MinIO.
- `folds`: The number of folds of the time-based validation (default is 5).
- `mlflow_experiment_name`: The MLflow experiment where the runs will be logged. If you leave it empty, it is the same as the run ID.

If you want to change what the pipeline tries, you should edit the following:

- The classifiers and their hyperparameter grids, which are defined in `EXPERIMENTS_HYPERPARAMETERS` in `run_and_log_mlflow_experiments.py`.
- The dataset variants that are built, which are defined in the `feature_extractors` list in `apply_preprocessing_and_feature_engineering.py`.

WARNING: Each combination of dataset variant, classifier and hyperparameters is trained once per fold, so adding classifiers or hyperparameter values can make the pipeline take a lot more time to complete.

## Inspecting Results in MLflow

After the pipeline finishes, you can inspect its results in the [MLflow UI](http://localhost:5100). In the experiment of the pipeline run, you will find the following:

- **Parent runs**: One per combination of dataset variant, classifier and hyperparameters. These contain the mean and standard deviation of the train and validation accuracy across the folds, which are the metrics used to select the best model, along with the `inference_pipeline` model that the Predictor App can use.
- **Fold runs**: Nested under each parent run, one per fold. These contain the train and validation accuracy of the fold, along with `train.csv` and `test.csv`, which contain the actual and predicted result of each fight. These are useful in order to see in which fights the model fails.

In the **Models** tab, you can find the registered model **ufc_fight_predictor**. The version that has the **champion** alias is the one that is currently deployed and used by the Predictor App.

![MLflow Experiment Runs](../../images/mlflow/experiment_runs.png)

![MLflow Model Registry](../../images/mlflow/model_registry.png)

## Predictor App

The Predictor App starts along with the rest of the infrastructure and is available at [localhost:8501](http://localhost:8501). It uses the **champion** model, so you should run the ML Pipeline at least once before using it. For a description of the app and its limitations, check the [main README](https://github.com/ManosL/UFC-MMA-Fight-Predictor/blob/master/README.md#predictor-app).

## Notes

- The ML Pipeline is based on the experiments of the first version of this project, which are described in `Machine_Learning_Report.pdf`.
