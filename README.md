# UFC Data Platform – End-to-End ELT & Machine Learning Pipeline with Airflow

## Overview

This project implements an end-to-end Data Engineering pipeline for UFC fight data that can be used for various downstream cases. The system crawls fight statistics, stores raw data in a data lake, transforms it into a dimensional warehouse using an ELT approach, and exposes it through a serving layer used for analytics and machine learning. The entire infrastructure can be run locally using Docker, making the platform fully reproducible without requiring cloud resources. The pipeline is orchestrated with Airflow and supports both full and incremental loading strategies.

**Tech Stack:**
- Airflow
- Scrapy/Scrapyd
- PostgreSQL
- MinIO
- Docker
- MLflow
- Streamlit
- PowerBI

**Key Concepts:**
- ELT pipeline
- ML Pipeline
- Dimensional modeling
- SCD Type-2
- Incremental loading
- Data lake → warehouse architecture
- Feature Engineering
- Hyperparameter Tuning
- Reporting

## Architecture

The high-level architecture diagram of this repository, can be seen in the below picture:

![High-Level Architecture](images/architecture.png)

The architecture consists of the following stages:

1. The pipeline triggers the crawling spiders using the Scrapyd Server and when the jobs finish, the spiders store the crawled data and the stats into the relevant MinIO buckets. Scrapyd manages spider execution while ScrapydWeb provides a UI for deployment and monitoring.
2. Then a small preprocessing step is performed in Python for tasks that are easier outside SQL (e.g., gender detection).
3. Once raw data are loaded into the landing tables, the pipeline proceeds to execute the necessary SQL Scripts in order to start building the raw layer and then the Data Warehouse and the Serving Views. The Data Model and the two Loading modes will be discussed in the next sections.
4. Then the Data Warehouse Tables and Serving Views are used by the PowerBI Report and the Machine Learning Code, respectively.
5. Finally, the ML Pipeline reads the serving views, writes the training data and its time-based splits into MinIO, applies feature engineering, runs the experiments in MLflow and deploys the best model into the MLflow Model Registry, from where the Streamlit Predictor App loads it.

## Data Model

The below image contains the Data Model for our warehouse:

![Data Model](images/data_model.png)

Following Kimball dimensional modeling approach to create the Data Model, we have the following:

**Business Process**: A UFC Fight that happens on a specific Date between 2 fighters.

**Granularity**: One row per fight that will contain general fight's stats and one row per fight and fighter that will contain fighter's performance in the fight.

**Dimensions**: I created the following Dimension Tables:
- **Result**: The result of the fight(win, lose, draw). In the Fact table this value is based on Fighter's 1 POV.
- **Weight Class**: The weight class of the fight
- **Date**
- **Fight Time Format**: In essence this shows if the fight is 3 or 5 rounds.
- **Method**: Finish method like Submission, TKO etc.
- **Gender**: The Gender of the fighters involved in the fight
- **Fighter**: This dimension contains the Fighter's stats before the fight. Because fighter statistics evolve over time, this dimension table is implemented as a Type-2 Slowly Changing Dimension(SCD2).

**Facts**: I have the two fact tables that are connected with each other because they represent a hierarchy. The reason for this kind of modeling, was because Fighter was a role-playing dimension and this was making stuff in Power BI a lot harder. The fact tables are the following:
- **Fight**: this is a Transactional Fact Table that contains general information and stats of the fight like duration and links with all the aforementioned dimensions, except result because this is stored in the POV of the given fighter, which is why this dimension is linked with the next fact table.
- **Fight_Fighter_Stats**: this is a Transactional Fact Table that contains stats of the fight per fighter like "Significant Strikes Landed" and is linked with the result of the fight(**Result**) dimension.

In general one **Fight** row, relates to two **Fight_Fighter_Stats** because each fight involves exactly two fighters.

## Airflow Orchestration

### Full Workflow

Before jumping to individual components, it's worth to show the pipeline initially in high-level and then jump to the individual components. In this and the subsequent sections I will not dive too deep into the technical aspects. Below is the DAG that is responsible for the whole ELT and virtually corresponds to the architecture I shown previously:

![Full DAG](images/dags/full_dag-graph.png)

This DAG can run in incremental and full load mode. If incremental is specified, then it crawls fights that happened at most before a specific number of dates(default is 15 days). Also, the pipeline **is scheduled to run incrementally every Monday at 9:30AM**. Since UFC events typically occur weekly, this schedule ensures new fights are ingested shortly after they happen.

### Crawling Workflow

The first part of the pipeline is the crawling part. An illustration of the workflow is shown below:

![Crawling DAG](images/dags/crawl_ufcstats_site-graph.png)

Generally, you can see that there are two different paths. The Incremental one and the Full Loading one where each of them crawls the fighters and fights and does a simple validation afterwards in order to not jump to the processing part blindly. In **incremental** mode the spiders run sequentially because fighter crawling depends on the fights retrieved earlier because I retrieve only the fighters involved in the retrieved fights.

Crawling happens in Scrapyd server which along with ScrapydWeb provides a nice UI to deploy and monitor spiders' runs. The data are saved inside a MinIO Bucket which represents our Data Lake solution.

### Initial Processing & Loading to PostGres Workflow

In this workflow, I'm applying any processing, transformation and cleaning step that is much easier to be done via Python than SQL and load the processing data into my PostGres DB's landing tables. The workflow is shown below:

![Initial Processing and Loading](images/dags/initial_processing_and_loading-graph.png)

### Full Warehouse Loading Workflow

If the pipeline runs are not incremental, then, it goes to this workflow which applies SQL scripts to build eventually the warehouse tables. The workflow is the following:

![Warehouse Full Loading](images/dags/warehouse_full_loading-graph.png)

As you can see above, it creates again every table(after dropping it of course) and loads again data to it. Also, it is evident that the loading is structured per layer, which starts from raw layer, then goes to dimensions and finally to create the fact tables.

### Incremental Warehouse Loading Workflow

For incremental runs the Warehouse Loading Workflow is the following:

![Warehouse Incremental Loading](images/dags/warehouse_incremental_loading-graph.png)

In general, I built it again structured per layer but now each task internally runs a MERGE statement in order to only add new entries. Someone might observe that **DIM_Fighter** and the fact tables are not loaded incrementally. This happens because it's harder to make an incremental loading routine for these tables and also because the tables do not have that many data, incremental loading is not faster in this part than full load. Incremental Loading in fact optimizes crawling which takes almost the whole time for the pipeline to run. The rest of the steps are run almost in no time compared to the crawling one.

### Serving Views Creation Workflow

This workflow currently just creates the necessary views that the Machine Learning scripts can read data from them in the format they want it.

![Serving Views Creation](images/dags/serving_views_creation-graph.png)

### ML Pipeline Workflow

This workflow takes the data from the serving views and ends up with a deployed model that the Predictor App can use. Unlike the ELT, this DAG **is not scheduled and it should be triggered manually** after the warehouse is populated. The workflow is shown below:

![ML Pipeline](images/dags/ml_pipeline-graph.png)

In high level, it does the following:

1. Writes the training data into MinIO and splits them into **time-based folds**, in order to validate the models only on fights that happened after the ones they were trained on.
2. Builds different variants of the dataset through feature engineering, e.g. using the difference between the two fighters' stats or adding each fight with the fighters swapped.
3. Runs a grid search over a set of classifiers for each dataset variant and logs every run, along with its metrics and its inference model, into MLflow.
4. Selects the best run and deploys its model to the MLflow Model Registry as the **champion**, **only if** it is better than the currently deployed one.

For a detailed explanation of each step, check [src/machine_learning/README.md](https://github.com/ManosL/UFC-MMA-Fight-Predictor/blob/master/src/machine_learning/README.md#how-the-ml-pipeline-works).

## Reporting

In order to demonstrate a proper usage of my data model apart from the ML Pipeline, I decided to build a report with various dashboards. The following dashboards demonstrate how the warehouse can be used to generate insights on fight outcomes and fighter performance.

### Overview Page

![Overview Report Page](images/reporting/overview.png)

In this page, I demonstrate some simple KPIs and stats like total number of UFC Fights, Events and average fight duration. I also provide the ability through slicers to filter based on year range, weight class, gender, fight time format and fighter. The number of fighters shown is the one that participates to at least 1 UFC Fight. From this page we can derive the following insights:
- 1 of 2 fights ends in a finish,
- UFC seems that started slowly with few events per year. But, from 2009 until 2014 it has conducted more events year after year, until 2014 were it was doing consistently around 40 events in a year.
- If you switch the gender, you can see that 54% of men's fights end in a finish while for women only 36% of their fights ends in a finishing way.
- Men's Lightweight and Welterweight are the ones with the most fights.

### Fighter's Performance Page

![Fighter's Performance Report Page](images/reporting/fighter_performance_analysis.png)

In this page, I demonstrate some stats for the selected fighter, like their Win-Lose-Draw-No Contest record in general and per weight class the fought, how their wins and losses came, their Average Fight Duration in Minutes, their activity level through the years and their win and loss rate through the years.

### Method of Victory Page

![Method of Victory Report Page](images/reporting/finishing_method_analysis.png)

In this report, I analyze around the finishing methods and in fact monitor the finishing rate through the years. Like the Overview report, I also provide slicers in order to analyze across weight class, gender and fight tie format. From this page we can derive the following insights:

- Half of fights that finish before reaching the time limit, are finished in Round 1. If we filter only 5 Round Fights we can see that around 55% of those fights end in rounds 1 or 2.
- After 2010, we can see that finishing rate through the years is around 50%.
- If we use the gender slice, we can see that the most popular method among female fighters is the Submission while for men it is the KO/TKO.
- Men's welterweight seems to be the weight class with most finishers.

## Predictor App

In order to actually use the model, I built a small Streamlit app that runs as the **streamlit** Docker service at [localhost:8501](http://localhost:8501). In the app, the user selects the gender, the weight class and the red and blue corner fighters among the ones that have fought in that or the adjacent weight classes. Then, the app shows a head-to-head comparison of the two fighters' stats and, after the user specifies if it's a title fight and presses **Predict**, it shows the probability of each fighter winning or of a draw.

The app reads the fighters' data from the warehouse and loads the **champion** model from the MLflow Model Registry, which means that it always uses the latest deployed model without any change in the app. Also, it predicts each match-up in both corner orderings and averages the probabilities, so the prediction does not depend on which corner each fighter is selected in. If the ML Pipeline has not run yet, there is no champion and the **Predict** button is disabled.

Some limitations that you should keep in mind:

- Only fighters that have at least one UFC fight in the warehouse are shown, so a fighter who is about to make their UFC debut cannot be selected.
- The fighters' stats are the latest ones in the warehouse. So, if the selected fighters fought recently, you should run the ELT first in order to get an up-to-date prediction.
- Title fights are assumed to be 5 rounds and the rest 3 rounds, which is not always the case(e.g. non-title main events).
- The gender of the fighters is detected during processing and it is prone to error, so some fighters may appear in the wrong gender.
<p align="center">
  <img src="images/predictor_app.png" alt="Predictor App">
</p>

## Running the Project

- To start the Docker Infrastructure and also access the services (Airflow, Scrapyd, MinIO, Postgres, MLflow), check [docker/README.md](https://github.com/ManosL/UFC-MMA-Fight-Predictor/blob/master/docker/README.md).
- In order to run the ML Pipeline and the Predictor App, check [src/machine_learning/README.md](https://github.com/ManosL/UFC-MMA-Fight-Predictor/blob/master/src/machine_learning/README.md).
- For the report, after starting the infrastructure, you should open the **.pbix** file.

## Future Work

### Data Engineering

- Revision Data Model
- Additional features in the warehouse + reflecting them downstream
- Data (Quality) Tests

### Machine Learning

- Optimize performance of ML Pipeline.
- Optimize predictive performance of the resulting ML Model.
- Model Performance monitoring(this will require Data Engineering work also along with building a PowerBI report).
