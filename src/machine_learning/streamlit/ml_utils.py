from dateutil.relativedelta import *
from datetime import datetime
import pandas as pd
import streamlit as st
from typing import Any

REGISTERED_MODEL_NAME = "ufc_fight_predictor"
CHAMPION_MODEL_ALIAS = "champion"


@st.cache_data(ttl=30, show_spinner=False)
def get_champion_model_version() -> str | None:
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    try:
        return MlflowClient().get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            CHAMPION_MODEL_ALIAS,
        ).version
    except MlflowException as e:
        if e.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None

        raise


@st.cache_resource(max_entries=2, show_spinner="Loading prediction model...")
def load_registered_model(version: str) -> Any:
    import mlflow

    return mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version}")


def prepare_model_input(
    fighters_df: pd.DataFrame,
    gender: str,
    weight_class: str,
    is_title_fight: bool,
    red_corner_fighter_id: str,
    blue_corner_fighter_id: str,
) -> dict[str, Any]:
    current_date = datetime.today()

    red_corner_fighter_row_dict = fighters_df[
        fighters_df["Fighter ID"] == red_corner_fighter_id
    ].to_dict(orient="records")[0]

    blue_corner_fighter_row_dict = fighters_df[
        fighters_df["Fighter ID"] == blue_corner_fighter_id
    ].to_dict(orient="records")[0]

    return pd.DataFrame({
        "Fight_ID": "dummy_id",
        "Fight_Date": current_date.strftime('%Y-%m-%d %H:%M:%S'),
        "Gender": gender,
        "Weight_Class": weight_class.lower(),
        "Title_Fight": is_title_fight,
        "Fight_Time_Format": "5Rnd(5-5-5-5-5)" if is_title_fight else "3Rnd(5-5-5)",
        "Fighter_1_ID": red_corner_fighter_row_dict["Fighter ID"],
        "Fighter_1_Name": red_corner_fighter_row_dict["Fighter Name"],
        "Fighter_1_Age": relativedelta(current_date, red_corner_fighter_row_dict["DOB"]).years,
        "Fighter_1_Wins": red_corner_fighter_row_dict["Wins"],
        "Fighter_1_Loses": red_corner_fighter_row_dict["Loses"],
        "Fighter_1_Draws": red_corner_fighter_row_dict["Draws"],
        "Fighter_1_Avg_Time(MINS)": red_corner_fighter_row_dict["Avg.Time(in Mins)"],
        "Fighter_1_Height": red_corner_fighter_row_dict["Height"],
        "Fighter_1_Reach": red_corner_fighter_row_dict["Reach"],
        "Fighter_1_Stance": red_corner_fighter_row_dict["Stance"],
        "Fighter_1_Sign_SLpMin": red_corner_fighter_row_dict["SLpM"],
        "Fighter_1_Str_Acc": red_corner_fighter_row_dict["Str.Acc."],
        "Fighter_1_Sign_SApMin": red_corner_fighter_row_dict["SApM"],
        "Fighter_1_Defense": red_corner_fighter_row_dict["Str. Def."],
        "Fighter_1_Takedown_Avgp15M": red_corner_fighter_row_dict["TD Avg."],
        "Fighter_1_Takedown_Acc": red_corner_fighter_row_dict["TD Acc."],
        "Fighter_1_Takedown_Def": red_corner_fighter_row_dict["TD Def."],
        "Fighter_1_Sub_Avgp15M": red_corner_fighter_row_dict["Sub. Avg."],
        "Fighter_2_ID": blue_corner_fighter_row_dict["Fighter ID"],
        "Fighter_2_Name": blue_corner_fighter_row_dict["Fighter Name"],
        "Fighter_2_Age":  relativedelta(current_date, blue_corner_fighter_row_dict["DOB"]).years,
        "Fighter_2_Wins": blue_corner_fighter_row_dict["Wins"],
        "Fighter_2_Loses": blue_corner_fighter_row_dict["Loses"],
        "Fighter_2_Draws": blue_corner_fighter_row_dict["Draws"],
        "Fighter_2_Avg_Time(MINS)": blue_corner_fighter_row_dict["Avg.Time(in Mins)"],
        "Fighter_2_Height": blue_corner_fighter_row_dict["Height"],
        "Fighter_2_Reach": blue_corner_fighter_row_dict["Reach"],
        "Fighter_2_Stance": blue_corner_fighter_row_dict["Stance"],
        "Fighter_2_Sign_SLpMin": blue_corner_fighter_row_dict["SLpM"],
        "Fighter_2_Str_Acc": blue_corner_fighter_row_dict["Str.Acc."],
        "Fighter_2_Sign_SApMin": blue_corner_fighter_row_dict["SApM"],
        "Fighter_2_Defense": blue_corner_fighter_row_dict["Str. Def."],
        "Fighter_2_Takedown_Avgp15M": blue_corner_fighter_row_dict["TD Avg."],
        "Fighter_2_Takedown_Acc": blue_corner_fighter_row_dict["TD Acc."],
        "Fighter_2_Takedown_Def": blue_corner_fighter_row_dict["TD Def."],
        "Fighter_2_Sub_Avgp15M": blue_corner_fighter_row_dict["Sub. Avg."],
    }, index=[0])


def get_registered_model_and_predict(
    model,
    model_input: pd.DataFrame,
    reversed_model_input: pd.DataFrame,
    red_corner_fighter_name: str,
    blue_corner_fighter_name: str,
) -> pd.DataFrame:
    classes = list(model.predictor.classes_)

    # Probabilities from the red corner's POV
    prediction = dict(zip(
        classes,
        model.predict_proba(context=None, model_input=model_input)[0]
    ))

    # Probabilities with the corners swapped, i.e. from the blue corner's POV
    reversed_prediction = dict(zip(
        classes,
        model.predict_proba(context=None, model_input=reversed_model_input)[0]
    ))

    # Averaging both POVs makes the prediction independent of which
    # corner each fighter was selected in
    red_corner_win_prob = (prediction["win"] + reversed_prediction["lose"]) / 2
    blue_corner_win_prob = (prediction["lose"] + reversed_prediction["win"]) / 2
    draw_prob = (prediction.get("draw", 0.0) + reversed_prediction.get("draw", 0.0)) / 2

    returned_prediction = {
        red_corner_fighter_name: f"{red_corner_win_prob * 100:.2f}%",
        "draw": f"{draw_prob * 100:.2f}%",
        blue_corner_fighter_name: f"{blue_corner_win_prob * 100:.2f}%",
    }

    return pd.DataFrame(returned_prediction, index=[0])
