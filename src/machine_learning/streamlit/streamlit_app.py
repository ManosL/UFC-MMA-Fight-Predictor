import streamlit as st

from plot_utils import prepare_h2h_df, display_h2h
from ml_utils import (
    get_champion_model_version,
    get_registered_model_and_predict,
    load_registered_model,
    prepare_model_input,
)

genders: list[str] = ["Men", "Women"]

mma_weight_classes: list[str] = [
    'Atomweight', 'Strawweight', 'Flyweight', 'Bantamweight', 'Featherweight', 
    'Lightweight', 'Welterweight', 'Middleweight', 
    'Light Heavyweight', 'Heavyweight'
]

st.set_page_config(
    page_title="UFC Fights Predictor",
)
st.title("UFC Fights Predictor", text_alignment="center")

selected_gender = st.selectbox(
    "Select Gender",
    genders,
    index=None,
    placeholder=None,
)

selected_weight_class = st.selectbox(
    "Select Weight Class",
    mma_weight_classes[2:] if selected_gender == "Men" else mma_weight_classes[:5],
    index=None,
    placeholder=None,
)

if selected_gender and selected_weight_class:
    conn = st.connection("warehouse", type="sql")
    query_gender = "female" if selected_gender == "Women" else "male"

    min_weight_class_index = max(mma_weight_classes.index(selected_weight_class) - 1, 0)
    max_weight_class_index = min(mma_weight_classes.index(selected_weight_class) + 2, len(mma_weight_classes))

    query_weight_classes = [
        f"'{weight_class}'".upper()
        for weight_class in mma_weight_classes[min_weight_class_index:max_weight_class_index]
    ]

    # Perform query.
    query_string = f'''
        SELECT DISTINCT ml_fighters.*
        FROM 
            "ML_Fighters" ml_fighters
            INNER JOIN "ML_Fights" ml_fights ON
                ml_fighters."Fighter ID" IN (ml_fights."Fighter_1_ID", ml_fights."Fighter_2_ID")
        WHERE UPPER("Weight_Class") IN ({",".join(query_weight_classes)}) AND
        ml_fighters."Gender" = '{query_gender}'
    '''
    fighters_data = conn.query(query_string, ttl="10m")
    fighter_names = fighters_data.set_index("Fighter ID")["Fighter Name"].to_dict()

    col1, col2 = st.columns(2)

    with col1:
        selected_red_corner_fighter_id = st.selectbox(
            "Select Red Corner",
            options=fighters_data["Fighter ID"].unique(),
            format_func=lambda fighter_id: fighter_names[fighter_id],
            index=None,
            placeholder=None,
        )

    with col2:
        selected_blue_corner_fighter_id = st.selectbox(
            "Select Blue Corner",
            options=fighters_data["Fighter ID"].unique(),
            format_func=lambda fighter_id: fighter_names[fighter_id],
            index=None,
            placeholder=None,
        )

    if selected_blue_corner_fighter_id and selected_red_corner_fighter_id:
        selected_red_corner_fighter_name = fighter_names[selected_red_corner_fighter_id]
        selected_blue_corner_fighter_name = fighter_names[selected_blue_corner_fighter_id]
    
        if selected_red_corner_fighter_id == selected_blue_corner_fighter_id:
            st.write("Invalid Selection:", selected_red_corner_fighter_name, "vs", selected_blue_corner_fighter_name)
        else:
            h2h_df = prepare_h2h_df(fighters_data, selected_red_corner_fighter_id, selected_blue_corner_fighter_id)
            display_h2h(h2h_df, selected_red_corner_fighter_name, selected_blue_corner_fighter_name) 

            col1, col2 = st.columns(2)

            with col1:
                subcol1, subcol2 = st.columns(2, vertical_alignment="center")

                with subcol1:
                    st.write("Is Title Fight:")

                with subcol2:
                    is_title_fight = st.checkbox("Is Title Fight", label_visibility="collapsed", on_change="ignore")

            model_version = get_champion_model_version()
            help_msg = (
                "The pipeline has not run yet, so no predictor has been deployed"
                if model_version is None else None
            )

            predict_clicked = col2.button(
                "Predict",
                disabled=model_version is None,
                help=help_msg,
            )
            if predict_clicked and model_version is not None:
                model = load_registered_model(model_version)
                model_input = prepare_model_input(
                    fighters_data, 
                    query_gender, 
                    selected_weight_class, 
                    is_title_fight,
                    selected_red_corner_fighter_id, 
                    selected_blue_corner_fighter_id
                )

                reversed_model_input = prepare_model_input(
                    fighters_data, 
                    query_gender, 
                    selected_weight_class, 
                    is_title_fight,
                    selected_blue_corner_fighter_id,
                    selected_red_corner_fighter_id
                )

                st.dataframe(
                    get_registered_model_and_predict(
                        model,
                        model_input,
                        reversed_model_input,
                        selected_red_corner_fighter_name,
                        selected_blue_corner_fighter_name
                    ),
                    hide_index=True,
                )
