import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Display-only renames, the underlying column names stay as they are
STAT_DISPLAY_NAMES = {
    "Loses": "Losses",
}

# Stats stored as fractions in [0, 1] that should be shown as percentages
PERCENTAGE_STATS = [
    "Str.Acc.",
    "Str. Def.",
    "TD Acc.",
    "TD Def.",
]


def format_stat_value(stat: str, value: float) -> str:
    if pd.isna(value):
        return "-"

    if stat in PERCENTAGE_STATS:
        return f"{value * 100:.0f}%"

    if float(value).is_integer():
        return f"{int(value)}"

    return f"{value:.2f}"


def prepare_h2h_df(
    df: pd.DataFrame,
    fighter_1_id: str,
    fighter_2_id: str,
) -> pd.DataFrame:

    excluded_columns = [
        "Fighter ID",
        "Fighter Name",
        "Gender",
        "Stance",
        "DOB",
    ]

    stats = [
        col for col in df.select_dtypes(include="number").columns
        if col not in excluded_columns
    ]

    fighter_1 = df.loc[
        df["Fighter ID"] == fighter_1_id, stats
    ].iloc[0]

    fighter_2 = df.loc[
        df["Fighter ID"] == fighter_2_id, stats
    ].iloc[0]

    return pd.DataFrame({
        "stat": stats,
        "fighter_1": fighter_1.to_numpy(),
        "fighter_2": fighter_2.to_numpy(),
    })


def display_h2h(
    df: pd.DataFrame,
    fighter_1_name: str,
    fighter_2_name: str,
) -> None:
    df = df.copy()

    # Normalize each stat independently, preserving relative differences.
    max_values = df[["fighter_1", "fighter_2"]].abs().max(axis=1)
    max_values = max_values.replace(0, 1)

    df["f1_scaled"] = -df["fighter_1"].abs() / max_values * 100
    df["f2_scaled"] = df["fighter_2"].abs() / max_values * 100

    df["f1_text"] = [format_stat_value(s, v) for s, v in zip(df["stat"], df["fighter_1"])]
    df["f2_text"] = [format_stat_value(s, v) for s, v in zip(df["stat"], df["fighter_2"])]
    df["stat_label"] = df["stat"].replace(STAT_DISPLAY_NAMES)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=df["stat_label"],
        x=df["f1_scaled"],
        orientation="h",
        name=fighter_1_name,
        marker_color="red",
        text=df["f1_text"],
        textposition="outside",
        customdata=df["f1_text"],
        hovertemplate="%{y}: %{customdata}<extra></extra>",
        cliponaxis=False,
    ))

    fig.add_trace(go.Bar(
        y=df["stat_label"],
        x=df["f2_scaled"],
        orientation="h",
        name=fighter_2_name,
        marker_color="blue",
        text=df["f2_text"],
        textposition="outside",
        customdata=df["f2_text"],
        hovertemplate="%{y}: %{customdata}<extra></extra>",
        cliponaxis=False,
    ))

    fig.update_layout(
        barmode="relative",
        title="Fighter Head-to-Head Comparison",
        height=max(350, len(df) * 55 + 120),
        xaxis=dict(
            range=[-140, 140],
            visible=False,
            zeroline=True,
            zerolinecolor="gray",
        ),
        yaxis=dict(
            autorange="reversed",
            title=None,
        ),
        bargap=0.45,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
        ),
        margin=dict(l=130, r=35, t=90, b=20),
    )

    st.plotly_chart(fig, width="stretch")
