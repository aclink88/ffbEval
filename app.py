"""
Streamlit Web Dashboard for Fantasy Football Evaluation
Run via: .\.venv\Scripts\streamlit.exe run app.py
"""

import sys
import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data")
SIGNALS_PATH = os.path.join(DATA_DIR, "player_valuation_signals.csv")

@st.cache_data
def load_data(file_mtime: float):
    if not os.path.exists(SIGNALS_PATH):
        st.error("Valuation data file not found! Please run 04_generate_buy_sell_signals.py.")
        st.stop()
    df = pd.read_csv(SIGNALS_PATH, low_memory=False)
    if 'player_display_name' not in df.columns:
        df['player_display_name'] = df['player_name']
    else:
        df['player_display_name'] = df['player_display_name'].fillna(df['player_name'])
    return df

st.set_page_config(
    page_title="Fantasy Football Undervalued Player Engine",
    page_icon="🏈",
    layout="wide"
)

st.sidebar.title("🏈 Valuation Filters")

signals_mtime = os.path.getmtime(SIGNALS_PATH) if os.path.exists(SIGNALS_PATH) else 0.0
df = load_data(signals_mtime)

seasons = sorted(df['season'].unique(), reverse=True)
selected_season = st.sidebar.selectbox("Select Season", seasons)

season_df = df[df['season'] == selected_season]
weeks = sorted(season_df['week'].unique(), reverse=True)

# Default to the latest week with at least 8 teams played (avoids defaulting to a 2-team TNF partial slate on Friday/Saturday)
default_week_idx = 0
for idx, w in enumerate(weeks):
    if season_df[season_df['week'] == w]['recent_team'].nunique() >= 8:
        default_week_idx = idx
        break

selected_week = st.sidebar.selectbox("Select Week", weeks, index=default_week_idx)

positions = ["ALL", "WR", "RB", "TE", "QB"]
selected_pos = st.sidebar.selectbox("Position Filter", positions)

signals = [
    "ALL", "FANTASY ALPHA", "ELITE BUY TARGET", "TRUE BUY LOW",
    "HIGH-VALUE PRODUCER", "SOLID STARTER", "TRUE SELL HIGH", "PERPETUAL TRAP"
]
selected_signal = st.sidebar.selectbox("Valuation Signal", signals)

# Filter Dataset (Include Active Players Coming Off a Selected-Week BYE So All 32 Teams Appear Ahead of Next Week)
filtered_df = df[(df['season'] == selected_season) & (df['week'] == selected_week)].copy()

if selected_week > 1 and 'post_bye_opponent_team' in df.columns:
    played_ids = set(filtered_df['player_id'].dropna().unique())
    prev_wk_df = df[(df['season'] == selected_season) & (df['week'] == selected_week - 1)].copy()
    off_bye_df = prev_wk_df[
        (~prev_wk_df['player_id'].isin(played_ids))
        & (prev_wk_df['effective_next_opponent'] == 'BYE')
        & (prev_wk_df['post_bye_opponent_team'].notna())
    ].copy()
    if len(off_bye_df) > 0:
        off_bye_df['effective_next_opponent'] = off_bye_df['post_bye_opponent_team']
        if 'post_bye_dvp_total_adj' in off_bye_df.columns:
            off_bye_df['next_opp_dvp_total_adj'] = off_bye_df['post_bye_dvp_total_adj'].fillna(0.0)
        if 'post_bye_pred_ppr' in off_bye_df.columns:
            off_bye_df['predicted_next_week_ppr'] = off_bye_df['post_bye_pred_ppr']
            off_bye_df['next_week_lineup_projection'] = off_bye_df['post_bye_pred_ppr']
        if 'post_bye_proj_xfp' in off_bye_df.columns:
            off_bye_df['projected_next_week_xfp'] = off_bye_df['post_bye_proj_xfp']
        filtered_df = pd.concat([filtered_df, off_bye_df], ignore_index=True)

if selected_pos != "ALL":
    filtered_df = filtered_df[filtered_df['position'] == selected_pos]

if selected_signal != "ALL":
    filtered_df = filtered_df[filtered_df['valuation_signal'] == selected_signal]

# Header Title
st.title("🏈 Fantasy Football Player Valuation & Trade Target Engine")
st.markdown(f"**Season {selected_season} — Week {selected_week} Analysis**")

# Top KPI Metric Cards
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Players Filtered", len(filtered_df))
col2.metric("Elite & True Buy Lows", len(filtered_df[filtered_df['valuation_signal'].isin(['ELITE BUY TARGET', 'TRUE BUY LOW'])]))
col3.metric("True Sell High Targets", len(filtered_df[filtered_df['valuation_signal'] == 'TRUE SELL HIGH']))
col4.metric("Fantasy Alphas", len(filtered_df[filtered_df['valuation_signal'] == 'FANTASY ALPHA']))

st.divider()

# Ensure DvP and lineup projection columns exist if reading an older CSV
for col_name, default_val in [('effective_next_opponent', 'UNK'), ('next_opp_dvp_total_adj', 0.0)]:
    if col_name not in filtered_df.columns:
        filtered_df[col_name] = default_val
if 'next_week_lineup_projection' not in filtered_df.columns:
    filtered_df['next_week_lineup_projection'] = np.where(
        filtered_df['effective_next_opponent'] == 'BYE', 0.0, filtered_df['predicted_next_week_ppr']
    )

# Tab Navigation
tab1, tab2, tab3 = st.tabs([
    "📊 Interactive Plotly Quadrant Analysis",
    "📋 Position-Filtered Valuation Leaderboard",
    "📈 Individual Player Trend Analysis"
])

with tab1:
    st.subheader("Volume Opportunity vs. Performance Quadrant")
    st.caption("Hover over any dot to see player stats, upcoming DvP matchup adjustment, injury designations, and Bayesian confidence!")
    
    if len(filtered_df) == 0:
        st.warning("No players match the current filter selection.")
    else:
        fig = px.scatter(
            filtered_df,
            x="recent_expected_3wk",
            y="recent_actual_3wk",
            color="valuation_signal",
            symbol="position",
            hover_name="player_display_name",
            hover_data={
                "position": True,
                "recent_team": True,
                "effective_next_opponent": True,
                "next_opp_dvp_total_adj": ":+.2f",
                "recent_expected_3wk": ":.1f",
                "recent_actual_3wk": ":.1f",
                "personal_efficiency_baseline": ":.2f",
                "predicted_next_week_ppr": ":.1f",
                "next_week_lineup_projection": ":.1f",
                "injury_status": True,
                "valuation_signal": True
            },
            labels={
                "recent_expected_3wk": "3-Week Schedule-Adjusted Expected Points (xFP)",
                "recent_actual_3wk": "3-Week Actual PPR Points (Output)",
                "effective_next_opponent": "Next Opponent",
                "next_opp_dvp_total_adj": "Next Opp DvP Boost",
                "predicted_next_week_ppr": "Per-Game Projection (Neutral/Matchup)",
                "next_week_lineup_projection": "Next Week Lineup Projection",
                "valuation_signal": "Valuation Signal",
                "position": "Position",
                "injury_status": "Injury Status"
            },
            title=f"Schedule-Adjusted Opportunity vs. Output ({selected_season} W{selected_week})"
        )
        
        max_val = max(filtered_df['recent_expected_3wk'].max(), filtered_df['recent_actual_3wk'].max()) + 2
        fig.add_trace(
            go.Scatter(
                x=[0, max_val],
                y=[0, max_val],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Parity Line (Expected = Actual)"
            )
        )
        
        fig.update_traces(marker=dict(size=12, opacity=0.85))
        fig.update_layout(
            height=600,
            xaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
            yaxis=dict(gridcolor="rgba(128,128,128,0.2)"),
            legend=dict(orientation="h", yanchor="bottom", y=0.98, xanchor="right", x=1),
            title_x=0.5,
            title_y=0.01,
            title_xanchor="center",
            title_yanchor="bottom",
        )
        
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Valuation Leaderboard (Position & Signal Filtered)")
    
    pos_tab2 = st.multiselect(
        "Refine Positions for Table",
        options=["WR", "RB", "TE", "QB"],
        default=[selected_pos] if selected_pos != "ALL" else ["WR", "RB", "TE", "QB"]
    )
    
    table_df = filtered_df[filtered_df['position'].isin(pos_tab2)].copy()
    
    display_cols = [
        'player_display_name', 'position', 'recent_team', 'effective_next_opponent',
        'next_opp_dvp_total_adj', 'valuation_signal',
        'injury_status', 'predicted_next_week_ppr', 'next_week_lineup_projection',
        'recent_actual_3wk', 'recent_expected_3wk',
        'personal_efficiency_baseline', 'undervalued_index'
    ]
    
    # Ensure injury_status exists
    if 'injury_status' not in table_df.columns:
        table_df['injury_status'] = 'Healthy'
        
    leaderboard = table_df[display_cols].sort_values(by='undervalued_index', ascending=False)
    
    st.dataframe(
        leaderboard.style.format({
            'next_opp_dvp_total_adj': '{:+.2f}',
            'predicted_next_week_ppr': '{:.1f}',
            'next_week_lineup_projection': '{:.1f}',
            'recent_actual_3wk': '{:.1f}',
            'recent_expected_3wk': '{:.1f}',
            'personal_efficiency_baseline': '{:.2f}',
            'undervalued_index': '{:.1f}'
        }),
        use_container_width=True,
        height=500
    )

with tab3:
    st.subheader("Player Season Trajectory & Multi-Player Comparison")
    
    col_p1, col_p2, col_p3 = st.columns([2, 1, 2])
    with col_p1:
        player_season = st.selectbox("Select Season to Inspect", seasons, index=seasons.index(selected_season))
    with col_p2:
        pos_filter_tab3 = st.selectbox("Filter Player Pool by Position", ["ALL", "WR", "RB", "TE", "QB"], index=0)
        
    season_pool_df = df[df['season'] == player_season]
    if pos_filter_tab3 != "ALL":
        season_pool_df = season_pool_df[season_pool_df['position'] == pos_filter_tab3]
        
    # Build unique player options keyed by unique GSIS player_id to prevent any name collisions
    latest_player_meta = (
        season_pool_df.sort_values('week')
        .groupby('player_id', as_index=False)
        .last()[['player_id', 'player_display_name', 'position', 'recent_team']]
        .sort_values('player_display_name')
    )
    player_label_to_id = {
        f"{row['player_display_name']} ({row['position']} - {row['recent_team']})": row['player_id']
        for _, row in latest_player_meta.iterrows()
    }
    all_player_labels = list(player_label_to_id.keys())
    default_players = [all_player_labels[0]] if len(all_player_labels) > 0 else []
    
    with col_p1:
        selected_players = st.multiselect(
            "Select Player(s) to Compare",
            options=all_player_labels,
            default=default_players
        )
    with col_p3:
        selected_metrics = st.multiselect(
            "Metrics to Display on Chart",
            options=["Actual PPR Points", "Expected Fantasy Points (xFP)", "Model Prediction"],
            default=["Actual PPR Points", "Expected Fantasy Points (xFP)", "Model Prediction"]
        )
    
    if len(selected_players) == 0:
        st.info("Please select at least one player above to display their trajectory.")
    elif len(selected_metrics) == 0:
        st.info("Please select at least one metric to display on the chart.")
    else:
        fig2 = go.Figure()
        player_palette = [
            "#1f77b4", "#d62728", "#2ca02c", "#9467bd",
            "#ff7f0e", "#17becf", "#e377c2", "#bcbd22"
        ]
        is_multi = len(selected_players) > 1
        comparison_rows = []
        
        # Determine latest completed full-slate week in player_season to detect teams coming off a BYE
        p_season_df = df[df['season'] == player_season]
        p_season_weeks = sorted(p_season_df['week'].unique(), reverse=True)
        latest_full_week = p_season_weeks[0] if len(p_season_weeks) > 0 else 1
        for w_cand in p_season_weeks:
            if p_season_df[p_season_df['week'] == w_cand]['recent_team'].nunique() >= 8:
                latest_full_week = int(w_cand)
                break
        
        for idx, p_label in enumerate(selected_players):
            p_id = player_label_to_id[p_label]
            p_df = df[(df['player_id'] == p_id) & (df['season'] == player_season)].sort_values(by='week')
            if len(p_df) == 0:
                continue
                
            p_name = str(p_df['player_display_name'].iloc[-1])
            latest_row = p_df.iloc[-1].copy()
            base_color = player_palette[idx % len(player_palette)]
            
            last_played_week = int(p_df['week'].iloc[-1])
            coming_off_bye = (
                last_played_week == latest_full_week - 1
                and 'effective_next_opponent' in p_df.columns
                and str(latest_row['effective_next_opponent']) == 'BYE'
                and 'post_bye_opponent_team' in p_df.columns
                and pd.notna(latest_row['post_bye_opponent_team'])
            )
            
            if coming_off_bye:
                next_target_week = last_played_week + 2
                upcoming_xfp = float(latest_row['post_bye_proj_xfp']) if 'post_bye_proj_xfp' in p_df.columns else float(latest_row['recent_expected_3wk'])
                upcoming_pred = float(latest_row['post_bye_pred_ppr']) if 'post_bye_pred_ppr' in p_df.columns else float(latest_row['predicted_next_week_ppr'])
                latest_row['effective_next_opponent'] = latest_row['post_bye_opponent_team']
                if 'post_bye_dvp_total_adj' in p_df.columns:
                    latest_row['next_opp_dvp_total_adj'] = float(latest_row['post_bye_dvp_total_adj'])
                latest_row['predicted_next_week_ppr'] = upcoming_pred
                latest_row['projected_next_week_xfp'] = upcoming_xfp
            else:
                next_target_week = last_played_week + 1
                if 'projected_next_week_xfp' in p_df.columns:
                    upcoming_xfp = float(latest_row['projected_next_week_xfp'])
                else:
                    next_xfp_boost = float(latest_row['next_opp_dvp_xfp_adj']) if 'next_opp_dvp_xfp_adj' in p_df.columns else 0.0
                    upcoming_xfp = max(0.0, float(latest_row['recent_expected_3wk']) + next_xfp_boost)
                upcoming_pred = float(latest_row['predicted_next_week_ppr'])
                
            comparison_rows.append(latest_row)
                
            # 1. Actual PPR Points (Completed Weeks)
            if "Actual PPR Points" in selected_metrics:
                fig2.add_trace(go.Scatter(
                    x=p_df['week'],
                    y=p_df['fantasy_points_ppr'],
                    mode='lines+markers',
                    name=f"{p_name} — Actual PPR" if is_multi else "Actual PPR Points",
                    legendgroup=p_name,
                    line=dict(color=base_color if is_multi else 'royalblue', width=3, dash='solid'),
                    marker=dict(size=8, symbol='circle')
                ))
            
            # 2. Expected Fantasy Points (xFP): Realized xFP + Projected Pre-Game xFP for Next Target Week
            if "Expected Fantasy Points (xFP)" in selected_metrics:
                x_xfp = list(p_df['week']) + [next_target_week]
                y_xfp = list(p_df['expected_fantasy_points_ppr']) + [upcoming_xfp]
                
                fig2.add_trace(go.Scatter(
                    x=x_xfp,
                    y=y_xfp,
                    mode='lines+markers',
                    name=f"{p_name} — Expected (xFP)" if is_multi else "Expected Fantasy Points (xFP)",
                    legendgroup=p_name,
                    line=dict(color=base_color if is_multi else 'firebrick', width=2, dash='dash'),
                    marker=dict(size=8, symbol='diamond')
                ))
            
            # 3. Model PPR Prediction: Pre-Week 1 Prior + Target-Week Aligned + Next Target Week
            if "Model Prediction" in selected_metrics:
                x_pred = list(p_df['week'].iloc[1:]) + [next_target_week]
                y_pred = list(p_df['predicted_next_week_ppr'].iloc[:-1]) + [upcoming_pred]
                if 'pre_week1_pred_ppr' in p_df.columns and pd.notna(p_df['pre_week1_pred_ppr'].iloc[0]):
                    x_pred = [int(p_df['week'].iloc[0])] + x_pred
                    y_pred = [float(p_df['pre_week1_pred_ppr'].iloc[0])] + y_pred
                
                fig2.add_trace(go.Scatter(
                    x=x_pred,
                    y=y_pred,
                    mode='lines+markers',
                    name=f"{p_name} — Model Pred" if is_multi else "Model Prediction (Target Week Aligned)",
                    legendgroup=p_name,
                    line=dict(color=base_color if is_multi else 'forestgreen', width=2, dash='dot'),
                    marker=dict(size=8, symbol='square')
                ))
        
        title_str = (
            f"Multi-Player Comparison ({ ', '.join(selected_players) }) — {player_season}"
            if is_multi else
            f"{selected_players[0]} — Weekly Performance vs. Opportunity ({player_season})"
        )
        
        fig2.update_layout(
            title=title_str,
            xaxis_title="Week Number",
            yaxis_title="PPR Fantasy Points",
            height=500,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        
        st.plotly_chart(fig2, use_container_width=True)
        
        if len(comparison_rows) > 0:
            st.markdown("#### 📋 Selected Player(s) Head-to-Head Summary (Latest Week in Season)")
            comp_df = pd.DataFrame(comparison_rows)
            if 'projected_next_week_xfp' not in comp_df.columns:
                comp_df['projected_next_week_xfp'] = comp_df['recent_expected_3wk']
            if 'injury_status' not in comp_df.columns:
                comp_df['injury_status'] = 'Healthy'
                
            summary_cols = [
                'player_display_name', 'position', 'recent_team', 'week',
                'effective_next_opponent', 'next_opp_dvp_total_adj',
                'valuation_signal', 'predicted_next_week_ppr', 'projected_next_week_xfp',
                'recent_actual_3wk', 'recent_expected_3wk',
                'personal_efficiency_baseline', 'undervalued_index'
            ]
            valid_summary_cols = [c for c in summary_cols if c in comp_df.columns]
            comp_display = comp_df[valid_summary_cols].sort_values(by='undervalued_index', ascending=False)
            
            st.dataframe(
                comp_display.style.format({
                    'next_opp_dvp_total_adj': '{:+.2f}',
                    'predicted_next_week_ppr': '{:.1f}',
                    'projected_next_week_xfp': '{:.1f}',
                    'recent_actual_3wk': '{:.1f}',
                    'recent_expected_3wk': '{:.1f}',
                    'personal_efficiency_baseline': '{:.2f}',
                    'undervalued_index': '{:.1f}'
                }),
                use_container_width=True
            )
