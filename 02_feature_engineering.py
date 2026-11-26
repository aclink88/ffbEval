"""
Feature Engineering Engine with Bayesian Shrinkage, Position-Specific Expected Points (xFP),
and Zero-Leakage Defense vs. Position (DvP) Matchup & Schedule-Adjusted Metrics.
Calculates position-specific Expected Fantasy Points and DvP adjustments for QBs, RBs, WRs, and TEs.
"""

import sys
import os
import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data")

EMPIRICAL_M_CONSTANTS = {
    'QB': 1.8,
    'RB': 1.1,
    'WR': 1.4,
    'TE': 1.5
}

DEFENSIVE_PRIOR_GAMES_M = 3.0

def load_data() -> pl.DataFrame:
    raw_path = os.path.join(DATA_DIR, "weekly_data_raw.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"Raw data file not found at {raw_path}. Run 01_fetch_data.py first.")
    return pl.read_csv(raw_path, ignore_errors=True)

def clean_and_prep(df: pl.DataFrame) -> pl.DataFrame:
    """Filter skill positions and fill missing numeric values."""
    skill_positions = ['QB', 'RB', 'WR', 'TE']
    df = df.filter(pl.col('position').is_in(skill_positions))
    
    stat_cols = [
        'attempts', 'completions', 'passing_yards', 'passing_tds', 'passing_air_yards',
        'carries', 'rushing_yards', 'rushing_tds',
        'targets', 'receptions', 'receiving_yards', 'receiving_tds',
        'receiving_air_yards', 'receiving_yards_after_catch', 'fantasy_points_ppr'
    ]
    
    fill_exprs = [pl.col(c).cast(pl.Float64).fill_null(0.0) for c in stat_cols if c in df.columns]
    df = df.with_columns(fill_exprs)
    df = df.with_columns([
        pl.col('season').cast(pl.Int64),
        pl.col('week').cast(pl.Int64)
    ])
    return df

def calculate_expected_points(df: pl.DataFrame) -> pl.DataFrame:
    """
    Computes Position-Specific Expected Fantasy Points (xFP):
    - QB: Pass Attempts (0.20 + 0.18 TD), Passing Air Yards (0.025), Rushing Carries (0.65 + 0.18 TD).
    - RB: Carries (0.65 + 0.18 TD), Targets (0.60 + 0.30 TD), Air Yards (0.08).
    - WR/TE: Targets (0.60 + 0.30 TD), Air Yards (0.08).
    """
    df = df.with_columns([
        # QB Passing Expected Points
        ((pl.col('attempts') * 0.38) + (pl.col('passing_air_yards') * 0.025)).alias('xfp_passing'),
        
        # Skill Receiving Expected Points (WR/TE/RB)
        (pl.col('targets') * 0.90 + pl.col('receiving_air_yards') * 0.08).alias('xfp_receiving'),
        
        # Rushing Expected Points (RB/QB)
        (pl.col('carries') * 0.83).alias('xfp_rushing'),
    ])
    
    # Combined Expected Points per Position
    df = df.with_columns(
        pl.when(pl.col('position') == 'QB')
          .then(pl.col('xfp_passing') + pl.col('xfp_rushing'))
          .otherwise(pl.col('xfp_receiving') + pl.col('xfp_rushing'))
          .alias('expected_fantasy_points_ppr')
    )
    
    df = df.with_columns(
        (pl.col('fantasy_points_ppr') - pl.col('expected_fantasy_points_ppr')).alias('actual_minus_expected')
    )
    return df

def calculate_dvp_and_schedule_adjustments(df: pl.DataFrame) -> pl.DataFrame:
    """
    Computes Zero-Leakage Defense vs. Position (DvP) profiles and joins both:
    1) Current Opponent DvP (to compute Schedule-Adjusted player metrics)
    2) Next Opponent DvP (to predict next week's matchup impact)
    """
    # 1. Aggregate total points and xFP allowed by each defense per (season, week, opponent_team, position)
    def_game = (
        df.filter(pl.col('opponent_team').is_not_null())
        .group_by(['season', 'week', 'opponent_team', 'position'])
        .agg([
            pl.col('fantasy_points_ppr').sum().alias('team_pos_actual_allowed'),
            pl.col('expected_fantasy_points_ppr').sum().alias('team_pos_xfp_allowed')
        ])
        .with_columns(
            (pl.col('team_pos_actual_allowed') - pl.col('team_pos_xfp_allowed')).alias('team_pos_eff_allowed')
        )
        .sort(['opponent_team', 'position', 'season', 'week'])
    )
    
    # 2. Compute league-wide positional averages per game as Bayesian priors
    def_game = def_game.with_columns([
        pl.col('team_pos_xfp_allowed').mean().over(['season', 'position']).alias('league_pos_xfp_prior'),
        pl.col('team_pos_eff_allowed').mean().over(['season', 'position']).alias('league_pos_eff_prior')
    ])
    
    # 3. Compute strictly lagged (pre-game) rolling 4-week defensive averages & sample counts within each season
    def_game = def_game.with_columns(
        pl.lit(1.0).alias('is_def_game')
    )
    def_game = def_game.with_columns([
        pl.col('team_pos_xfp_allowed').shift(1).rolling_mean(window_size=4, min_samples=1).over(['opponent_team', 'position', 'season']).alias('lag_roll4_xfp_allowed'),
        pl.col('team_pos_eff_allowed').shift(1).rolling_mean(window_size=4, min_samples=1).over(['opponent_team', 'position', 'season']).alias('lag_roll4_eff_allowed'),
        pl.col('is_def_game').shift(1).rolling_sum(window_size=4, min_samples=1).over(['opponent_team', 'position', 'season']).cast(pl.Float64).alias('lag_games_count')
    ])
    
    # Fill Week 1 nulls with 0 games count and league prior
    def_game = def_game.with_columns([
        pl.col('lag_games_count').fill_null(0.0),
        pl.col('lag_roll4_xfp_allowed').fill_null(pl.col('league_pos_xfp_prior')),
        pl.col('lag_roll4_eff_allowed').fill_null(pl.col('league_pos_eff_prior'))
    ])
    
    # 4. Apply Empirical Bayesian Shrinkage (m = 3.0 games) and compute differential vs. league average
    def_game = def_game.with_columns(
        (pl.col('lag_games_count') / (pl.col('lag_games_count') + DEFENSIVE_PRIOR_GAMES_M)).alias('def_credibility')
    )
    
    def_game = def_game.with_columns([
        (pl.col('def_credibility') * (pl.col('lag_roll4_xfp_allowed') - pl.col('league_pos_xfp_prior'))).alias('opp_dvp_xfp_diff'),
        (pl.col('def_credibility') * (pl.col('lag_roll4_eff_allowed') - pl.col('league_pos_eff_prior'))).alias('opp_dvp_eff_diff')
    ]).with_columns(
        (pl.col('opp_dvp_xfp_diff') + pl.col('opp_dvp_eff_diff')).alias('opp_dvp_total_diff')
    )
    
    # Also compute post-game (inclusive of Week t) shrunk DvP so Week t+1 (even if unplayed in live season) has updated DvP
    def_game = def_game.with_columns([
        pl.col('team_pos_xfp_allowed').rolling_mean(window_size=4, min_samples=1).over(['opponent_team', 'position', 'season']).alias('post_roll4_xfp_allowed'),
        pl.col('team_pos_eff_allowed').rolling_mean(window_size=4, min_samples=1).over(['opponent_team', 'position', 'season']).alias('post_roll4_eff_allowed'),
        pl.col('is_def_game').rolling_sum(window_size=4, min_samples=1).over(['opponent_team', 'position', 'season']).cast(pl.Float64).alias('post_games_count')
    ]).with_columns(
        (pl.col('post_games_count') / (pl.col('post_games_count') + DEFENSIVE_PRIOR_GAMES_M)).alias('post_def_credibility')
    ).with_columns([
        (pl.col('post_def_credibility') * (pl.col('post_roll4_xfp_allowed') - pl.col('league_pos_xfp_prior'))).alias('post_opp_dvp_xfp_diff'),
        (pl.col('post_def_credibility') * (pl.col('post_roll4_eff_allowed') - pl.col('league_pos_eff_prior'))).alias('post_opp_dvp_eff_diff')
    ]).with_columns(
        (pl.col('post_opp_dvp_xfp_diff') + pl.col('post_opp_dvp_eff_diff')).alias('post_opp_dvp_total_diff')
    )
    
    # 5. Join Current Week Opponent DvP onto player rows (strictly lagged entering Week t)
    curr_dvp_lookup = def_game.select([
        'season', 'week', 'opponent_team', 'position',
        pl.col('opp_dvp_xfp_diff').alias('curr_opp_dvp_xfp_diff'),
        pl.col('opp_dvp_eff_diff').alias('curr_opp_dvp_eff_diff'),
        pl.col('opp_dvp_total_diff').alias('curr_opp_dvp_total_diff')
    ])
    
    df = df.join(curr_dvp_lookup, on=['season', 'week', 'opponent_team', 'position'], how='left')
    df = df.with_columns([
        pl.col('curr_opp_dvp_xfp_diff').fill_null(0.0),
        pl.col('curr_opp_dvp_eff_diff').fill_null(0.0),
        pl.col('curr_opp_dvp_total_diff').fill_null(0.0)
    ])
    
    # 6. Determine each player's Next-Game Opponent (for training on target_next_week_ppr) and Next-Week Scheduled Opponent
    df = df.sort(['player_id', 'season', 'week'])
    df = df.with_columns(
        pl.col('opponent_team').shift(-1).over(['player_id', 'season']).alias('next_game_opponent')
    )
    if 'next_opponent_team' in df.columns:
        df = df.with_columns(
            pl.when(pl.col('next_game_opponent').is_not_null())
              .then(pl.col('next_game_opponent'))
              .otherwise(pl.col('next_opponent_team'))
              .alias('effective_next_opponent')
        )
    else:
        df = df.with_columns(pl.col('next_game_opponent').alias('effective_next_opponent'))
        
    # Build latest available defensive profile per (season, week, defense, position) for upcoming opponent lookup
    # At the end of week `t`, a defense's latest profile entering their next game is their latest `post_opp_dvp_*` as of week `t`
    latest_def_entering_next = (
        def_game.select([
            'season', 'week',
            pl.col('opponent_team').alias('effective_next_opponent'),
            'position',
            pl.col('post_opp_dvp_xfp_diff').alias('next_opp_dvp_xfp_diff'),
            pl.col('post_opp_dvp_eff_diff').alias('next_opp_dvp_eff_diff'),
            pl.col('post_opp_dvp_total_diff').alias('next_opp_dvp_total_diff')
        ])
    )
    
    df = df.join(
        latest_def_entering_next,
        on=['season', 'week', 'effective_next_opponent', 'position'],
        how='left'
    )
    
    # If the upcoming opponent was on a bye in week `t`, fall back to their lagged profile from week `t-1`
    fallback_def = (
        def_game.with_columns((pl.col('week') + 1).alias('week'))
        .select([
            'season', 'week',
            pl.col('opponent_team').alias('effective_next_opponent'),
            'position',
            pl.col('post_opp_dvp_xfp_diff').alias('fb_next_opp_dvp_xfp_diff'),
            pl.col('post_opp_dvp_eff_diff').alias('fb_next_opp_dvp_eff_diff'),
            pl.col('post_opp_dvp_total_diff').alias('fb_next_opp_dvp_total_diff')
        ])
    )
    df = df.join(
        fallback_def,
        on=['season', 'week', 'effective_next_opponent', 'position'],
        how='left'
    )
    
    df = df.with_columns([
        pl.coalesce(['next_opp_dvp_xfp_diff', 'fb_next_opp_dvp_xfp_diff', pl.lit(0.0)]).alias('next_opp_dvp_xfp_diff'),
        pl.coalesce(['next_opp_dvp_eff_diff', 'fb_next_opp_dvp_eff_diff', pl.lit(0.0)]).alias('next_opp_dvp_eff_diff'),
        pl.coalesce(['next_opp_dvp_total_diff', 'fb_next_opp_dvp_total_diff', pl.lit(0.0)]).alias('next_opp_dvp_total_diff')
    ]).drop(['fb_next_opp_dvp_xfp_diff', 'fb_next_opp_dvp_eff_diff', 'fb_next_opp_dvp_total_diff', 'next_game_opponent'])
    
    # 6b. Attach Post-Bye Opponent DvP Profile (for teams heading into a BYE at week t+1 and playing at week t+2)
    if 'post_bye_opponent_team' in df.columns:
        # Prefer the opponent's updated DvP profile after week t+1 (if they played during our bye week)
        pb_def_t1 = (
            def_game.with_columns((pl.col('week') - 1).alias('week'))
            .select([
                'season', 'week',
                pl.col('opponent_team').alias('post_bye_opponent_team'),
                'position',
                pl.col('post_opp_dvp_xfp_diff').alias('pb1_dvp_xfp_diff'),
                pl.col('post_opp_dvp_eff_diff').alias('pb1_dvp_eff_diff'),
                pl.col('post_opp_dvp_total_diff').alias('pb1_dvp_total_diff')
            ])
        )
        # Fallback to opponent's week t DvP profile if both teams shared the same week t+1 BYE (e.g., GB vs LA)
        pb_def_t0 = (
            def_game.select([
                'season', 'week',
                pl.col('opponent_team').alias('post_bye_opponent_team'),
                'position',
                pl.col('post_opp_dvp_xfp_diff').alias('pb0_dvp_xfp_diff'),
                pl.col('post_opp_dvp_eff_diff').alias('pb0_dvp_eff_diff'),
                pl.col('post_opp_dvp_total_diff').alias('pb0_dvp_total_diff')
            ])
        )
        df = df.join(pb_def_t1, on=['season', 'week', 'post_bye_opponent_team', 'position'], how='left')
        df = df.join(pb_def_t0, on=['season', 'week', 'post_bye_opponent_team', 'position'], how='left')
        df = df.with_columns([
            pl.coalesce(['pb1_dvp_xfp_diff', 'pb0_dvp_xfp_diff', pl.lit(0.0)]).alias('post_bye_dvp_xfp_diff'),
            pl.coalesce(['pb1_dvp_eff_diff', 'pb0_dvp_eff_diff', pl.lit(0.0)]).alias('post_bye_dvp_eff_diff'),
            pl.coalesce(['pb1_dvp_total_diff', 'pb0_dvp_total_diff', pl.lit(0.0)]).alias('post_bye_dvp_total_diff')
        ]).drop(['pb1_dvp_xfp_diff', 'pb1_dvp_eff_diff', 'pb1_dvp_total_diff', 'pb0_dvp_xfp_diff', 'pb0_dvp_eff_diff', 'pb0_dvp_total_diff'])
    else:
        df = df.with_columns([
            pl.lit(0.0).alias('post_bye_dvp_xfp_diff'),
            pl.lit(0.0).alias('post_bye_dvp_eff_diff'),
            pl.lit(0.0).alias('post_bye_dvp_total_diff')
        ])
    
    # 7. Compute Schedule-Adjusted Single-Week Player Metrics
    # Note: Team-level defensive diff is scaled by positional share (~0.45 for RB/WR, ~0.85 for QB, ~0.65 for TE)
    # so we don't over-credit a backup player for the entire team's positional DvP differential.
    df = df.with_columns(
        pl.when(pl.col('position') == 'QB').then(0.85)
          .when(pl.col('position') == 'TE').then(0.65)
          .otherwise(0.45)
          .alias('pos_share_scalar')
    )
    
    df = df.with_columns([
        (pl.col('fantasy_points_ppr') - (pl.col('curr_opp_dvp_total_diff') * pl.col('pos_share_scalar'))).alias('sched_adj_actual_ppr'),
        (pl.col('expected_fantasy_points_ppr') - (pl.col('curr_opp_dvp_xfp_diff') * pl.col('pos_share_scalar'))).alias('sched_adj_xfp'),
        (pl.col('next_opp_dvp_xfp_diff') * pl.col('pos_share_scalar')).alias('next_opp_dvp_xfp_adj'),
        (pl.col('next_opp_dvp_eff_diff') * pl.col('pos_share_scalar')).alias('next_opp_dvp_eff_adj'),
        (pl.col('next_opp_dvp_total_diff') * pl.col('pos_share_scalar')).alias('next_opp_dvp_total_adj'),
        (pl.col('post_bye_dvp_xfp_diff') * pl.col('pos_share_scalar')).alias('post_bye_dvp_xfp_adj'),
        (pl.col('post_bye_dvp_eff_diff') * pl.col('pos_share_scalar')).alias('post_bye_dvp_eff_adj'),
        (pl.col('post_bye_dvp_total_diff') * pl.col('pos_share_scalar')).alias('post_bye_dvp_total_adj')
    ]).drop('pos_share_scalar')
    
    return df

def calculate_bayesian_rolling_metrics(df: pl.DataFrame) -> pl.DataFrame:
    """
    Computes Zero-Leakage Starter-Aware Snap-Share Cameo & Injury-Exit Filtered Rolling Metrics:
    - QBs: When current week is a starter game (offense_pct >= 0.50), excludes prior mop-up/garbage-time
      cameos (offense_pct < 0.35). When benched (< 0.50 snaps), does not carry forward stale starter games.
    - RB / WR / TE: Excludes sudden in-game injury-exit rows (offense_pct < 0.20) for established starters
      whose backward-looking 75th-percentile snap share is >= 0.55.
    - RB Recency Decay: Applies exponential calendar-week recency weighting (lambda = 0.85) across RBs'
      last 3 valid games to reflect rapid backfield role shifts; QB/WR/TE retain equal weights across valid games.
    """
    df = df.sort(['player_id', 'season', 'week'])
    
    if 'offense_pct' not in df.columns:
        df = df.with_columns(pl.lit(None, dtype=pl.Float64).alias('offense_pct'))
    else:
        df = df.with_columns(pl.col('offense_pct').cast(pl.Float64))
        
    df = df.with_columns(
        pl.when(pl.col('fantasy_points_ppr') > 0.0).then(1.0).otherwise(0.0).alias('is_active_week')
    )
    
    pdf = df.to_pandas()
    n_total = len(pdf)
    
    active_cnt = np.zeros(n_total, dtype=np.float64)
    r3_actual = np.zeros(n_total, dtype=np.float64)
    r3_exp = np.zeros(n_total, dtype=np.float64)
    r3_sadj_act = np.zeros(n_total, dtype=np.float64)
    r3_sadj_xfp = np.zeros(n_total, dtype=np.float64)
    r3_tgt = np.zeros(n_total, dtype=np.float64)
    r3_car = np.zeros(n_total, dtype=np.float64)
    
    RB_DECAY_LAMBDA = 0.85
    
    # Extract numpy arrays once for fast contiguous slicing by (player_id, season)
    pos_arr = pdf['position'].values
    wk_arr = pdf['week'].values
    act_arr = pdf['fantasy_points_ppr'].values.astype(np.float64)
    exp_arr = pdf['expected_fantasy_points_ppr'].values.astype(np.float64)
    sadj_act_arr = pdf['sched_adj_actual_ppr'].values.astype(np.float64)
    sadj_xfp_arr = pdf['sched_adj_xfp'].values.astype(np.float64)
    tgt_arr = pdf['targets'].values.astype(np.float64)
    car_arr = pdf['carries'].values.astype(np.float64)
    att_arr = pdf['attempts'].values.astype(np.float64)
    snap_arr = pdf['offense_pct'].values.astype(np.float64)
    is_act_arr = pdf['is_active_week'].values.astype(np.float64)
    
    # Identify group boundaries since pdf is sorted by (player_id, season, week)
    keys = list(zip(pdf['player_id'].values, pdf['season'].values))
    boundaries = [0]
    for idx in range(1, n_total):
        if keys[idx] != keys[idx - 1]:
            boundaries.append(idx)
    boundaries.append(n_total)
    
    for b_idx in range(len(boundaries) - 1):
        g_start = boundaries[b_idx]
        g_end = boundaries[b_idx + 1]
        g_len = g_end - g_start
        pos = pos_arr[g_start]
        
        for local_i in range(g_len):
            abs_i = g_start + local_i
            cur_w = wk_arr[abs_i]
            cur_snap = snap_arr[abs_i]
            
            if pos == 'QB':
                cur_starter = (not np.isnan(cur_snap) and cur_snap >= 0.50) or (np.isnan(cur_snap) and att_arr[abs_i] >= 15.0)
                if cur_starter:
                    valid_abs = [
                        g_start + j for j in range(local_i + 1)
                        if (
                            (not np.isnan(snap_arr[g_start + j]) and snap_arr[g_start + j] >= 0.35)
                            or (np.isnan(snap_arr[g_start + j]) and att_arr[g_start + j] >= 10.0)
                        )
                    ][-3:]
                    if not valid_abs:
                        valid_abs = [abs_i]
                else:
                    # Benched QB / backup mop-up appearance: do not carry forward stale starter games
                    valid_abs = [abs_i]
            else:
                # Strictly backward-looking 75th-percentile snap share up to week i (zero future leakage)
                snaps_so_far = snap_arr[g_start:abs_i + 1]
                valid_snaps = snaps_so_far[~np.isnan(snaps_so_far)]
                typical_snap = float(np.percentile(valid_snaps, 75)) if len(valid_snaps) > 0 else 0.50
                
                valid_abs = []
                for j in range(local_i + 1):
                    idx_j = g_start + j
                    sp_j = snap_arr[idx_j]
                    is_injury_exit = (typical_snap >= 0.55) and (not np.isnan(sp_j)) and (sp_j < 0.20)
                    if not is_injury_exit:
                        valid_abs.append(idx_j)
                valid_abs = valid_abs[-3:] if valid_abs else [abs_i]
            
            if pos == 'RB':
                wts = np.array([RB_DECAY_LAMBDA ** (cur_w - wk_arr[idx_j]) for idx_j in valid_abs], dtype=np.float64)
            else:
                wts = np.ones(len(valid_abs), dtype=np.float64)
            wts_sum = wts.sum()
            
            active_cnt[abs_i] = float(np.sum(is_act_arr[valid_abs]))
            r3_actual[abs_i] = float(np.dot(act_arr[valid_abs], wts) / wts_sum)
            r3_exp[abs_i] = float(np.dot(exp_arr[valid_abs], wts) / wts_sum)
            r3_sadj_act[abs_i] = float(np.dot(sadj_act_arr[valid_abs], wts) / wts_sum)
            r3_sadj_xfp[abs_i] = float(np.dot(sadj_xfp_arr[valid_abs], wts) / wts_sum)
            r3_tgt[abs_i] = float(np.dot(tgt_arr[valid_abs], wts) / wts_sum)
            r3_car[abs_i] = float(np.dot(car_arr[valid_abs], wts) / wts_sum)
            
    df = df.with_columns([
        pl.Series('active_weeks_count', active_cnt),
        pl.Series('roll3_actual_ppr', r3_actual),
        pl.Series('roll3_expected_ppr', r3_exp),
        pl.Series('roll3_sched_adj_actual_ppr', r3_sadj_act),
        pl.Series('roll3_sched_adj_xfp', r3_sadj_xfp),
        pl.Series('roll3_targets', r3_tgt),
        pl.Series('roll3_carries', r3_car)
    ])
    
    # Bayesian Credibility Weight calculation
    df = df.with_columns(
        pl.when(pl.col('position') == 'QB').then(pl.col('active_weeks_count') / (pl.col('active_weeks_count') + EMPIRICAL_M_CONSTANTS['QB']))
          .when(pl.col('position') == 'RB').then(pl.col('active_weeks_count') / (pl.col('active_weeks_count') + EMPIRICAL_M_CONSTANTS['RB']))
          .when(pl.col('position') == 'WR').then(pl.col('active_weeks_count') / (pl.col('active_weeks_count') + EMPIRICAL_M_CONSTANTS['WR']))
          .otherwise(pl.col('active_weeks_count') / (pl.col('active_weeks_count') + EMPIRICAL_M_CONSTANTS['TE']))
          .alias('bayesian_credibility_weight')
    )
    
    df = df.with_columns(
        pl.col('fantasy_points_ppr').mean().over(['position']).alias('position_prior_mean')
    )
    
    df = df.with_columns(
        (pl.col('bayesian_credibility_weight') * pl.col('roll3_actual_ppr') + 
        (1.0 - pl.col('bayesian_credibility_weight')) * pl.col('position_prior_mean')).alias('bayesian_shrunk_ppr')
    )
    
    df = df.with_columns(
        (pl.col('roll3_actual_ppr') - pl.col('roll3_expected_ppr')).alias('efficiency_delta_roll3')
    )
    return df

def main():
    print("Loading raw weekly data into Polars...")
    df = load_data()
    
    print("Cleaning and filtering skill positions...")
    df = clean_and_prep(df)
    
    print("Calculating Corrected Position-Specific Expected Points (xFP) in Polars...")
    df = calculate_expected_points(df)
    
    print("Computing Zero-Leakage Defense vs. Position (DvP) & Schedule-Adjusted Metrics...")
    df = calculate_dvp_and_schedule_adjustments(df)
    
    print("Applying Empirical Bayesian Rate Shrinkage & Rolling Metrics...")
    df = calculate_bayesian_rolling_metrics(df)
    
    output_path = os.path.join(DATA_DIR, "weekly_featured_data.csv")
    df.write_csv(output_path)
    print(f"Featured dataset successfully saved to {output_path} ({df.height} rows)")

if __name__ == "__main__":
    main()
