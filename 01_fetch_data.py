"""
Data Ingestion Script using Polars & nflreadpy
Dynamically fetches historical seasons + current active live NFL season (2026 Week 2+).
Includes Next-Week Scheduled Opponent lookup via nflreadpy.load_schedules().
"""

import sys
import os
import polars as pl
import nflreadpy as nfl

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.dirname(__file__) if '__file__' in globals() else os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "data")

def ensure_data_dir():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

def get_target_seasons(years_back: int = 3) -> list[int]:
    """Dynamically calculates target seasons based on current active NFL season (default: 3 years back)."""
    current_season = nfl.get_current_season()
    seasons = list(range(current_season - years_back, current_season + 1))
    return seasons

def fetch_weekly_data(years: list[int]) -> pl.DataFrame:
    """Fetch player weekly stats for given seasons natively as a Polars DataFrame."""
    print(f"Fetching live weekly player stats for seasons {years} via nflreadpy...")
    polars_df = nfl.load_player_stats(years)
    return polars_df

def fetch_injury_data(years: list[int]) -> pl.DataFrame:
    """Fetch live weekly injury reports using nflreadpy."""
    print(f"Fetching injury reports for seasons {years} via nflreadpy...")
    inj_df = nfl.load_injuries(years)
    return inj_df

def fetch_player_metadata_and_id_map() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Fetch player draft capital metadata and pfr_id <-> gsis_id lookup map via nflreadpy.load_players()."""
    print("Fetching player draft capital & ID map metadata via nflreadpy...")
    players_df = nfl.load_players()
    draft_meta = players_df.select([
        pl.col("gsis_id").alias("player_id"),
        pl.col("rookie_season").cast(pl.Int64),
        pl.col("draft_year").cast(pl.Int64),
        pl.col("draft_round").cast(pl.Int64),
        pl.col("draft_pick").cast(pl.Float64)
    ]).filter(pl.col("player_id").is_not_null()).unique(subset=["player_id"])

    pfr_id_map = (
        players_df.select([
            pl.col("gsis_id").alias("player_id"),
            pl.col("pfr_id")
        ])
        .filter(pl.col("player_id").is_not_null() & pl.col("pfr_id").is_not_null())
        .unique(subset=["pfr_id"])
    )
    return draft_meta, pfr_id_map

def fetch_snap_counts(years: list[int], pfr_id_map: pl.DataFrame) -> pl.DataFrame:
    """Fetch weekly offensive snap counts & snap share percentages mapped to unique GSIS player_id."""
    print(f"Fetching offensive snap counts for seasons {years} via nflreadpy...")
    sc_df = nfl.load_snap_counts(years)
    sc_clean = (
        sc_df.join(pfr_id_map, left_on="pfr_player_id", right_on="pfr_id", how="left")
        .filter(pl.col("player_id").is_not_null())
        .select([
            pl.col("player_id"),
            pl.col("season").cast(pl.Int64),
            pl.col("week").cast(pl.Int64),
            pl.col("offense_snaps").cast(pl.Float64),
            pl.col("offense_pct").cast(pl.Float64)
        ])
        .unique(subset=["player_id", "season", "week"])
    )
    return sc_clean

def fetch_next_week_schedule_map(years: list[int]) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Fetches NFL schedule for given seasons and creates lookup mappings:
    1) (season, week, recent_team) -> next_opponent_team (who recent_team plays in week + 1)
    2) (season, week, recent_team) -> post_bye_opponent_team (who recent_team plays in week + 2, used when week + 1 is BYE)
    """
    print(f"Fetching NFL schedules for seasons {years} via nflreadpy...")
    sched = nfl.load_schedules(years)
    
    # Unpivot home and away perspectives to get (season, week, team, opponent)
    home_view = sched.select([
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("home_team").alias("recent_team"),
        pl.col("away_team").alias("scheduled_opp")
    ])
    away_view = sched.select([
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64),
        pl.col("away_team").alias("recent_team"),
        pl.col("home_team").alias("scheduled_opp")
    ])
    
    team_sched = pl.concat([home_view, away_view]).unique(subset=["season", "week", "recent_team"])
    
    # Shift schedule back by 1 week so row at week `t` knows who `recent_team` plays in week `t + 1`
    next_opp_lookup = team_sched.with_columns(
        (pl.col("week") - 1).alias("week")
    ).rename({"scheduled_opp": "next_opponent_team"})
    
    # Shift schedule back by 2 weeks so teams heading into a week `t + 1` BYE know their week `t + 2` opponent
    post_bye_opp_lookup = team_sched.with_columns(
        (pl.col("week") - 2).alias("week")
    ).rename({"scheduled_opp": "post_bye_opponent_team"})
    
    return next_opp_lookup, post_bye_opp_lookup

def main():
    ensure_data_dir()
    
    # Dynamically detect active live season + 3 historical backtest seasons (e.g. 2023, 2024, 2025, 2026)
    seasons = get_target_seasons(years_back=3)
    print(f"Detected active NFL seasons to process: {seasons} (Current Week: {nfl.get_current_week()})")
    
    # 1. Fetch live weekly player stats
    weekly_df = fetch_weekly_data(seasons)
    
    # Standardize column mappings (team -> recent_team)
    if "team" in weekly_df.columns and "recent_team" not in weekly_df.columns:
        weekly_df = weekly_df.with_columns(pl.col("team").alias("recent_team"))
        
    weekly_df = weekly_df.with_columns([
        pl.col("season").cast(pl.Int64),
        pl.col("week").cast(pl.Int64)
    ])
        
    # 2. Fetch schedule and merge next_opponent_team & post_bye_opponent_team
    try:
        next_opp_lookup, post_bye_opp_lookup = fetch_next_week_schedule_map(seasons)
        weekly_df = weekly_df.join(next_opp_lookup, on=["season", "week", "recent_team"], how="left")
        weekly_df = weekly_df.join(post_bye_opp_lookup, on=["season", "week", "recent_team"], how="left")
        weekly_df = weekly_df.with_columns(
            pl.col("next_opponent_team").fill_null("BYE")
        )
    except Exception as e:
        print(f"Warning: Next opponent schedule merge skipped due to: {e}")
        weekly_df = weekly_df.with_columns([
            pl.lit("BYE").alias("next_opponent_team"),
            pl.lit(None, dtype=pl.Utf8).alias("post_bye_opponent_team")
        ])
        
    # 3. Fetch injury reports and join on unique GSIS player_id & week
    try:
        inj_df = fetch_injury_data(seasons)
        if "gsis_id" in inj_df.columns and "player_id" not in inj_df.columns:
            inj_df = inj_df.with_columns(pl.col("gsis_id").alias("player_id"))
            
        inj_clean = inj_df.select([
            pl.col("player_id"),
            pl.col("season").cast(pl.Int64),
            pl.col("week").cast(pl.Int64),
            pl.col("report_status").alias("injury_status"),
            pl.col("report_primary_injury").alias("primary_injury")
        ]).filter(pl.col("player_id").is_not_null()).unique(subset=["player_id", "season", "week"])
        
        # Left join injury info onto weekly stats by unique player_id
        weekly_df = weekly_df.join(inj_clean, on=["player_id", "season", "week"], how="left")
        weekly_df = weekly_df.with_columns(
            pl.col("injury_status").fill_null("Healthy")
        )
    except Exception as e:
        print(f"Warning: Injury data merge skipped due to: {e}")
        weekly_df = weekly_df.with_columns([
            pl.lit("Healthy").alias("injury_status"),
            pl.lit(None).alias("primary_injury")
        ])

    # 4. Fetch and merge player draft capital, rookie metadata, and offensive snap counts
    try:
        draft_meta, pfr_id_map = fetch_player_metadata_and_id_map()
        weekly_df = weekly_df.join(draft_meta, on="player_id", how="left")
        try:
            snap_df = fetch_snap_counts(seasons, pfr_id_map)
            weekly_df = weekly_df.join(snap_df, on=["player_id", "season", "week"], how="left")
        except Exception as e_snap:
            print(f"Warning: Snap counts merge skipped due to: {e_snap}")
            weekly_df = weekly_df.with_columns([
                pl.lit(None, dtype=pl.Float64).alias("offense_snaps"),
                pl.lit(None, dtype=pl.Float64).alias("offense_pct")
            ])
    except Exception as e:
        print(f"Warning: Draft metadata merge skipped due to: {e}")

    weekly_path = os.path.join(DATA_DIR, "weekly_data_raw.csv")
    weekly_df.write_csv(weekly_path)
    print(f"Saved live weekly data to {weekly_path} ({weekly_df.height} rows)")

if __name__ == "__main__":
    main()
