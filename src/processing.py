from pathlib import Path
import pandas as pd
import numpy as np

def get_raw_season_data(seasons: list) -> dict:
    absolute_data_path = Path.cwd()

    sdf = {}

    for season in seasons:
        selected = pd.read_csv(absolute_data_path/fr"Fantasy-Premier-League-master\data\{season}/gws/merged_gw.csv",
                            encoding="latin-1")
        selected["season"] = season
        sdf[season] = selected

    return sdf

def inital_clean(df: pd.DataFrame, season:str) -> pd.DataFrame:
    print("Runninig inital clean")

    # normalise player code
    players_url = f"Fantasy-Premier-League-master/data/{season}\players_raw.csv" 
    df_players = pd.read_csv(players_url, encoding="latin-1")
    s_players = df_players.set_index("id")["code"]
    df["code"] = df["element"].map(s_players)

    # normalised team code
    teams_url = f"Fantasy-Premier-League-master/data/{season}/teams.csv"
    df_teams = pd.read_csv(teams_url)
    s_teams = df_teams.set_index("name")["code"]
    df["team"] = df["team"].map(s_teams)
    df["opponent_team"] = df["opponent_team"].map(s_teams)

    # starts proxy, pre 23 doesnt have it nativly
    starts_series = df.get('starts', df['minutes'] >= 60)
    df['starts'] = starts_series.fillna(0).astype(int)

    # make the team score stats player centered not home/away centered
    df['player_team_goals'] = np.where(df['was_home'] == 1, df['team_h_score'], df['team_a_score'])
    df['opponent_team_goals'] = np.where(df['was_home'] == 1, df['team_a_score'], df['team_h_score'])

    # make sure GW column is normalised as an int
    if 'GW' in df.columns:
        df['GW'] = df['GW'].astype(str).str.extract(r'(\d+)').astype(int)
      

    id_columns = [
        # metadata
        "element", 
        "code", 
        "fixture", 

        # static features
        "team", 
        "opponent_team", 
        "was_home",
        "value",
        "transfers_in",
        "transfers_out",
        "selected"
        ]
    
    existing_int_cols = df.columns.intersection(id_columns)
    df[existing_int_cols] = df[existing_int_cols].fillna(0).astype(int)



    core_numerical_stats = [
        'assists',
        'bonus',
        'bps',
        'clean_sheets',
        'creativity',
        'goals_conceded',
        'goals_scored',
        'influence',
        'minutes',
        'penalties_missed',
        'red_cards',
        'saves',
        'starts',
        'player_team_goals',
        'opponent_team_goals',
        'threat',
        'total_points',
        'yellow_cards',
        "starts",
        'tackles',
        'recoveries',
        'clearances_blocks_interceptions'
    ]
    
    existing_cols = df.columns.intersection(core_numerical_stats)
    df[existing_cols] = df[existing_cols].fillna(0)

    columns_to_remove = [
        "transfers_balance",
        "modified",
        "xP",
        "expected_goals",
        "expected_assists",
        "expected_goal_involvements",
        "expected_goals_conceded",
        "round",
        "mng_clean_sheets",
        "mng_draw", 
        "mng_goals_scored", 
        "mng_loss",
        "mng_underdog_draw", 
        "mng_underdog_win", 
        "mng_win",
        "kickoff_time",
        "round",
        "name",
        'ict_index',
        'defensive_contribution',
        'team_h_score',
        'team_a_score',
        'penalties_saved',
        'penalties_missed',
        'own_goals'
        ]
    
    df = df.drop(columns=columns_to_remove, errors="ignore")

    return df

def defcon_stats(df: pd.DataFrame) -> pd.DataFrame:

    defcon_columns = [
        'tackles',
        'recoveries',
        'clearances_blocks_interceptions'
    ]

    missing_cols = set(defcon_columns) - set(df.columns)
    df[list(missing_cols)] = np.nan

    return df

def make_rolling_features(df: pd.DataFrame) -> pd.DataFrame:

    rolling_shift_stats = [
        'total_points',
        'minutes',
        'threat',
        'creativity',
        'influence',
        'bps',
        'goals_scored',
        'assists',
        'bonus',
        'starts',
        'tackles',
        'recoveries',
        'clearances_blocks_interceptions'
    ]

    rolling_stats = [
        'clean_sheets',
        'goals_conceded',
        'saves',
        'player_team_goals',
        'opponent_team_goals'
    ]

    lag_stats = [
        'yellow_cards',
        'red_cards'
    ]

    windows = [3, 5]

    df = df.sort_values(['season', 'GW', 'code']).reset_index(drop=True)

    all_rolling_stats = list(set(rolling_shift_stats).union(rolling_stats))
    all_lag_stats = list(set(lag_stats).union(rolling_shift_stats))

    for col in all_rolling_stats:
        for w in windows:
            df[f'roll_{w}_{col}'] = (
                df.groupby(['season', 'code'])[col]
                .transform(lambda x: x.shift(1).rolling(window=w, min_periods=1).mean())
            )

    for col in all_lag_stats:
        df[f'lag_1_{col}'] = (
            df.groupby(['season', 'code'])[col]
            .shift(1)
        )

    return df

def run_dual_pipeline(raw_dfs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("Running dual pipeline")

    cleaned_season_dfs = {}

    for season, df in raw_dfs.items():
        cleaned_season_dfs[season] = inital_clean(df, season)

    master_df = pd.concat(cleaned_season_dfs.values(), ignore_index=True)

    defcon_mask = master_df['season'] >= '2025-26'
    df_linear = master_df[defcon_mask].copy()
    df_linear = make_rolling_features(df_linear)
    df_linear = remove_nan_rows(df_linear)
    
    df_tree = defcon_stats(master_df.copy())
    df_tree = make_rolling_features(df_tree)
    
    return df_linear, df_tree

def split_by_recent_gw_percent(df: pd.DataFrame, val_percent: float = 0.20):

    df = df.sort_values(['season', 'GW', 'code']).reset_index(drop=True)
    
    # 1. Calculate the threshold Gameweek for each season
    # (e.g., in a 38-GW season, 20% val means train on GWs 1 to 30, val on 31 to 38)
    season_gw_counts = df.groupby('season')['GW'].transform('max')
    gw_split_thresholds = season_gw_counts * (1.0 - val_percent)
    
    # 2. Boolean mask: train is anything <= threshold, val is > threshold
    train_mask = df['GW'] <= gw_split_thresholds
    val_mask = df['GW'] > gw_split_thresholds
    
    train_df = df[train_mask].copy()
    val_df   = df[val_mask].copy()
    
    # 3. Separate features (X) from target (y)
    cols_to_drop = [
        'assists', 'bonus', 'bps', 'clean_sheets', 'creativity', 'element', 'fixture', 'goals_conceded',
        'goals_scored', 'influence', 'minutes', 'own_goals', 'penalties_missed', 'penalties_saved', 'red_cards',
        'saves', 'team_a_score', 'team_h_score', 'threat', 'total_points', 'value', 'yellow_cards',
        'GW', 'season', 'code', 'starts', 'player_team_goals', 'opponent_team_goals',
        'clearances_blocks_interceptions', 'recoveries', 'tackles'
        ]
    
    feature_cols = [col for col in train_df.columns if col not in cols_to_drop]
    
    X_train = train_df[feature_cols]
    y_train = train_df['total_points']
    
    X_val = val_df[feature_cols]
    y_val = val_df['total_points']
    
    #print(f"Total Train rows: {len(X_train)} | Total Val rows: {len(X_val)}")
    return (X_train, y_train, X_val, y_val)

def remove_nan_rows(df: pd.DataFrame, subset: list = None) -> pd.DataFrame:
    initial_rows = len(df)
    
    #drop rows with NaNs and reset the index cleanly
    cleaned_df = df.dropna(subset=subset).reset_index(drop=True)
    
    final_rows = len(cleaned_df)
    dropped_rows = initial_rows - final_rows
    
    print(f"Rows before: {initial_rows:,}")
    print(f"Rows after:  {final_rows:,}")
    print(f"Dropped:     {dropped_rows:,} ({dropped_rows / initial_rows:.2%} of data)")
    
    return cleaned_df
