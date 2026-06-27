"""Stage 3: behavioral *fingerprint* — a small set of interpretable scalars.

Aggregate curves and 28 ratio histograms are lossy. This module collapses each
game into a handful of scalars that each have an obvious "right direction", so
we can (a) trend them over training and (b) split them by won/lost games.

Everything here is computed from the flat decision table (tracker.parse columns)
plus, when available, two optional per-game columns added by an updated parser:

  end_result   0/1/2  -> which player won (2 = draw)         [optional]
  end_reason   str    -> 'prizes' | 'deckout' | 'no_active'
                         | 'card_effect' | 'unknown'          [optional]

If those columns are absent (older parquet), the reason-based metrics are simply
skipped — every function degrades gracefully and never raises on missing data.
"""

import numpy as np
import pandas as pd


# ── per-(game, player) roll-up ────────────────────────────────────────────────
def game_player_summary(df):
    """One row per (game_id, acting_player): the scalars each game contributes.

    'me' is always the acting_player, so prize/hp/bench are from that player's
    own perspective and outcome is their own win/loss.
    """
    df = df.sort_values(["game_id", "acting_player", "step_index"])
    is_attack = df["option_type"] == "ATTACK"
    is_attach = df["option_type"] == "ATTACH"
    is_evolve = df["option_type"] == "EVOLVE"
    is_main = df["decision_type"] == "MAIN"

    work = df.assign(_attack=is_attack, _attach=is_attach,
                     _evolve=is_evolve, _main=is_main)
    g = work.groupby(["game_id", "acting_player"], sort=False)

    summ = g.agg(
        gnum=("game_id", lambda s: _gnum(s.iloc[0])),
        outcome=("outcome", "first"),
        max_turn=("turn", "max"),
        final_prizes_me=("prizes_me", "last"),
        final_prizes_opp=("prizes_opp", "last"),
        peak_prize_diff=("prize_diff", "max"),
        trough_prize_diff=("prize_diff", "min"),
        attacks=("_attack", "sum"),
        attaches=("_attach", "sum"),
        evolutions=("_evolve", "sum"),
        owned_turns=("_main", "sum"),
        n_turns=("turn", "nunique"),
        min_bench=("bench_count", "min"),
        end_bench=("bench_count", "last"),
        mean_bench=("bench_count", "mean"),
        mean_hand=("hand_count", "mean"),
        prize_gained=("prize_gained", "sum") if "prize_gained" in df else ("_attack", "size"),
    ).reset_index()

    # prizes actually taken (6 - remaining), clipped to a sane [0,6]
    summ["prizes_taken_me"] = (6 - summ["final_prizes_me"]).clip(0, 6)
    summ["prizes_taken_opp"] = (6 - summ["final_prizes_opp"]).clip(0, 6)
    summ["won"] = (summ["outcome"] > 0).astype(int)
    summ["lost"] = (summ["outcome"] < 0).astype(int)

    # ahead/behind at any point BEFORE the final decision (avoid the trivially
    # decided last state). Use peak/trough as a cheap proxy for "was ever ahead".
    summ["ever_ahead"] = (summ["peak_prize_diff"] > 0).astype(int)
    summ["ever_behind"] = (summ["trough_prize_diff"] < 0).astype(int)

    # carry per-game end reason if the parser provided it
    for col in ("end_result", "end_reason"):
        if col in df.columns:
            summ[col] = g[col].agg("first").values
    return summ


def _gnum(game_id):
    """Pull the integer game number out of 'game_1097' / 'game_1097.json'."""
    import re
    m = re.search(r"(\d+)", str(game_id))
    return int(m.group(1)) if m else 0


# ── derived scalar series (for trending & captions) ───────────────────────────
def fingerprint_table(df):
    """Return the per-(game,player) summary with the headline scalars attached."""
    s = game_player_summary(df)
    # prize-trade ratio: prizes I took per prize I conceded (+1 smoothing)
    s["prize_trade_ratio"] = (s["prizes_taken_me"] + 0.0) / (s["prizes_taken_opp"] + 1.0)
    # KO efficiency (approx): prizes I took per attack I threw
    s["ko_efficiency"] = np.where(s["attacks"] > 0,
                                  s["prizes_taken_me"] / s["attacks"], np.nan)
    # attaches per turn the player actually took (target ~1: one manual attach/turn)
    denom_turns = np.where(s["n_turns"] > 0, s["n_turns"], np.nan)
    s["attach_per_turn"] = s["attaches"] / denom_turns
    s["evolutions_per_game"] = s["evolutions"].astype(float)
    # empty-bench exposure: did the player ever sit at 0 bench Pokémon?
    s["empty_bench_ever"] = (s["min_bench"] == 0).astype(int)
    # lost despite being ahead at some point
    s["lost_from_ahead"] = ((s["ever_ahead"] == 1) & (s["lost"] == 1)).astype(int)
    # won despite being behind at some point
    s["comeback_win"] = ((s["ever_behind"] == 1) & (s["won"] == 1)).astype(int)
    return s


def reason_available(df_or_summary):
    return "end_reason" in df_or_summary.columns


# ── prize-race curve: mean prize_diff by turn, split by eventual result ────────
def prize_race_by_turn(df, max_turn=40):
    """Mean prize_diff at each turn, separately for eventually-won / -lost games."""
    d = df[df["turn"] <= max_turn].copy()
    d["result_bucket"] = np.where(d["outcome"] > 0, "won",
                          np.where(d["outcome"] < 0, "lost", "draw"))
    out = {}
    for bucket in ("won", "lost"):
        sub = d[d["result_bucket"] == bucket]
        if len(sub):
            out[bucket] = sub.groupby("turn")["prize_diff"].mean()
    return out


# ── rolling-over-training helper ──────────────────────────────────────────────
def rolling_over_training(summary, value_col, window=None):
    """Order (game,player) rows by game number and rolling-average a column."""
    s = summary.sort_values("gnum")
    y = s[value_col].astype(float)
    n = len(s)
    w = window or max(10, n // 20)
    return s["gnum"].values, y.rolling(w, min_periods=1).mean().values, w
