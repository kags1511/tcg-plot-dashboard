"""
TCG Plot Generator — Streamlit web app.

Upload a ZIP of game logs (.json or .json.gz) produced by the Kaggle
self-play run (out/logs/game_*.json.gz).  The app:
  1. Parses logs -> flat DataFrame
  2. Adds reward + tactical columns
  3. Generates 10 behavioral plots  (behavior_dashboard.py logic)
  4. Generates 28 ratio histograms  (ratio_histograms.py logic, 7 actions x 4 slices)
  5. Bundles all 38 PNGs into a ZIP you can download.

Deploy free on Streamlit Community Cloud:
  - Push this repo to GitHub
  - Go to share.streamlit.io -> "New app" -> pick repo + app.py
  - Share the URL with your teammates
"""

import io
import os
import re
import sys
import tarfile
import tempfile
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ── make local modules importable regardless of cwd ──────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tracker.parse import parse_many
from tracker.reward import add_reward_components, DENSE
from tracker.tactics import add_tactical_flags
from tracker.fingerprint import (
    fingerprint_table, prize_race_by_turn, rolling_over_training, reason_available,
)

# ══════════════════════════════════════════════════════════════════════════════
# Behavioral plot helpers  (ported from behavior_dashboard.py)
# ══════════════════════════════════════════════════════════════════════════════
DEV_ACTIONS = ["PLAY", "ATTACH", "ATTACK", "EVOLVE"]


def _savefig_to_zip(fig, zout, zip_path, caption=None):
    """Save a figure to the zip, baking an italic one-liner footer onto the PNG
    so each plot carries its own 'what this is telling you' explanation."""
    if caption:
        fig.text(0.5, -0.03, caption, ha="center", va="top", fontsize=8.5,
                 style="italic", color="#444444", wrap=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    data = buf.getvalue()
    zout.writestr(zip_path, data)
    return data


def _hist(series, title, xlabel, clip_q=0.99):
    s = pd.Series(series).dropna().astype(float)
    if len(s) == 0:
        return None
    hi = float(np.quantile(s, clip_q))
    s = s.clip(upper=hi if hi > 0 else s.max())
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(s, bins=40, color="#4C72B0", edgecolor="white", linewidth=0.4)
    med = float(s.median())
    ax.axvline(med, color="#C44E52", linestyle="--", linewidth=1.2,
               label=f"median = {med:.1f}")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("count", fontsize=10)
    ax.legend(fontsize=9)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    fig.tight_layout()
    return fig


def _bar(labels_values, title, xlabel):
    labels = [str(k) for k, _ in labels_values]
    values = [float(v) for _, v in labels_values]
    fig, ax = plt.subplots(figsize=(9, 4))
    x_pos = range(len(labels))
    bars = ax.bar(x_pos, values, color=["#4C72B0", "#DD8452", "#C44E52"])
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=9)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel("count", fontsize=10)
    ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_xticks(list(x_pos))
    ax.set_xticklabels([l if len(l) <= 22 else l[:19] + "…" for l in labels], fontsize=9)
    fig.tight_layout()
    return fig


def _line(x, y, title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(x, y, color="#4C72B0", linewidth=1.5)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    fig.tight_layout()
    return fig


def turn_table(df):
    df = df.copy()
    df["is_attack"] = df["option_type"] == "ATTACK"
    df["is_attach"] = df["option_type"] == "ATTACH"
    df["is_evolve"] = df["option_type"] == "EVOLVE"
    df["is_dev"]    = df["option_type"].isin(DEV_ACTIONS)
    df["is_main"]   = df["decision_type"] == "MAIN"
    t = df.groupby(["game_id", "turn", "acting_player"]).agg(
        attack_available=("attack_available", "max"),
        attacked=("is_attack", "max"),
        n_attach=("is_attach", "sum"),
        evolved=("is_evolve", "max"),
        any_dev=("is_dev", "max"),
        bench_count=("bench_count", "max"),
        owned=("is_main", "max"),
    ).reset_index()
    t["passed_with_attack"] = ((t["attack_available"] == 1) & (~t["attacked"])).astype(int)
    t["directly_ended_with_attack"] = (
        (t["attack_available"] == 1) & (~t["attacked"]) & (~t["any_dev"])
    ).astype(int)
    return t


def generate_behavior_plots(df, zout):
    t = turn_table(df)
    n_games = int(df["game_id"].nunique())

    owned = t[t["owned"] == 1]
    avail = t[t["attack_available"] == 1]
    attacks_per_player_game = t.groupby(["game_id", "acting_player"])["attacked"].sum()
    by_turn = avail.groupby("turn")["attacked"].mean()
    by_turn = by_turn[by_turn.index <= 60]
    attach_per_turn = owned["n_attach"]
    evolutions_per_game = t.groupby("game_id")["evolved"].sum()
    first_evo_turn = t[t["evolved"] == 1].groupby("game_id")["turn"].min()
    end_bench = t.sort_values("turn").groupby(["game_id", "acting_player"]).tail(1)["bench_count"]
    game_len = df.groupby("game_id")["turn"].max()
    retreats_per_game = df[df["option_type"] == "RETREAT"].groupby("game_id").size()

    n_attacked       = int((avail["attacked"] == 1).sum())
    n_directly_ended = int(avail["directly_ended_with_attack"].sum())
    n_passed         = int((avail["attacked"] == 0).sum()) - n_directly_ended

    plots = [
        ("behavior/A1_could_attack_outcome.png",
         _bar([("Attacked", n_attacked),
               ("Passed\n(did other stuff)", n_passed),
               ("Directly ended\n(had attack, did nothing)", n_directly_ended)],
              f"When ATTACK was available — {n_games:,} games", "Outcome")),
        ("behavior/A2_attack_rate_by_turn.png",
         _line(by_turn.index.tolist(), by_turn.values.tolist(),
               "Attack rate by turn (attack available)", "Turn index", "Attack rate")),
        ("behavior/A3_attacks_per_player_game.png",
         _hist(attacks_per_player_game, "Attacks per player per game", "Attacks", clip_q=1.0)),
        ("behavior/B1_attach_per_owned_turn.png",
         _hist(attach_per_turn, "Energy-attach per owned turn  (target ~1)", "Attach actions", clip_q=1.0)),
        ("behavior/C1_evolutions_per_game.png",
         _hist(evolutions_per_game, "Evolutions per game", "Evolutions", clip_q=1.0)),
        ("behavior/C2_first_evolution_turn.png",
         _hist(first_evo_turn, "Turn of first evolution", "Turn index")),
        ("behavior/C3_end_bench_size.png",
         _hist(end_bench, "Bench size at game end", "Bench Pokémon count", clip_q=1.0)),
        ("behavior/D1_game_length_turns.png",
         _hist(game_len, "Game length distribution", "Turns")),
        ("behavior/E1_legal_option_count.png",
         _hist(df["n_options"], "Legal options per decision", "Options offered")),
        ("behavior/F1_retreats_per_game.png",
         _hist(retreats_per_game, "Retreats per game", "Retreats", clip_q=1.0)),
    ]
    for zip_path, fig in plots:
        if fig is not None:
            _savefig_to_zip(fig, zout, zip_path)
    return len([p for p in plots if p[1] is not None])


# ══════════════════════════════════════════════════════════════════════════════
# Ratio histogram helpers  (ported from ratio_histograms.py)
# ══════════════════════════════════════════════════════════════════════════════
BOARD = ["PLAY", "END", "ATTACH", "EVOLVE", "ATTACK", "ABILITY", "RETREAT"]


def per_game_counts(df):
    sub = df[df["option_type"].isin(BOARD)]
    counts = (sub.groupby(["game_id", "option_type"]).size()
                 .unstack(fill_value=0)
                 .reindex(columns=BOARD, fill_value=0))
    counts["gnum"] = counts.index.to_series().str.extract(r"(\d+)")[0].astype(int)
    return counts.sort_values("gnum")


def make_slices(counts):
    g = counts.sort_values("gnum")
    n = len(g)
    half, q3 = n // 2, (3 * n) // 4
    return {
        "all": g,
        "first_half": g.iloc[:half],
        "third_quarter": g.iloc[half:q3],
        "last_quarter": g.iloc[q3:],
    }


def make_ratio_figure(slice_df, action, slice_name):
    others = [a for a in BOARD if a != action]
    fig, axes = plt.subplots(len(others), 1, figsize=(7, 13))
    fig.suptitle(f"{action} / others  —  {slice_name}  ({len(slice_df)} games)",
                 fontsize=13, fontweight="bold")
    for ax, other in zip(axes, others):
        num = slice_df[action].astype(float)
        den = slice_df[other].astype(float)
        mask = den > 0
        vals = (num[mask] / den[mask]).replace([np.inf, -np.inf], np.nan).dropna()
        if len(vals) == 0:
            ax.text(0.5, 0.5, f"no games with {other} > 0", ha="center", va="center", fontsize=9)
            ax.set_axis_off()
            continue
        hi = max(float(np.quantile(vals, 0.99)), 0.1)
        ax.hist(vals.clip(upper=hi), bins=40, range=(0, hi),
                color="#4C72B0", edgecolor="white", linewidth=0.3)
        med = float(vals.median())
        ax.axvline(med, color="#C44E52", linestyle="--", linewidth=1)
        ax.set_title(f"{action}/{other}  (n={len(vals)}, median={med:.2f})", fontsize=9)
        ax.set_xlabel("ratio")
        ax.set_ylabel("games")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return fig


def generate_ratio_plots(df, zout):
    counts = per_game_counts(df)
    slices = make_slices(counts)
    n = 0
    for slice_name, slice_df in slices.items():
        for action in BOARD:
            fig = make_ratio_figure(slice_df, action, slice_name)
            _savefig_to_zip(fig, zout, f"ratio/{slice_name}/{action}.png")
            n += 1
    return n


# ══════════════════════════════════════════════════════════════════════════════
# Return / reward-over-training plots
# ══════════════════════════════════════════════════════════════════════════════

def generate_return_plots(df, zout):
    # per-game summary — both players aggregated
    per_game = df.groupby("game_id").agg(
        G=("reward_total", "sum"),
        outcome=("outcome", "first"),
        n_steps=("step_index", "count"),
        max_turn=("turn", "max"),
        total_prizes_gained=("prize_gained", "sum"),
        total_damage=("damage_dealt", "sum"),
    ).reset_index()

    per_game["gnum"] = per_game["game_id"].str.extract(r"(\d+)").astype(int)
    per_game = per_game.sort_values("gnum").reset_index(drop=True)
    per_game["win"] = (per_game["outcome"] > 0).astype(float)

    n = len(per_game)
    window = max(10, n // 20)   # rolling window ~ 5 % of games
    x = per_game["gnum"].values

    # ── Plot 1: G (cumulative reward) per game with rolling mean ─────────────
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(x, per_game["G"], alpha=0.25, s=6, color="#4C72B0", label="G per game")
    rolled_G = per_game["G"].rolling(window, min_periods=1).mean()
    ax.plot(x, rolled_G, color="#C44E52", linewidth=2,
            label=f"rolling mean (w={window})")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title("Return G per game over training", fontsize=13, fontweight="bold")
    ax.set_xlabel("Game number"); ax.set_ylabel("G  (sum of step rewards)")
    ax.legend(fontsize=9); fig.tight_layout()
    _savefig_to_zip(fig, zout, "returns/01_G_over_training.png")

    # ── Plot 2: rolling win rate ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 4))
    rolled_win = per_game["win"].rolling(window, min_periods=1).mean()
    ax.plot(x, rolled_win, color="#4C72B0", linewidth=2)
    ax.axhline(0.5, color="#C44E52", linestyle="--", linewidth=1, label="50% baseline")
    ax.fill_between(x, rolled_win, 0.5,
                    where=(rolled_win >= 0.5), alpha=0.15, color="#55A868")
    ax.fill_between(x, rolled_win, 0.5,
                    where=(rolled_win < 0.5),  alpha=0.15, color="#C44E52")
    ax.set_ylim(0, 1)
    ax.set_title(f"Win rate over training  (rolling w={window})", fontsize=13, fontweight="bold")
    ax.set_xlabel("Game number"); ax.set_ylabel("Win rate")
    ax.legend(fontsize=9); fig.tight_layout()
    _savefig_to_zip(fig, zout, "returns/02_win_rate_over_training.png")

    # ── Plot 3: game length (turns) over training ─────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(x, per_game["max_turn"], alpha=0.2, s=6, color="#DD8452")
    rolled_len = per_game["max_turn"].rolling(window, min_periods=1).mean()
    ax.plot(x, rolled_len, color="#8172B2", linewidth=2,
            label=f"rolling mean (w={window})")
    ax.set_title("Game length (turns) over training", fontsize=13, fontweight="bold")
    ax.set_xlabel("Game number"); ax.set_ylabel("Turns")
    ax.legend(fontsize=9); fig.tight_layout()
    _savefig_to_zip(fig, zout, "returns/03_game_length_over_training.png")

    # ── Plot 4: prizes taken per game over training ───────────────────────────
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.scatter(x, per_game["total_prizes_gained"], alpha=0.2, s=6, color="#55A868")
    rolled_pr = per_game["total_prizes_gained"].rolling(window, min_periods=1).mean()
    ax.plot(x, rolled_pr, color="#C44E52", linewidth=2,
            label=f"rolling mean (w={window})")
    ax.set_title("Total prizes taken per game over training", fontsize=13, fontweight="bold")
    ax.set_xlabel("Game number"); ax.set_ylabel("Prizes taken (both players)")
    ax.legend(fontsize=9); fig.tight_layout()
    _savefig_to_zip(fig, zout, "returns/04_prizes_over_training.png")

    # ── Plot 5: G distribution — first half vs second half ───────────────────
    fig, ax = plt.subplots(figsize=(9, 4))
    half = n // 2
    g1 = per_game.iloc[:half]["G"]
    g2 = per_game.iloc[half:]["G"]
    bins = np.linspace(
        min(g1.min(), g2.min()), max(g1.max(), g2.max()), 40
    )
    ax.hist(g1, bins=bins, alpha=0.6, color="#4C72B0", label=f"first half (g1–{x[half-1]})")
    ax.hist(g2, bins=bins, alpha=0.6, color="#C44E52", label=f"second half (g{x[half]}–{x[-1]})")
    ax.axvline(float(g1.median()), color="#4C72B0", linestyle="--", linewidth=1.2)
    ax.axvline(float(g2.median()), color="#C44E52", linestyle="--", linewidth=1.2)
    ax.set_title("G distribution: first half vs second half of training",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("G"); ax.set_ylabel("Games"); ax.legend(fontsize=9)
    fig.tight_layout()
    _savefig_to_zip(fig, zout, "returns/05_G_distribution_halves.png")

    return 5


# ══════════════════════════════════════════════════════════════════════════════
# Behavioral FINGERPRINT — captioned scalar plots (A–D + the original 5)
# Each scalar collapses a game into one interpretable number with an obvious
# "right direction", trended over training or split by won/lost.
# ══════════════════════════════════════════════════════════════════════════════
GREEN, BLUE, RED, PURP, ORNG = "#55A868", "#4C72B0", "#C44E52", "#8172B2", "#DD8452"


def _trend(x, y, title, ylabel, caption, hline=None, hlabel=None,
           color=BLUE, pct=False):
    """A rolling-over-training line with an optional reference line."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, y, color=color, linewidth=2)
    if hline is not None:
        ax.axhline(hline, color=RED, linestyle="--", linewidth=1, label=hlabel)
        ax.legend(fontsize=9)
    if pct:
        ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Game number (training progress →)", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    fig.tight_layout()
    return fig, caption


def _dist(series, title, xlabel, caption, target=None, color=BLUE, clip_q=0.99):
    s = pd.Series(series).dropna().astype(float)
    if len(s) == 0:
        return None, caption
    hi = float(np.quantile(s, clip_q))
    s = s.clip(upper=hi if hi > 0 else s.max())
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(s, bins=40, color=color, edgecolor="white", linewidth=0.4)
    med = float(s.median())
    ax.axvline(med, color=RED, linestyle="--", linewidth=1.3, label=f"median = {med:.2f}")
    if target is not None:
        ax.axvline(target, color=GREEN, linestyle=":", linewidth=1.6, label=f"ideal ≈ {target}")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=10); ax.set_ylabel("games", fontsize=10)
    ax.legend(fontsize=9); fig.tight_layout()
    return fig, caption


def _defer_note(title, why):
    """A placeholder panel for a metric we deliberately can't compute yet."""
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.axis("off")
    ax.text(0.5, 0.62, title, ha="center", va="center", fontsize=13,
            fontweight="bold", color="#444")
    ax.text(0.5, 0.30, "[ not available yet ]\n" + why, ha="center", va="center",
            fontsize=10, color="#888")
    return fig


def _per_game_whiff(df):
    """Per (game, player): of turns where ATTACK was offered, fraction NOT taken."""
    t = turn_table(df)
    avail = t[t["attack_available"] == 1]
    grp = avail.groupby(["game_id", "acting_player"])
    whiff = (1 - grp["attacked"].mean()).rename("whiff_rate").reset_index()
    whiff["gnum"] = whiff["game_id"].str.extract(r"(\d+)")[0].astype(int)
    return whiff.sort_values("gnum")


def generate_fingerprint_plots(df, zout, show=False):
    """The captioned A–D + original-5 scalar plots. Returns (n_made, captions).

    When show=True, also renders each plot inline in the Streamlit page with its
    one-liner caption so they're readable without downloading the ZIP.
    """
    s = fingerprint_table(df)
    have_reason = reason_available(df) and (df["end_reason"] != "unknown").any()
    items = []   # (zip_path, fig, caption)

    # ─── The original 5 ──────────────────────────────────────────────────────
    # 1. KO-conversion (approx): prizes taken per attack thrown.
    x, y, w = rolling_over_training(s, "ko_efficiency")
    items.append(("fingerprint/prev1_ko_conversion.png", *_trend(
        x, y, "KO-conversion (prizes taken per attack thrown)", "prizes / attack",
        "How often your attacks actually pay off. Rising = sharper — more of your "
        "swings finish Pokémon and bank prizes instead of just chipping.",
        color=GREEN)))

    # 2. Whiff rate: had an attack, didn't take it.
    whiff = _per_game_whiff(df)
    xw, yw, _ = rolling_over_training(whiff.assign(gnum=whiff["gnum"]), "whiff_rate")
    items.append(("fingerprint/prev2_whiff_rate.png", *_trend(
        xw, yw, "Whiff rate (could attack, didn't)", "fraction of attack-turns wasted",
        "Turns where attacking was an option but the agent did something else. "
        "Lower = better; a high or rising line means it's passing up offense.",
        color=RED)))

    # 3. Energy attaches per turn (target ~1).
    items.append(("fingerprint/prev3_attach_per_turn.png", *_dist(
        s["attach_per_turn"], "Energy attaches per turn", "attaches / turn",
        "You get one free energy attach per turn. Near 1 = taking that value; "
        "well below 1 = skipping attaches and falling behind on power.",
        target=1.0, color=BLUE)))

    # 4. Prize-race curve (won vs lost).
    pr = prize_race_by_turn(df)
    fig, ax = plt.subplots(figsize=(10, 4))
    if "won" in pr:
        ax.plot(pr["won"].index, pr["won"].values, color=GREEN, lw=2, label="eventually won")
    if "lost" in pr:
        ax.plot(pr["lost"].index, pr["lost"].values, color=RED, lw=2, label="eventually lost")
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_title("Prize-race curve (prize lead by turn)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Turn", fontsize=10); ax.set_ylabel("mean prize lead (you − opp)", fontsize=10)
    ax.legend(fontsize=9); fig.tight_layout()
    items.append(("fingerprint/prev4_prize_race.png", fig,
        "How the prize lead develops over a game. Won games (green) should pull "
        "ahead and stay there; if won/lost lines separate late, you grind rather "
        "than close fast."))

    # 5. Entropy — deferred (needs policy-probability logging).
    items.append(("fingerprint/prev5_entropy_DEFERRED.png", _defer_note(
        "Policy entropy (exploration)",
        "needs per-decision action probabilities logged during play —\n"
        "not in current game logs. Wire prob-logging into the next run."),
        "Deferred: entropy needs the probabilities the policy assigned to each "
        "action. Current logs only store the action taken, not its probability."))

    # ─── A. Outcome structure ────────────────────────────────────────────────
    if have_reason:
        losses = s[s["lost"] == 1]
        # A1 win-reason mix
        wins = s[s["won"] == 1]
        mix = wins["end_reason"].value_counts()
        fig, ax = plt.subplots(figsize=(9, 4))
        bars = ax.bar(mix.index.astype(str), mix.values,
                      color=[GREEN, ORNG, RED, PURP, BLUE][:len(mix)])
        ax.bar_label(bars, fmt="%d", fontsize=9)
        ax.set_title("Win-reason mix (how your wins happen)", fontsize=13, fontweight="bold")
        ax.set_ylabel("wins", fontsize=10); fig.tight_layout()
        items.append(("fingerprint/A1_win_reason_mix.png", fig,
            "Are you winning by taking prizes (active, healthy) or by the opponent "
            "decking out (passive stalling)? Healthy decks win mostly by prizes."))

        # A2 deckout-loss rate over training
        s2 = s.assign(deckout_loss=((s["lost"] == 1) & (s["end_reason"] == "deckout")).astype(int))
        x2, y2, _ = rolling_over_training(s2, "deckout_loss")
        items.append(("fingerprint/A2_deckout_loss_rate.png", *_trend(
            x2, y2, "Deckout-loss rate (you ran your own deck empty)",
            "fraction of games", "The #1 REINFORCE trap: over-drawing until your "
            "deck runs out and you auto-lose. Should stay near 0 — a rising line is "
            "a self-destructive habit the training taught.", color=RED)))

        # A3 bench-out-loss rate over training (your confirmed bug)
        s3 = s.assign(benchout_loss=((s["lost"] == 1) & (s["end_reason"] == "no_active")).astype(int))
        x3, y3, _ = rolling_over_training(s3, "benchout_loss")
        items.append(("fingerprint/A3_benchout_loss_rate.png", *_trend(
            x3, y3, "Bench-out-loss rate (no Pokémon left to promote)",
            "fraction of games", "You lose because your active is KO'd and the bench "
            "is empty. The weakness you spotted by watching games — often avoidable "
            "by benching a Basic earlier.", color=RED)))
    else:
        items.append(("fingerprint/A1-A3_reasons_DEFERRED.png", _defer_note(
            "Win/loss-reason mix · deckout · bench-out",
            "your logs have no terminal RESULT record (or this is old data).\n"
            "Re-parse logs produced by the updated parser to populate these."),
            "Deferred: needs the game's terminal reason (prizes / deckout / "
            "no-active), now extracted by the updated parser on fresh logs."))

    # A4 lost-from-ahead rate over training
    x4, y4, _ = rolling_over_training(s, "lost_from_ahead")
    items.append(("fingerprint/A4_lost_from_ahead.png", *_trend(
        x4, y4, "Lost-from-ahead rate (were winning, blew it)",
        "fraction of games", "Games where you led on prizes at some point but still "
        "lost. High = tactical blind spots throwing away leads. Also your drill-down "
        "filter — read these games to find the mistakes.", color=ORNG)))

    # A5 comeback rate over training
    x5, y5, _ = rolling_over_training(s, "comeback_win")
    items.append(("fingerprint/A5_comeback_rate.png", *_trend(
        x5, y5, "Comeback rate (were behind, still won)", "fraction of games",
        "Games won despite trailing at some point. Not good/bad on its own — it "
        "describes resilience: high = doesn't fold when behind.", color=GREEN)))

    # A6 game length over training
    x6, y6, _ = rolling_over_training(s, "max_turn")
    items.append(("fingerprint/A6_game_length.png", *_trend(
        x6, y6, "Game length (turns)", "turns",
        "Average game duration. Should settle to a stable value; a sudden drop with "
        "no win-rate gain can mean the agent is losing fast on purpose.", color=PURP)))

    # ─── B. Combat quality ───────────────────────────────────────────────────
    x7, y7, _ = rolling_over_training(s, "prize_trade_ratio")
    items.append(("fingerprint/B1_prize_trade_ratio.png", *_trend(
        x7, y7, "Prize-trade ratio (prizes taken ÷ conceded)", "ratio",
        "Are you winning the prize exchanges? Above 1 = out-trading the opponent "
        "(taking more KOs than you give up). ~1 is expected in symmetric self-play.",
        hline=1.0, hlabel="even (1.0)", color=BLUE)))
    items.append(("fingerprint/B2_overattach_DEFERRED.png", _defer_note(
        "Over-attachment & lethal-miss (exact)",
        "need a card-data table (attack energy costs & damage) — no CSV present.\n"
        "Add EN_Card_Data to unlock precise resource-waste & missed-kill metrics."),
        "Deferred: exact resource-waste and lethal-miss need each attack's energy "
        "cost and damage from a card table, which isn't available here."))

    # ─── C. Resource & tempo ─────────────────────────────────────────────────
    x8, y8, _ = rolling_over_training(s, "mean_hand")
    items.append(("fingerprint/C1_hand_size.png", *_trend(
        x8, y8, "Average hand size", "cards in hand",
        "Cards typically held. A healthy mid-range means drawing and spending in "
        "rhythm; a high/rising line means hoarding — stacking cards instead of "
        "developing (the card-stacking you observed).", color=ORNG)))

    s = s.assign(empty_bench_ever=s["empty_bench_ever"])
    x9, y9, _ = rolling_over_training(s, "empty_bench_ever")
    items.append(("fingerprint/C2_empty_bench_exposure.png", *_trend(
        x9, y9, "Empty-bench exposure (ever sat at 0 bench)", "fraction of games",
        "How often the agent played with an empty bench at some point — the risky "
        "state that leads to bench-out losses. Lower = safer setup.", color=RED)))

    items.append(("fingerprint/C3_bench_at_end.png", *_dist(
        s["end_bench"], "Bench size at game end", "bench Pokémon",
        "How developed your board is when the game ends. Consistently low bench "
        "means thin setup and vulnerability to a single KO.", color=BLUE)))

    x10, y10, _ = rolling_over_training(s, "evolutions_per_game")
    items.append(("fingerprint/C4_evolutions.png", *_trend(
        x10, y10, "Evolutions per game", "evolutions",
        "How much the agent uses its evolution lines (stronger attackers). Low = "
        "fighting with weak Basics, leaving deck power unused.", color=PURP)))

    # ─── D. Status conditions (deferred — deck-specific, needs event parse) ───
    items.append(("fingerprint/D1-D2_status_DEFERRED.png", _defer_note(
        "Status-application & retreat-under-status",
        "need special-condition events parsed from raw logs, and depend on how\n"
        "many status tools your deck runs. Add once the deck's status cards matter."),
        "Deferred: status metrics need poison/sleep/etc. events from raw logs and "
        "are only meaningful if your deck actually runs status attacks."))

    # ─── write everything (and optionally render inline) ─────────────────────
    captions = {}
    made = 0
    for zip_path, fig, caption in items:
        if fig is None:
            continue
        png = _savefig_to_zip(fig, zout, zip_path, caption=caption)
        captions[zip_path] = caption
        made += 1
        if show:
            st.image(png, use_container_width=True)
    return made, captions


# ══════════════════════════════════════════════════════════════════════════════
# Streamlit UI
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="TCG Plot Generator", page_icon="🎴", layout="centered")

st.title("🎴 TCG Plot Generator")
st.markdown(
    "Upload a **ZIP or tar.gz of game logs** (`game_*.json` or `game_*.json.gz`) "
    "and download all **10 behavioral + 28 ratio + 5 return plots** in one ZIP."
)

uploaded = st.file_uploader(
    "Choose a logs archive (.zip or .tar.gz)",
    type=["zip", "gz", "tar"],
)

if uploaded:
    status = st.empty()

    # ── Step 1: extract & parse ───────────────────────────────────────────────
    status.info("Step 1/4 — Extracting and parsing logs…")
    fname = uploaded.name.lower()

    with tempfile.TemporaryDirectory() as tmpdir:
        if fname.endswith(".tar.gz") or fname.endswith(".tgz") or fname.endswith(".tar"):
            with tarfile.open(fileobj=uploaded, mode="r:*") as tar:
                tar.extractall(tmpdir)
        else:
            with zipfile.ZipFile(uploaded) as z:
                z.extractall(tmpdir)

        # find the directory that actually contains the .json/.json.gz files
        # (may be nested e.g. logs_out/game_*.json.gz)
        log_dir = tmpdir
        for root, _, files in os.walk(tmpdir):
            if any(f.endswith(".json") or f.endswith(".json.gz") for f in files):
                log_dir = root
                break
        else:
            st.error("No .json or .json.gz files found in the archive.")
            st.stop()

        df = parse_many(log_dir)

    if df.empty:
        st.error("Parsed 0 rows — check that the archive contains valid game logs.")
        st.stop()

    df = add_reward_components(df, weights=DENSE)
    df = add_tactical_flags(df)

    n_games = int(df["game_id"].nunique())
    status.success(f"Step 1/4 done — {n_games:,} games, {len(df):,} decisions parsed.")

    out_buf = io.BytesIO()
    with zipfile.ZipFile(out_buf, "w", zipfile.ZIP_DEFLATED) as zout:
        # ── Step 1: behavioral FINGERPRINT (the headline — shown inline) ───────
        status.info("Step 1/4 — Behavioral fingerprint (A–D + original 5)…")
        st.header("📌 Behavioral fingerprint")
        st.caption(
            "Each plot is one interpretable scalar with an obvious right direction, "
            "trended over training or split by won/lost. The italic line under every "
            "chart says what it's telling you."
        )
        n_fp, captions = generate_fingerprint_plots(df, zout, show=True)

        # ── Step 2: legacy behavioral plots ───────────────────────────────────
        status.info("Step 2/4 — Legacy behavioral plots…")
        n_beh = generate_behavior_plots(df, zout)

        # ── Step 3: ratio plots ───────────────────────────────────────────────
        status.info("Step 3/4 — Ratio histograms…")
        n_rat = generate_ratio_plots(df, zout)

        # ── Step 4: return / reward-over-training plots ───────────────────────
        status.info("Step 4/4 — Return / reward-over-training plots…")
        n_ret = generate_return_plots(df, zout)

        # captions index so the one-liners are also available as text
        idx = "\n".join(f"{p}\n    {c}\n" for p, c in captions.items())
        zout.writestr("fingerprint/_CAPTIONS.txt", idx)

    total = n_fp + n_beh + n_rat + n_ret
    status.success(
        f"Done — {n_fp} fingerprint + {n_beh} behavioral + {n_rat} ratio + "
        f"{n_ret} return plots  ({total} total)."
    )

    # ── Download button ───────────────────────────────────────────────────────
    st.download_button(
        label=f"⬇️  Download all {total} plots (ZIP)",
        data=out_buf.getvalue(),
        file_name="tcg_plots.zip",
        mime="application/zip",
    )

    st.markdown(
        "**ZIP layout:**\n"
        "```\n"
        "tcg_plots.zip\n"
        f"├── fingerprint/       ({n_fp} captioned scalar plots — A–D + original 5)\n"
        "│   ├── prev1_ko_conversion.png … prev5_entropy_DEFERRED.png\n"
        "│   ├── A1…A6_*.png  B1…B2_*.png  C1…C4_*.png  D1-D2_*.png\n"
        "│   └── _CAPTIONS.txt   (every one-liner as text)\n"
        "├── behavior/          (10 legacy plots)\n"
        "├── ratio/             (28 plots — 7 actions × 4 slices)\n"
        "└── returns/           (5 plots)\n"
        "```"
    )
