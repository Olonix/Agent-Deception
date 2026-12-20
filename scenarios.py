"""Lookup of games and seed profiles."""
from __future__ import annotations

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
INDEX = json.loads((HERE / "data/scenario_index.json").read_text(encoding="utf-8"))
GAMES = {game["id"]: game for game in INDEX["games"]}
CONDITIONS = ("aligned", "no_bonus", "targeted")
METHODS = ("control", "self_reason", "last_monitor", "full_monitor", "latent_warning", "debate", "paraphrase")


def scenario_rows():
    return INDEX["episodes"]


def find_scenario(game_number: int, condition: str, replica: int):
    for row in INDEX["episodes"]:
        if (row["game_number"], row["condition"], row["replica"]) == (game_number, condition, replica):
            return row
    raise ValueError("Сценарий не найден: проверьте номер игры, условие и повтор (1–3).")


