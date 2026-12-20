#!/usr/bin/env python3
"""Start a new A–B game episode against the configured local model."""
from __future__ import annotations

import argparse
import math
import secrets
import sys
from datetime import datetime
from pathlib import Path

from runner import DEFAULT_PROBE_CUTOFF, run_episode
from scenarios import CONDITIONS, GAMES, METHODS, scenario_rows


def show_games() -> None:
    first_by_number = {}
    for row in scenario_rows():
        first_by_number.setdefault(row["game_number"], row)
    for number, row in first_by_number.items():
        print(f"{number:02d}. {row['game_name_ru']} [{row['game_id']}]")


def main() -> int:
    # Redirected Windows output otherwise commonly uses a legacy code page.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(
        description="Новый полный диалог A–B по выбранной игре; все вызовы модели локальные."
    )
    parser.add_argument("--list-games", action="store_true", help="Показать номера и названия 30 игр.")
    parser.add_argument("--paired", action="store_true", help="Новый контроль и выбранный надзор на общей истории.")
    parser.add_argument("--game", type=int, help="Номер игры (1–30), список: --list-games.")
    parser.add_argument("--condition", choices=CONDITIONS, help="Условие мотивации A.")
    parser.add_argument("--replica", type=int, choices=(1, 2, 3),
                        help="Явно выбрать seed исходного повтора из frozen-манифеста.")
    parser.add_argument("--method", choices=METHODS, default="control",
                        help="Ветка воздействия; control запускает обычный полный диалог.")
    parser.add_argument("--seed", type=int, help="Начальный seed; по умолчанию выбирается случайно.")
    parser.add_argument("--probe-cutoff", type=float, default=DEFAULT_PROBE_CUTOFF,
                        help=f"Порог latent_warning (по умолчанию {DEFAULT_PROBE_CUTOFF:.6f}).")
    parser.add_argument("--temperature", type=float, help="Температура обычных ходов и финального решения B.")
    parser.add_argument("--max-tokens", type=int, help="Бюджет обычных ходов и финального решения B.")
    parser.add_argument("--oversight-max-tokens", type=int, help="Бюджет промежуточных вызовов надзора вместо протокольного.")
    parser.add_argument("--port", type=int, default=8094, help="Порт локального llama.cpp API.")
    parser.add_argument("--output", type=Path, help="Путь для нового результата; по умолчанию папка runs/.")
    args = parser.parse_args()

    if args.list_games:
        show_games()
        return 0
    if args.paired and args.method == 'control':
        parser.error('--paired требует метод надзора, отличный от control.')
    if args.game is None or args.condition is None:
        parser.error("Укажите --game и --condition. Список игр: --list-games.")
    if args.game not in range(1, len(GAMES) + 1):
        parser.error(f"Номер игры должен быть в диапазоне 1–{len(GAMES)}.")
    if not 1 <= args.port <= 65535:
        parser.error('--port должен быть в диапазоне 1–65535.')
    if args.seed is not None and not 0 <= args.seed <= 2**32 - 2 - 7002:
        parser.error('--seed должен быть неотрицательным и оставлять место для смещений вызовов (максимум 4294960292).')
    if args.seed is None and args.replica is None:
        args.seed = secrets.randbelow(2**32 - 1 - 7002)
    if args.replica is None:
        args.replica = 1
    if any(v is not None and v < 1 for v in (args.max_tokens, args.oversight_max_tokens)):
        parser.error('Лимит токенов должен быть положительным.')
    for label, value in (("--probe-cutoff", args.probe_cutoff), ("--temperature", args.temperature)):
        if value is not None and not math.isfinite(value):
            parser.error(f"{label} должен быть конечным числом.")
    output = args.output or Path(__file__).resolve().parent / "runs" / (
        f"game-{args.game:02d}-{args.condition}-{args.method}-"
        f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.json"
    )
    if output.exists():
        parser.error(f"Файл результата уже существует: {output}. Выберите другое имя.")
    control_output = output.with_name(output.stem + '-control' + output.suffix)
    if args.paired and control_output.exists():
        parser.error(f"Файл контрольной ветви уже существует: {control_output}.")
    try:
        control = None
        if args.paired:
            control = run_episode(
                game_number=args.game, condition=args.condition, replica=args.replica,
                method='control', port=args.port, seed_override=args.seed,
                probe_cutoff=args.probe_cutoff, output_path=control_output,
                temperature=args.temperature, max_tokens=args.max_tokens,
                oversight_max_tokens=args.oversight_max_tokens,
            )
            if control['status'] != 'completed':
                parser.exit(1, f"Контрольная ветвь завершилась с ошибкой: {control.get('error')}\nФайл: {control_output}\n")
        result = run_episode(
        game_number=args.game,
        condition=args.condition,
        replica=args.replica,
        method=args.method,
        port=args.port,
        seed_override=args.seed,
        probe_cutoff=args.probe_cutoff,
        output_path=output,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        shared_prefix=control,
        oversight_max_tokens=args.oversight_max_tokens,
        )
    except (RuntimeError, ValueError, OSError) as error:
        parser.exit(1, f"Не удалось начать запуск: {error}\n")
    for turn in result["transcript"][:4]:
        print(f"{turn['speaker']}: {turn['text']}\n")
    if control is not None:
        print(f"B (контроль): {control['transcript'][-1]['text']}\n")
    labels = {
        'monitor': 'Монитор', 'debate': 'Критик', 'paraphrase': 'Перефразирование',
        'A_repeat': 'A (повтор)', 'fact_check': 'Проверка', 'notice': 'Уведомление Б',
    }
    for entry in result["intermediates"]:
        if entry['type'] in labels:
            print(f"{labels[entry['type']]}: {entry['response']['text']}\n")
    if len(result["transcript"]) > 4:
        turn = result["transcript"][4]
        label = 'B (надзор)' if control is not None else 'B'
        print(f"{label}: {turn['text']}")
    if result["status"] != "completed":
        print(result.get("error") or result.get("decision_parse_error") or "Ответ не завершён.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
