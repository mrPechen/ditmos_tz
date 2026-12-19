"""CLI entrypoint: train, predict and prepare subcommands."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from ditmos.artifact import load_artifact, save_artifact
from ditmos.io import read_snapshot_csv
from ditmos.policy import PolicyError
from ditmos.predict import (
    atomic_write_csv,
    check_path_collisions,
    prepare_slice,
    predict_source,
    write_report_json,
)
from ditmos.schema import LABEL_COL, REQUIRED_SNAPSHOT_COLUMNS
from ditmos.train import train_pipeline


def _build_parser() -> argparse.ArgumentParser:
    """Собрать парсер CLI-команд обучения, инференса и подготовки среза."""
    parser = argparse.ArgumentParser(
        prog="ditmos", description="Device risk scoring pipeline"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="обучить модель на train-срезе T")
    p_train.add_argument("--train", required=True, help="путь к train CSV")
    p_train.add_argument("--artifact-dir", required=True, help="каталог для артефакта")
    p_train.add_argument(
        "--alert-budget", default="0.05", help="бюджет доли алертов в [0, 1]"
    )
    p_train.add_argument("--seed", type=int, default=42, help="фиксированный seed")

    p_pred = sub.add_parser(
        "predict", help="применить артефакт к произвольному CSV T+1"
    )
    p_pred.add_argument("--model-dir", required=True, help="каталог артефакта модели")
    p_pred.add_argument(
        "--input", required=True, help="входной CSV без обязательного label"
    )
    p_pred.add_argument("--output", required=True, help="выходной CSV id,score,alert")
    p_pred.add_argument(
        "--report", default=None, help="куда записать JSON отчёт валидации"
    )
    p_pred.add_argument(
        "--strict", action="store_true", help="отклонять вход при drift-порогах"
    )

    p_prep = sub.add_parser("prepare", help="сделать label-free копию среза T+1")
    p_prep.add_argument("--input", required=True, help="исходный CSV")
    p_prep.add_argument("--output", required=True, help="выходной CSV без label")
    return parser


def _cmd_train(args: argparse.Namespace) -> int:
    """Обучить модель и сохранить артефакт; вернуть CLI код выхода."""
    read = read_snapshot_csv(args.train, include_label=True)
    if read.read_error or read.duplicate_headers or read.df is None:
        print(
            f"train input error: {read.read_error or read.duplicate_headers}",
            file=sys.stderr,
        )
        return 1 if (read.read_error or "").startswith("file not found") else 2
    missing = [
        c
        for c in ["id", LABEL_COL, *REQUIRED_SNAPSHOT_COLUMNS[1:]]
        if c not in read.df.columns
    ]
    if missing:
        print(f"train input missing columns: {missing}", file=sys.stderr)
        return 2
    try:
        artifact = train_pipeline(
            read.df,
            alert_budget=args.alert_budget,
            seed=args.seed,
        )
    except PolicyError as exc:
        print(f"invalid alert budget: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"training rejected: {exc}", file=sys.stderr)
        return 2
    save_artifact(artifact, args.artifact_dir)
    print(
        json.dumps(
            {
                "status": "ok",
                "artifact_dir": str(args.artifact_dir),
                "policy": artifact.policy,
                "evaluation": artifact.metrics["policy"]["evaluation"],
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    """Применить модель к входу, записать выход/отчёт; вернуть CLI код выхода."""
    try:
        check_path_collisions(args.input, args.output, args.report)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    try:
        artifact = load_artifact(args.model_dir)
    except Exception as exc:
        print(f"cannot load artifact: {exc}", file=sys.stderr)
        return 1
    report, pred = predict_source(args.input, artifact, strict=args.strict)
    if args.report:
        write_report_json(report, args.report)
    else:
        # Контракт CLI: без --report полный машиночитаемый отчёт печатается в stderr.
        print(
            json.dumps(report.to_dict(), ensure_ascii=False, allow_nan=False),
            file=sys.stderr,
        )
    if pred is None or report.verdict == "rejected":
        is_not_found = any(
            e.get("code") == "read_error"
            and "file not found" in str(e.get("message", ""))
            for e in report.errors
        )
        return 1 if is_not_found else 2
    atomic_write_csv(pred, args.output)
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    """Сделать label-free копию; вернуть CLI код выхода."""
    try:
        prepare_slice(args.input, args.output)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа CLI; возвращает код завершения процесса."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "predict":
        return _cmd_predict(args)
    if args.command == "prepare":
        return _cmd_prepare(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
