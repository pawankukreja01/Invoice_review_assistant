"""Project commands. Run with python -m reconciliation from the repository root."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .data import DEFAULT_GROUPS, DEFAULT_SEED, generate_dataset

DEFAULT_DATA = Path(".local/generated")
DEFAULT_ARTIFACTS = Path(".local/results")


def _locations(command: argparse.ArgumentParser) -> None:
    command.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    command.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACTS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local invoice reconciliation demonstration.")
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Run the exact baseline on the five bundled cases.")
    demo.add_argument("--data-dir", type=Path, default=Path("data/demo"))
    generate = commands.add_parser("generate", help="Generate synthetic source files and a separate answer key.")
    generate.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    generate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    generate.add_argument("--groups", type=int, default=DEFAULT_GROUPS)
    _locations(commands.add_parser("pipeline", help="Train, calibrate, evaluate, and save local results."))
    evaluate = commands.add_parser("evaluate", help="Read the saved held-out evaluation report.")
    evaluate.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACTS)
    notes = commands.add_parser("notes", help="Export the paired review note benchmark.")
    _locations(notes)
    notes.add_argument("--benchmark", type=Path, default=Path("data/review_benchmark.json"))
    notes.add_argument("--cache", type=Path, default=Path(".local/review_notes.sqlite3"))
    notes.add_argument("--live", action="store_true", help="Request missing hosted notes for the synthetic benchmark.")
    grade = commands.add_parser("grade-notes", help="Summarize completed manual grades for live notes.")
    grade.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACTS)
    grade.add_argument("--grades", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "generate":
        result = generate_dataset(args.data_dir, args.seed, args.groups)
    elif args.command == "demo":
        from .matching import exact_match
        from .pipeline import read_sources

        run = exact_match(*read_sources(args.data_dir))
        result = {"automatic_matches": run.accepted, "review_cases": [asdict(case) for case in run.cases]}
    elif args.command == "pipeline":
        from .pipeline import run_pipeline

        result = run_pipeline(args.data_dir, args.artifact_dir)
    elif args.command == "evaluate":
        result = json.loads((args.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    elif args.command == "notes":
        from .benchmark import run_note_benchmark

        result = run_note_benchmark(args.data_dir, args.artifact_dir, args.benchmark, args.cache, live=args.live)
    else:
        from .benchmark import summarize_live_grades

        result = summarize_live_grades(args.artifact_dir, args.grades)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
