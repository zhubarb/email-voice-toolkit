"""Command-line workflow for a private email-voice experiment."""

import argparse
from datetime import date
import json
import os
from pathlib import Path
from tarfile import TarError
from zipfile import BadZipFile

from .annotations import make_packets
from .evaluation import ballot, freeze, generate, score
from .export import export_sft
from .takeout_stage import stage_takeout


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="email-voice", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def sub(name, description, *paths):
        cli = commands.add_parser(name, help=description)
        for path in paths:
            cli.add_argument(f"--{path}", type=Path, required=True)
        return cli

    stage = sub("stage-takeout", "Stage sent emails and their parent context locally", "out")
    stage.add_argument("--source", type=Path, action="append", required=True)
    stage.add_argument("--address", action="append", required=True)
    stage.add_argument("--self-address", action="append", default=[])
    stage.add_argument("--since", type=date.fromisoformat, required=True)
    stage.add_argument("--before", type=date.fromisoformat, required=True)
    stage.add_argument("--max-message-mib", type=int, default=32)

    packets = sub("make-packets", "Prepare selected local packets for annotation", "candidates", "out")
    select = packets.add_mutually_exclusive_group(required=True)
    select.add_argument("--selection", type=Path, help="One reviewed candidate ID per line")
    select.add_argument("--all", action="store_true", help="Prepare packets for every staged candidate")

    sft = sub("export-sft", "Validate intent labels and freeze thread-grouped splits",
              "candidates", "packets", "annotations", "out")
    sft.add_argument("--model", default="Qwen/Qwen3-8B", help="Local pinned Qwen3 snapshot or Hub model ID")
    sft.add_argument("--validation-fraction", type=float, default=0.15)
    sft.add_argument("--test-fraction", type=float, default=0.15)
    sft.add_argument("--pin-splits", type=Path, help="Preserve held-out groups from an earlier export-report.json")
    sft.add_argument("--seed", type=int, default=20261126)

    sample = sub("freeze-review", "Freeze the same prompts and seeds for each draft run", "bundle", "out")
    sample.add_argument("--split", choices=["validation", "test"], default="validation")
    sample.add_argument("--confirm-final-test", action="store_true",
                        help="Unlock final test prompts after model and checkpoint selection")
    sample.add_argument("--count", type=int, default=12)
    sample.add_argument("--seed", type=int, default=11)

    inference = sub("generate", "Generate drafts on a local GPU", "samples", "model", "out")
    inference.add_argument("--adapter", type=Path)
    review = sub("review", "Build an offline blind HTML review", "bundle", "samples", "out")
    review.add_argument("--run", type=Path, action="append", required=True)
    scoring = sub("score", "Decode the exported blind ratings locally", "key", "ratings")
    scoring.add_argument("--allow-partial", action="store_true", help="Report counts from an unfinished ballot")
    sub("losses", "Read reported training and validation loss from trainer state", "state")

    args = parser.parse_args(argv)
    try:
        if args.command == "stage-takeout":
            report = stage_takeout(
                args.source, args.out, addresses=args.address, self_addresses=args.self_address,
                since=args.since, before=args.before, message_limit=args.max_message_mib * 1024**2,
            )
            print(json.dumps(report["candidates_by_type"], indent=2))
        elif args.command == "make-packets":
            print(f"Prepared {make_packets(args.candidates, args.out, args.selection)} packets")
        elif args.command == "export-sft":
            report = export_sft(args.candidates, args.packets, args.annotations, args.out, args.model,
                                args.validation_fraction, args.test_fraction, args.seed, args.pin_splits)
            print(json.dumps(report["counts"], indent=2))
        elif args.command == "freeze-review":
            count = freeze(args.bundle, args.out, args.split, args.count, args.seed, args.confirm_final_test)
            print(f"Frozen {count} review prompts")
        elif args.command == "generate":
            generate(args.samples, args.model, args.out, args.adapter)
        elif args.command == "review":
            print(f"Created {ballot(args.bundle, args.samples, args.run, args.out)} cases in {args.out}")
        elif args.command == "score":
            print(json.dumps(score(args.key, args.ratings, args.allow_partial), indent=2))
        elif args.command == "losses":
            state = json.loads(args.state.read_text())
            steps = {}
            for record in state["log_history"]:
                metrics = {key: value for key, value in record.items()
                           if key == "loss" or (key.startswith("eval_") and key.endswith("_loss"))}
                if metrics:
                    step = record["step"]
                    steps.setdefault(step, {"step": step, "epoch": record.get("epoch")}).update(metrics)
            print(json.dumps([steps[step] for step in sorted(steps)], indent=2))
    except (ValueError, KeyError, OSError, RuntimeError, BadZipFile, TarError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
