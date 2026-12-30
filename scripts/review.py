"""Resolve local predictions against source text for an independent evidence audit."""

import argparse
import csv
import json
from pathlib import Path

from rag_system.corpus import Settings, load


def export(folder: Path, *, force: bool = False) -> None:
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    chunks, positive, negative = load(Settings(**summary["config"]))
    questions = {q.uid: q for q in positive + negative}
    sources = {(p.source, p.start, p.end): p.text for p in chunks}
    mode = "w" if force else "x"
    with (folder / "review.csv").open(mode, newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "id",
                "mode",
                "question",
                "answer",
                "evidence",
                "references",
                "supported",
                "notes",
                "diagnostics",
            ]
        )
        for line in (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            q = questions[row["id"]]
            evidence = ""
            if row["cited"]:
                evidence = sources[row["cited"], row["start"], row["end"]]
            writer.writerow(
                [
                    q.uid,
                    row["mode"],
                    q.text,
                    row["answer"],
                    evidence,
                    " | ".join(q.answers),
                    "",
                    "",
                    ",".join(row.get("diagnostics", [])),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, default=Path("runs/pilot"), nargs="?")
    parser.add_argument(
        "--force", action="store_true", help="Overwrite an existing review.csv worksheet."
    )
    args = parser.parse_args()
    export(args.folder, force=args.force)
