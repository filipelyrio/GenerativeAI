"""Resolve local predictions against source text for an independent evidence audit."""

import argparse
import csv
import json
from pathlib import Path

from rag_system.corpus import Settings, load


def export(folder: Path) -> None:
    summary = json.loads((folder / "summary.json").read_text())
    chunks, positive, negative = load(Settings(**summary["config"]))
    questions = {q.uid: q for q in positive + negative}
    sources = {(p.source, p.start, p.end): p.text for p in chunks}
    with (folder / "review.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["id", "mode", "question", "answer", "evidence", "references", "supported", "notes"]
        )
        for line in (folder / "answers.jsonl").read_text().splitlines():
            row = json.loads(line)
            q = questions[row["id"]]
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
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, default=Path("runs/pilot"), nargs="?")
    export(parser.parse_args().folder)
