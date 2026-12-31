"""Regenerate docs/commands.md from the CLI's own --help text:  python docs/generate_commands.py

With ``--check`` it only reports whether the file is out of date (used in CI).
"""

from __future__ import annotations

import sys
from pathlib import Path

from click.testing import CliRunner

from plainml.cli import SECTIONS, cli


def help_for(args: list[str]) -> str:
    result = CliRunner().invoke(cli, [*args, "--help"], prog_name="plainml", terminal_width=100)
    if result.exit_code != 0:
        raise SystemExit(result.output)
    return result.output.rstrip()


NOTES = """\
Some arguments work the same way in every command:

| Argument | What you can give |
|---|---|
| `DATA` | A CSV, TSV, Excel, Parquet, JSON or Feather file, compressed or not; a link; or a database address with `--table` or `--query` |
| `MODEL`, `RUN` | `latest`, a run folder, a `.joblib` file, or part of a run's name |
| `COLUMNS`, `--models`, `--methods` | Names separated by commas, or the option repeated |
| `DURATION`, `AGE` | A number with a unit: `90s`, `5m`, `1h30m`, `30d`, `2w`. Plain numbers are seconds |
| `--sample N` | A row count, or a fraction such as `0.1` |

`--quiet`, `--no-color` and `--debug` go before the command's name: `plainml --quiet train data.csv -t price`.
Runs are saved in, and looked up in, a `runs` folder in the current directory unless you pass `--out` or
`--runs-dir`.
"""


def main() -> None:
    lines = [
        "# Command reference",
        "",
        "Generated from `plainml COMMAND --help` (run `python docs/generate_commands.py` to refresh).",
        "",
        NOTES,
        "## plainml",
        "",
        "```text",
        help_for([]),
        "```",
        "",
    ]
    for title, names in SECTIONS:
        lines += [f"## {title}", ""]
        for name in names:
            lines += [f"### plainml {name}", "", "```text", help_for([name]), "```", ""]
    target = Path(__file__).with_name("commands.md")
    text = "\n".join(lines)
    if "--check" in sys.argv:
        if target.read_text(encoding="utf-8") != text:
            raise SystemExit(
                "docs/commands.md is out of date: run python docs/generate_commands.py"
            )
        print("docs/commands.md is up to date")
        return
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
