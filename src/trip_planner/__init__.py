"""Agentic trip planner: LangGraph agents on Claude that research a trip and build a PDF plan."""


def main() -> int:
    from trip_planner.cli import main as cli_main

    return cli_main()
