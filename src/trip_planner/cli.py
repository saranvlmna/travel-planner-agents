"""Terminal entry point: describe a trip, watch the agents work, review, get a PDF."""

import argparse
import os
import uuid
from pathlib import Path

import anthropic
from langgraph.types import Command
from rich.console import Console
from rich.markup import escape
from rich.prompt import Prompt
from rich.table import Table

from trip_planner import config
from trip_planner.llm import TripPlannerError

LABELS = {
    "intake": "Intake agent",
    "clarify": "Your answer",
    "facts": "Facts (location, climate, forecast, currency)",
    "destination": "Destination agent",
    "news": "News agent",
    "logistics": "Logistics agent",
    "itinerary": "Itinerary agent",
    "stay": "Stay agent",
    "packing": "Packing agent",
    "budget": "Budget agent",
    "review": "Review",
    "revise": "Revision coordinator",
    "pdf": "PDF builder agent",
}
NEXT = {
    "facts": "Destination, News and Logistics agents are researching in parallel...",
    "itinerary": "Stay and Packing agents are working...",
}
AUTH_HELP = "Run `ant auth login` once, or set ANTHROPIC_API_KEY in a .env file (see .env.example)."


def _parse(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="trip-planner", description="Plan a trip with a team of AI agents.")
    parser.add_argument("description", nargs="*", help='e.g. "4 days in Munnar next month for two, we love tea estates"')
    parser.add_argument("--yes", action="store_true", help="skip the review step and build the PDF straight away")
    parser.add_argument("--out", type=Path, help="folder for the PDF (default: ./output)")
    parser.add_argument("--model", help=f"Claude model id (default: {config.DEFAULT_MODEL})")
    return parser.parse_args(argv)


class _Session:
    def __init__(self, console: Console, auto_approve: bool) -> None:
        self.console = console
        self.auto_approve = auto_approve

    def on_event(self, event: dict) -> None:
        icon = "🔎" if event.get("event") in ("web_search", "web_fetch") else "🛠 "
        label = event.get("event", "").replace("_", " ")
        agent, detail = escape(str(event.get("agent", ""))), escape(str(event.get("detail", "")))
        self.console.print(f"  [dim]\\[{agent}] {icon} {label}: {detail}[/dim]")

    def on_update(self, node: str, update: dict | None) -> None:
        if node in ("clarify", "review"):
            return
        self.console.print(f"[green]✓[/green] {LABELS.get(node, node)} done")
        for error in (update or {}).get("errors") or []:
            self.console.print(f"  [yellow]! {escape(str(error))}[/yellow]")
        if NEXT.get(node):
            self.console.print(f"[cyan]→ {NEXT[node]}[/cyan]")

    def answer(self, request: dict):
        if request.get("type") == "clarify":
            self.console.print("\n[bold]A few quick questions:[/bold]")
            for question in request.get("questions") or []:
                self.console.print(f"  • {escape(str(question))}")
            return Prompt.ask("[bold]Your answer[/bold]")
        if request.get("type") == "review":
            self.show_summary(request.get("summary") or {})
            text = Prompt.ask(
                "[bold]Press Enter to build the PDF, or describe what to change[/bold]", default="", show_default=False
            )
            return {"feedback": text} if text.strip() else {"approved": True}
        raise TripPlannerError(f"Unexpected question from the planner: {request}")

    def show_summary(self, summary: dict) -> None:
        where, dates = escape(str(summary.get("destination", ""))), escape(str(summary.get("dates", "")))
        self.console.print(f"\n[bold]Draft plan for {where}[/bold] ({dates})")
        table = Table(show_header=True, header_style="bold")
        table.add_column("Day", justify="right")
        table.add_column("Plan")
        for number, title in summary.get("days") or []:
            table.add_row(str(number), escape(str(title)))
        self.console.print(table)
        self.console.print(f"News status: {escape(str(summary.get('news_status')))} ({summary.get('alert_count', 0)} alerts)")
        self.console.print(f"Budget: {escape(str(summary.get('budget_range')))}")
        if summary.get("stay_areas"):
            self.console.print(f"Stay areas: {escape(', '.join(summary['stay_areas']))}")
        for error in summary.get("errors") or []:
            self.console.print(f"[yellow]! {escape(str(error))}[/yellow]")


def run(description: str, console: Console, auto_approve: bool) -> str:
    from trip_planner.graph import build_graph  # imported late so --model is applied first

    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4()), "auto_approve": auto_approve}, "recursion_limit": 100}
    session = _Session(console, auto_approve)
    payload: dict | Command = {"user_request": description}
    console.print("[cyan]→ Intake agent is reading your request...[/cyan]")
    while True:
        pending = None
        for namespace, mode, chunk in graph.stream(payload, cfg, stream_mode=["updates", "custom"], subgraphs=True):
            if mode == "custom":
                session.on_event(chunk)
            elif not namespace:
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        pending = update[0].value
                    else:
                        session.on_update(node, update)
        if pending is None:
            break
        payload = Command(resume=session.answer(pending))
    return graph.get_state(cfg).values.get("pdf_path", "")


def main(argv: list[str] | None = None) -> int:
    args = _parse(argv)
    console = Console(highlight=False)
    config.load_env()
    if args.model:
        os.environ["TRIP_PLANNER_MODEL"] = args.model
    if args.out:
        config.OUTPUT_DIR = args.out

    description = " ".join(args.description).strip()
    try:
        if not description:
            description = Prompt.ask("[bold]Describe your trip[/bold] (where, when, who, what you enjoy)")
        pdf_path = run(description, console, args.yes)
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled.[/yellow]")
        console.file.flush()
        # Exit now: a normal exit would wait for agents still running in parallel threads (and still billing).
        os._exit(130)
    except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
        console.print(f"[red]Claude rejected the credentials: {escape(str(exc))}[/red]\n{escape(AUTH_HELP)}")
        return 1
    except TypeError as exc:
        if "authentication" not in str(exc).lower():
            raise
        console.print(f"[red]No Anthropic credentials found.[/red]\n{escape(AUTH_HELP)}")
        return 1
    except TripPlannerError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return 1
    except anthropic.APIConnectionError:
        console.print("[red]Could not connect to the Anthropic API. Check your internet connection and try again.[/red]")
        return 1
    except anthropic.APIStatusError as exc:
        message = getattr(exc, "message", None) or str(exc)
        console.print(f"[red]The Anthropic API returned an error ({exc.status_code}): {escape(str(message))}[/red]")
        return 1

    console.print(f"\n[bold green]Your trip plan is ready:[/bold green] {escape(pdf_path)}")
    return 0
