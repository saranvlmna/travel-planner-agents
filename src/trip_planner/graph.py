"""The trip-planning graph.

intake ⇄ clarify → facts → {destination, news, logistics} → itinerary → {stay, packing} → budget → review
review → pdf (approved) | revise → earliest affected stage
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from trip_planner.agents.budget import budget_node
from trip_planner.agents.destination import destination_node
from trip_planner.agents.facts import facts_node
from trip_planner.agents.intake import clarify_node, intake_node, route_after_intake
from trip_planner.agents.itinerary import itinerary_node
from trip_planner.agents.logistics import logistics_node
from trip_planner.agents.news import news_node
from trip_planner.agents.packing import packing_node
from trip_planner.agents.pdf_builder import pdf_node
from trip_planner.agents.review import REVISION_TARGETS, revise_node, review_node, route_after_review, route_revision
from trip_planner.agents.stay import stay_node
from trip_planner.state import TripState

RESEARCH = ["destination", "news", "logistics"]
EXTRAS = ["stay", "packing"]


def build_graph(checkpointer=None):
    builder = StateGraph(TripState)
    for name, fn in {
        "intake": intake_node,
        "clarify": clarify_node,
        "facts": facts_node,
        "destination": destination_node,
        "news": news_node,
        "logistics": logistics_node,
        "itinerary": itinerary_node,
        "stay": stay_node,
        "packing": packing_node,
        "budget": budget_node,
        "review": review_node,
        "revise": revise_node,
        "pdf": pdf_node,
    }.items():
        builder.add_node(name, fn)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges("intake", route_after_intake, ["clarify", "facts"])
    builder.add_edge("clarify", "intake")
    for name in RESEARCH:
        builder.add_edge("facts", name)
        # One edge per upstream node (not a list join) so a partial re-run still triggers the next stage.
        builder.add_edge(name, "itinerary")
    for name in EXTRAS:
        builder.add_edge("itinerary", name)
        builder.add_edge(name, "budget")
    builder.add_edge("budget", "review")
    builder.add_conditional_edges("review", route_after_review, ["pdf", "revise"])
    builder.add_conditional_edges("revise", route_revision, REVISION_TARGETS)
    builder.add_edge("pdf", END)
    return builder.compile(checkpointer=checkpointer or InMemorySaver(), name="trip_planner")
