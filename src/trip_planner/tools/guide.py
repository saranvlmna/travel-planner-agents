"""Travel guide text from Wikivoyage."""

import re
from urllib.parse import quote

from trip_planner import config
from trip_planner.tools.http import error, get_json

URL = "https://en.wikivoyage.org/w/api.php"
DEFAULT_SECTIONS = ["Understand", "Climate", "Get in", "Get around", "See", "Do", "Eat", "Stay safe"]
HEADING = re.compile(r"^(=+)\s*(.+?)\s*\1\s*$")


def _split_sections(extract: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current = None
    for line in extract.splitlines():
        match = HEADING.match(line.strip())
        if match and len(match.group(1)) == 2:  # top-level "== Heading =="
            current = match.group(2)
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {name: "\n".join(lines).strip() for name, lines in sections.items()}


def travel_guide(place: str, sections: list[str] | None = None) -> dict:
    wanted = sections or DEFAULT_SECTIONS
    params = {
        "action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "wiki",
        "redirects": 1, "format": "json", "titles": place,
    }
    try:
        pages = get_json(URL, params)["query"]["pages"]
    except Exception as exc:  # noqa: BLE001
        return error(f"Travel guide unavailable for {place}", exc)
    page = next(iter(pages.values()), {})
    if "missing" in page or not page.get("extract"):
        return error(f"No Wikivoyage guide found for {place}")

    found = _split_sections(page["extract"])
    present = [name for name in wanted if found.get(name)]
    # Share the character budget so one long section can't crowd out the rest.
    share = config.GUIDE_MAX_CHARS // max(len(present), 1)
    result = {name: found[name][:share] for name in present}
    title = page.get("title", place)
    return {"title": title, "url": f"https://en.wikivoyage.org/wiki/{quote(title.replace(' ', '_'))}", "sections": result}
