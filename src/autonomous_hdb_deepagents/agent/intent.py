import json
from langchain_core.messages import HumanMessage
from autonomous_hdb_deepagents.agent.state import PipelineState
from autonomous_hdb_deepagents.agent.llm import llm

MIN_PLAUSIBLE_PRICE = 10_000


def _normalise_price(value):
    """
    Coerce an extracted price to whole dollars.

    A value below MIN_PLAUSIBLE_PRICE is read as thousands: Singapore's
    cheapest recorded resale is about $5,000, so "900" can only mean $900,000.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower().replace(",", "").replace("$", "")
        multiplier = 1
        if text.endswith("k"):
            multiplier, text = 1_000, text[:-1]
        elif text.endswith("m"):
            multiplier, text = 1_000_000, text[:-1]
        try:
            value = float(text) * multiplier
        except ValueError:
            return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    if price <= 0:
        return None
    while price < MIN_PLAUSIBLE_PRICE:
        price *= 1_000
    return int(price)


async def intent_node(state: PipelineState) -> PipelineState:
    """
    Extract structured intent from the user query, including an optional
    target valuation year/month so the valuation_node can apply the right
    projection mode (historical / comparable / forward).
    """
    user_msg = None
    for m in state.messages:
        if isinstance(m, HumanMessage):
            user_msg = m.content
            break

    if not user_msg:
        return state

    prompt = f"""Extract user intent. Return JSON with all fields even if null:
{{
  "town": "string or null",
  "mrt_station": "string or null",
  "flat_type": "string or null",
  "max_price": "number or null",
  "mrt_radius": "number or null",
  "target_year": "4-digit year integer or null",
  "target_month": "month integer 1-12 or null"
}}

RULES:
- MRT mentions: "near <station> MRT", "next to <station>"
- Town mentions: "in <town>"
- Flat type: "4-room", "5 rm"
- Price: ALWAYS in whole dollars, never thousands. "$500k" and "500k" are
  500000. "under 600k" is 600000. "$1.2m" is 1200000. "900" alone is 900000,
  since no HDB flat sells for $900.
- Radius: "within 800m"
- Valuation year: "in 2028", "by 2030", "next year" -> set target_year
- If no year mentioned, set target_year to null (valuation_node defaults to current year)

User query: "{user_msg}"
Return JSON only.
"""

    resp = await llm.ainvoke(prompt)
    # AIMessage.content is typed str | list[str | dict] to allow multimodal
    # responses; a chat completion here is always plain text, but this keeps
    # a genuinely list-shaped response from raising AttributeError.
    raw_content = resp.content
    content = (raw_content if isinstance(raw_content, str) else str(raw_content)).strip()

    # Strip markdown fences if present
    if content.startswith("```"):
        content = content.strip("`").lstrip("json").strip()

    try:
        intent = json.loads(content)
    except Exception:
        print("[INTENT] JSON parse error:", content)
        intent = {}

    raw_price = intent.get("max_price")
    max_price = _normalise_price(raw_price)
    if raw_price is not None and max_price != raw_price:
        print(f"[INTENT] max_price {raw_price!r} read as {max_price:,}")

    print("[INTENT] Parsed intent ->", intent)

    town = intent.get("town")

    return PipelineState(
        messages=state.messages,
        flats=state.flats,
        enriched_flats=state.enriched_flats,
        town=town.upper() if town else None,
        flat_type=intent.get("flat_type"),
        max_price=max_price,
        mrt_radius=intent.get("mrt_radius"),
        mrt_station=intent.get("mrt_station"),
        target_year=intent.get("target_year"),
        target_month=intent.get("target_month"),
    )
