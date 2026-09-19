from langchain_core.messages import AIMessage
from autonomous_hdb_deepagents.agent.state import PipelineState
from autonomous_hdb_deepagents.agent.llm import llm

def _fmt_price(v):
    """Format a price as S$xxx,xxx. Rounds, since resale_price is a float."""
    if v is None:
        return "N/A"
    try:
        return f"S${round(float(v)):,}"
    except (TypeError, ValueError):
        return "N/A"

def _flat_row(index, flat):
    """One flat as an ordered list of (column, value) pairs."""
    val = flat.get("xgb_valuation") or {}
    inputs = val.get("inputs") or {}
    pct = val.get("listed_vs_estimate_pct")

    if not val:
        gap, verdict = "—", "not valued"
    elif not val.get("comparable_to_listed"):
        gap, verdict = "—", f"sold {val.get('listed_sale_year')}, not comparable"
    elif pct is None:
        gap, verdict = "—", "—"
    else:
        gap = f"{pct:+.1f}%"
        verdict = "above estimate" if pct > 0 else "below estimate"

    area = inputs.get("floor_area_sqm")
    storey = inputs.get("storey_avg")
    lease = val.get("remaining_lease")
    psf = val.get("psf")

    return [
        ("#", str(index)),
        ("Block / Street", f"{flat.get('block', '?')} {flat.get('street_name', '')}".strip()),
        ("Sold", flat.get("month") or "—"),
        ("Listed", _fmt_price(flat.get("resale_price"))),
        ("ML estimate", _fmt_price(val.get("estimated_price"))),
        ("Gap", gap),
        ("Verdict", verdict),
        ("MRT", flat.get("dist_formatted") or "N/A"),
        ("Area", f"{area:g} sqm" if area else "—"),
        ("Floor", f"~{storey:g}" if storey else "—"),
        ("Lease", f"{lease:g} yrs" if lease else "—"),
        ("Model", inputs.get("flat_model") or "—"),
        ("PSF", f"S${psf:,}" if psf else "—"),
    ]


def _flat_table(flats):
    """
    Render the per-flat comparison as Markdown.

    Every per-flat figure the answer can cite is formatted here rather than
    transcribed by the model, which writes only the prose around the table.
    """
    rows = [_flat_row(i, f) for i, f in enumerate(flats, 1)]
    if not rows:
        return ""
    headers = [c for c, _ in rows[0]]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(v for _, v in row) + " |")
    return "\n".join(lines)


def _caveats(flats):
    """Per-flat notes that belong under the table rather than in a column."""
    notes = []
    for i, flat in enumerate(flats, 1):
        val = flat.get("xgb_valuation") or {}
        assumed = val.get("assumed_fields")
        if assumed:
            notes.append(
                f"- Row {i}: {', '.join(assumed)} missing from the data and "
                f"filled with generic defaults, so its estimate is weaker."
            )
    return "\n".join(notes)


async def summary_node(state: PipelineState) -> PipelineState:
    flats = state.enriched_flats or []
    print("[SUMMARY] Summarizing", len(flats), "flats")

    if not flats:
        state.messages.append(
            AIMessage(content="No flats found matching your criteria."))
        return state

    shown = flats[:5]
    table = _flat_table(shown)
    caveats = _caveats(shown)
    location = state.mrt_station or state.town or "the area"

    vs = state.valuation_summary or {}
    mape = vs.get("mape_pct", "~5")
    valued = any(f.get("xgb_valuation") for f in shown)

    if valued:
        context = (
            f"\n\nHow to read the table:\n"
            f"- 'ML estimate' is an XGBoost estimate trained on 240k HDB resale "
            f"transactions; its typical holdout error is {mape}% (MAPE).\n"
            f"- 'Gap' is the listing against that estimate: negative means "
            f"listed below it (potential value), positive means above.\n"
            f"- A row reading 'not comparable' sold in an earlier year than the "
            f"valuation target, so the difference there is market growth over "
            f"time, not a discount. Never present it as one.\n"
            f"- Portfolio: {vs.get('flats_valued', 0)} of "
            f"{vs.get('flats_total', 0)} flats valued, estimates "
            f"{_fmt_price(vs.get('min_estimate'))} to "
            f"{_fmt_price(vs.get('max_estimate'))}, median "
            f"{_fmt_price(vs.get('median_estimate'))}."
        )
    else:
        context = ""

    if caveats:
        context += f"\n\nCaveats already shown to the user:\n{caveats}"

    prompt = f"""Write a short analysis of HDB resale flats near {location}.

The table below is already written and is shown to the user above your text.
Every figure the answer needs is in it.

{table}{context}

Rules:
- Refer to flats by row number.
- Do NOT restate a flat's price, estimate, gap, lease, floor, area, model or
  MRT distance -- the reader has the table. Describe what the numbers mean.
- Do not introduce any figure that is not in the table.
- No tables of your own.

Write 3-4 short paragraphs: the overall picture, which rows look like value or
look expensive and why, any pattern worth noting across the rows, and one
caveat a buyer should keep in mind.
"""

    resp = await llm.ainvoke(prompt)
    # AIMessage.content is typed str | list[str | dict] for multimodal
    # responses; a chat completion here is always plain text.
    raw_content = resp.content
    prose = (raw_content if isinstance(raw_content, str) else str(raw_content)).strip()

    parts = [f"### Flats near {location}", "", table]
    if caveats:
        parts += ["", caveats]
    parts += ["", prose]
    state.messages.append(AIMessage(content="\n".join(parts)))
    return state
