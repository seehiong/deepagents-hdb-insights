import json
from autonomous_hdb_deepagents.agent.state import PipelineState
from autonomous_hdb_deepagents.agent.tools import load_tools

def format_meters(meters):
    if meters < 1000:
        return f"{int(round(meters))}m"
    km = meters / 1000
    if km < 10:
        return f"{km:.1f}km"
    return f"{int(round(km))}km"

async def mrt_node(state: PipelineState) -> PipelineState:
    flats = state.flats
    radius = state.mrt_radius or 800

    print(f"[MRT] Enriching {len(flats)} flats (radius={radius})")

    tools = await load_tools()
    geo = tools["geospatial-query"]

    # Deduplicate coords
    uniq = {}
    for f in flats:
        lat, lon = f.get("lat"), f.get("lon")
        if lat and lon:
            uniq.setdefault((lat, lon), []).append(f)

    coord_results = {}

    for (lat, lon) in uniq:
        res = await geo.ainvoke({
            "mode": "nearest_mrt",
            "lat": lat,
            "lon": lon,
            "radius": radius
        })

        if isinstance(res, str):
            try: res = json.loads(res)
            except: res = []

        if not res:
            # dist_km stays None so valuation_node falls back to the
            # island-wide median rather than inventing a distance.
            coord_results[(lat, lon)] = {
                "nearest_mrt": None,
                "dist_km": None,
                "dist_formatted": "N/A",
            }
            continue

        best = res[0]
        raw = best.get("dist_m")

        unit = best.get("dist_unit", "m")
        meters = raw * 1000 if unit == "km" else raw

        coord_results[(lat, lon)] = {
            "nearest_mrt": best.get("label"),
            # dist_formatted is lossy by design ("1.3km"); dist_km carries the
            # unrounded value the model consumes.
            "dist_km": meters / 1000.0,
            "dist_formatted": format_meters(meters),
        }

    # Attach results
    enriched = []
    for f in flats:
        lat, lon = f.get("lat"), f.get("lon")
        extra = coord_results.get((lat, lon), {})
        f["nearest_mrt"] = extra.get("nearest_mrt")
        f["dist_km"] = extra.get("dist_km")
        f["dist_formatted"] = extra.get("dist_formatted")
        enriched.append(f)

    if enriched:
        e = enriched[0]
        print(f"[MRT] Example: {e['street_name']} -> {e['nearest_mrt']} ({e['dist_formatted']})")

    state.enriched_flats = enriched
    return state
