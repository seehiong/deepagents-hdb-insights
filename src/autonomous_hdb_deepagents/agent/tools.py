"""
tools.py
--------
Tool loading for the pipeline.

The three tools the nodes call are served from `local_store.py`, which reads
the seed CSVs directly -- there is no database.

Nodes call tools through `load_tools()` and invoke them with `.ainvoke(dict)`.
"""

from autonomous_hdb_deepagents.agent import local_store

_tools = None


class _LocalTool:
    """Adapts a local_store function to the `.name` / `.ainvoke(dict)` surface."""

    def __init__(self, name, fn):
        self.name = name
        self._fn = fn

    async def ainvoke(self, args: dict):
        return self._fn(**(args or {}))

    def invoke(self, args: dict):
        return self._fn(**(args or {}))


async def load_tools():
    global _tools
    if _tools is None:
        _tools = {
            "list-hdb-flats": _LocalTool("list-hdb-flats", local_store.list_hdb_flats),
            "get-mrt-towns": _LocalTool("get-mrt-towns", local_store.get_mrt_towns),
            "geospatial-query": _LocalTool(
                "geospatial-query", local_store.geospatial_query
            ),
        }
        print("[TOOLS] File-backed tools ready:", sorted(_tools))
    return _tools
