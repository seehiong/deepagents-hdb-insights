from langgraph.graph import StateGraph, END
from deepagents import CompiledSubAgent
from autonomous_hdb_deepagents.agent.state import PipelineState
from autonomous_hdb_deepagents.agent.intent import intent_node
from autonomous_hdb_deepagents.agent.mrt_resolver import mrt_resolve_node
from autonomous_hdb_deepagents.agent.resale import resale_node
from autonomous_hdb_deepagents.agent.mrt import mrt_node
from autonomous_hdb_deepagents.agent.valuation import valuation_node
from autonomous_hdb_deepagents.agent.summary import summary_node

# Pipeline:
#   intent -> mrt_resolve -> resale -> mrt -> valuation -> summary
#
# valuation_node is inserted between mrt and summary so that the LLM
# summary prompt receives XGBoost price estimates alongside each flat.
# If the model files are missing it logs a warning and passes through.

graph = StateGraph(PipelineState)
graph.set_entry_point("intent")

graph.add_node("intent",      intent_node)
graph.add_node("mrt_resolve", mrt_resolve_node)
graph.add_node("resale",      resale_node)
graph.add_node("mrt",         mrt_node)
graph.add_node("valuation",   valuation_node)
graph.add_node("summary",     summary_node)

graph.add_edge("intent",      "mrt_resolve")
graph.add_edge("mrt_resolve", "resale")
graph.add_edge("resale",      "mrt")
graph.add_edge("mrt",         "valuation")
graph.add_edge("valuation",   "summary")
graph.add_edge("summary",     END)

compiled_orchestrator = graph.compile()

orchestrator_subagent = CompiledSubAgent(
    name="orchestrator",
    description="Intent -> MRT Resolve -> Resale -> MRT Enrichment -> XGBoost Valuation -> Summary",
    runnable=compiled_orchestrator
)
