from rakshak_edge.graph import graph
from rakshak_edge.schema import TriageOutput
from rakshak_edge.state import TriageState


async def run_pipeline(message: str) -> TriageState:
    """Run the graph; return its final state, retry count and verifier errors included."""
    initial: TriageState = {"message": message, "retry_count": 0}
    return await graph.ainvoke(initial)


async def triage(message: str) -> TriageOutput:
    return (await run_pipeline(message))["output"]
