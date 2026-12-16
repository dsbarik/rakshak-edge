from rakshak_edge.config import PARSE_NODE, VERIFY_NODE
from rakshak_edge.llm import get_llm
from rakshak_edge.prompts import build_parse_chain, verify_prompt
from rakshak_edge.schema import TriageOutput, VerifyResult
from rakshak_edge.state import TriageState

parse_chain = build_parse_chain(get_llm(**PARSE_NODE))
verify_chain = verify_prompt | get_llm(**VERIFY_NODE).with_structured_output(
    VerifyResult, method="json_schema"
)


async def parse_node(state: TriageState) -> dict:
    return {"parsed": await parse_chain.ainvoke({"input_text": state["message"]})}


async def verify_node(state: TriageState) -> dict:
    result: VerifyResult = await verify_chain.ainvoke(
        {"message": state["message"], "extracted": state["parsed"].summary()}
    )
    return {"verification_errors": result.errors}


def prioritize_node(state: TriageState) -> dict:
    parsed = state["parsed"]
    output = TriageOutput(
        intent=parsed.intent,
        hazards=parsed.hazards,
        resources=parsed.resources,
        priority_level=parsed.priority(),
    )
    return {"output": output}
