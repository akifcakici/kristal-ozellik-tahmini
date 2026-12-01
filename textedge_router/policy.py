from dataclasses import dataclass
from enum import Enum
import re


class Intent(str, Enum):
    DIRECT_LOOKUP = "direct_lookup"
    AGGREGATION = "aggregation"
    COMPARISON = "comparison"
    CROSS_PROPERTY = "cross_property"
    MULTI_HOP = "multi_hop"
    SEMANTIC = "semantic"


class Method(str, Enum):
    STRUCTURED = "structured"
    GRAPH = "graph"
    VECTOR = "vector"
    HYBRID = "hybrid"
    HYDE = "hyde"
    LLM_PROP = "llm_prop"


@dataclass(frozen=True)
class QueryPlan:
    intent: Intent
    candidates: tuple[Method, ...]


def plan_query(question, material_is_indexed=True):
    q = question.lower()
    if re.search(r"\bthen\b|multi.hop|ardından|sonra", q): intent = Intent.MULTI_HOP
    elif re.search(r"average|mean|maximum|minimum|how many|total|ortalama|kaç", q): intent = Intent.AGGREGATION
    elif re.search(r"compare|between|karşılaştır", q): intent = Intent.COMPARISON
    elif re.search(r"cross.property|correlat|ilişki", q): intent = Intent.CROSS_PROPERTY
    elif re.search(r"mp-[\w-]+", q): intent = Intent.DIRECT_LOOKUP
    else: intent = Intent.SEMANTIC
    methods = {
        Intent.DIRECT_LOOKUP: (Method.STRUCTURED,), Intent.AGGREGATION: (Method.STRUCTURED,),
        Intent.COMPARISON: (Method.GRAPH, Method.HYBRID),
        Intent.CROSS_PROPERTY: (Method.GRAPH, Method.HYBRID),
        Intent.MULTI_HOP: (Method.GRAPH, Method.HYBRID),
        Intent.SEMANTIC: (Method.HYBRID, Method.VECTOR, Method.HYDE),
    }[intent]
    return QueryPlan(intent, methods if material_is_indexed else (Method.LLM_PROP, *methods))
