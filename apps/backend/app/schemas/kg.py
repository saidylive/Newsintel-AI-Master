from pydantic import BaseModel


class KGNode(BaseModel):
    """A vertex in the knowledge graph — a district, an event type, or an
    entity (vehicle/weapon). ``id`` is a stable "<type>:<lowercased-name>" key."""

    id: str
    label: str
    type: str
    incident_count: int


class KGEdge(BaseModel):
    """An undirected co-occurrence edge: ``source`` and ``target`` appeared
    together in ``weight`` distinct incidents. ``source`` < ``target`` by id."""

    source: str
    target: str
    weight: int


class KGMeta(BaseModel):
    node_count: int
    edge_count: int
    total_nodes: int
    total_incidents: int
    truncated: bool
    dimensions: list[str]
    min_incidents: int
    min_cooccurrence: int
    filters: dict[str, str | None]


class KGGraph(BaseModel):
    nodes: list[KGNode]
    edges: list[KGEdge]
    meta: KGMeta
