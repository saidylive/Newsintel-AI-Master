"""Build a heterogeneous co-occurrence knowledge graph from the promoted
incidents in Postgres.

Nodes are the *dimensions* an incident touches — its district, its event type,
and its entities (vehicle/weapon rows in ``event_entities``). Two nodes are
linked when they co-occur in the same incident; the edge weight is the number of
distinct incidents in which they co-occur. Districts and event types therefore
emerge as high-degree hubs, entities as leaves.

The aggregation is done in Python (not a Postgres self-join) so it runs
unchanged against the SQLite database the API tests use.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import EventEntity, NewsEvent

# Node kinds that can be projected out of an incident. "entities" pulls rows
# from event_entities; the rest are columns on news_events.
ATTR_DIMENSIONS = ("district", "division", "event_type", "event_subtype")
VALID_DIMENSIONS = (*ATTR_DIMENSIONS, "entities")
DEFAULT_DIMENSIONS = ("district", "event_type", "entities")


def _key(node_type: str, name: str) -> str:
    return f"{node_type}:{name.strip().lower()}"


def build_graph(
    db: Session,
    *,
    event_type: str | None = None,
    district: str | None = None,
    dimensions: tuple[str, ...] = DEFAULT_DIMENSIONS,
    min_incidents: int = 2,
    min_cooccurrence: int = 2,
    max_nodes: int = 150,
    max_edges: int = 600,
) -> dict:
    dims = tuple(d for d in dimensions if d in VALID_DIMENSIONS) or DEFAULT_DIMENSIONS
    attr_dims = [d for d in dims if d in ATTR_DIMENSIONS]
    want_entities = "entities" in dims

    # ── 1. Per-incident node membership from news_events columns ──────────────
    cols = [NewsEvent.id, *(getattr(NewsEvent, d) for d in ATTR_DIMENSIONS)]
    stmt = select(*cols)
    if event_type:
        stmt = stmt.where(NewsEvent.event_type == event_type)
    if district:
        stmt = stmt.where(NewsEvent.district == district)

    incident_nodes: dict[int, set[str]] = {}
    node_meta: dict[str, dict] = {}  # node id -> {type, label}

    for row in db.execute(stmt).all():
        members: set[str] = set()
        for dim in attr_dims:
            val = getattr(row, dim)
            if val is None or str(val).strip() == "":
                continue
            label = str(val).strip()
            nid = _key(dim, label)
            members.add(nid)
            node_meta.setdefault(nid, {"type": dim, "label": label})
        incident_nodes[row.id] = members

    # ── 2. Add entity nodes (vehicle/weapon) for the same filtered incidents ──
    if want_entities and incident_nodes:
        estmt = select(
            EventEntity.event_id,
            EventEntity.entity_type,
            EventEntity.entity_name,
            EventEntity.normalized_name,
        ).join(NewsEvent, EventEntity.event_id == NewsEvent.id)
        if event_type:
            estmt = estmt.where(NewsEvent.event_type == event_type)
        if district:
            estmt = estmt.where(NewsEvent.district == district)

        for eid, etype, ename, norm in db.execute(estmt).all():
            members = incident_nodes.get(eid)
            if members is None:
                continue
            name = (norm or ename or "").strip()
            if not name:
                continue
            ntype = (etype or "entity").strip().lower()
            nid = _key(ntype, name)
            members.add(nid)
            node_meta.setdefault(nid, {"type": ntype, "label": name})

    total_incidents = len(incident_nodes)

    # ── 3. Node degree = distinct incidents the node appears in ───────────────
    node_incidents: dict[str, set[int]] = {}
    for iid, members in incident_nodes.items():
        for nid in members:
            node_incidents.setdefault(nid, set()).add(iid)

    total_nodes = len(node_incidents)

    # ── 4. Keep nodes above the incident threshold, cap to the busiest ────────
    scored = sorted(
        ((nid, len(iset)) for nid, iset in node_incidents.items() if len(iset) >= min_incidents),
        key=lambda t: t[1],
        reverse=True,
    )
    nodes_truncated = len(scored) > max_nodes
    scored = scored[:max_nodes]
    keep = {nid for nid, _ in scored}

    # ── 5. Edges: co-occurrence among kept nodes within each incident ─────────
    edge_weight: Counter[tuple[str, str]] = Counter()
    for members in incident_nodes.values():
        present = sorted(m for m in members if m in keep)
        for pair in combinations(present, 2):
            edge_weight[pair] += 1

    edges_sorted = sorted(
        (
            {"source": a, "target": b, "weight": w}
            for (a, b), w in edge_weight.items()
            if w >= min_cooccurrence
        ),
        key=lambda e: e["weight"],
        reverse=True,
    )
    edges_truncated = len(edges_sorted) > max_edges
    edges = edges_sorted[:max_edges]

    # ── 6. Drop nodes left isolated so the canvas isn't dotted with singletons ─
    connected: set[str] = set()
    for e in edges:
        connected.add(e["source"])
        connected.add(e["target"])
    nodes = [
        {
            "id": nid,
            "label": node_meta[nid]["label"],
            "type": node_meta[nid]["type"],
            "incident_count": count,
        }
        for nid, count in scored
        if nid in connected
    ]

    return {
        "nodes": nodes,
        "edges": edges,
        "meta": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "total_nodes": total_nodes,
            "total_incidents": total_incidents,
            "truncated": nodes_truncated or edges_truncated,
            "dimensions": list(dims),
            "min_incidents": min_incidents,
            "min_cooccurrence": min_cooccurrence,
            "filters": {"event_type": event_type, "district": district},
        },
    }
