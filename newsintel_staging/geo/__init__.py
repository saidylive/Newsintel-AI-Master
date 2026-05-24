"""GeoNames-backed location resolution for the staging pipeline.

Per Step 2 design Q4=a, the gazetteer ships as ``data/BD.txt`` bundled
inside this package. It's the standard GeoNames country-dump format
(tab-separated, 19 columns) for Bangladesh (~59k features).

Public API: :class:`Gazetteer` and :func:`load_default_bd_gazetteer`.
"""

from .gazetteer import (
    DEFAULT_BD_TXT_PATH,
    BD_BBOX,
    Gazetteer,
    GazetteerRecord,
    load_default_bd_gazetteer,
)

__all__ = [
    "BD_BBOX",
    "DEFAULT_BD_TXT_PATH",
    "Gazetteer",
    "GazetteerRecord",
    "load_default_bd_gazetteer",
]
