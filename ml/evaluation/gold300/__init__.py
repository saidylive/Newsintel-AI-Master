"""Gold-300 — infrastructure for a human-annotated gold benchmark.

Proposed design: 50 pilot + 250 held-out test articles, stratified over
accident / disaster / crime / crop_report / non_target candidates, drawn from
both rule-accepted and rule-rejected pools. This package ships tooling only;
no annotations exist until humans produce them.

    python -m ml.evaluation.gold300 sample|export|validate|agreement|adjudicate|evaluate

``crop_report`` is an extension track: the event classifier supports only
accident/disaster/crime, so every scorer reports crop_report separately.
"""
