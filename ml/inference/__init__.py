"""Inference-side ML: ONNX export and knowledge-graph assembly.

    export_and_serve.py   PyTorch → ONNX → INT8, plus the CPU FastAPI package
    kg_builder.py         entity linking and triple assembly over model output

The runtime serving package is ``newsintel_serving`` — it loads published
bundles by their ``model_manifest.json`` and deliberately does not depend on
torch or on any training code.
"""
