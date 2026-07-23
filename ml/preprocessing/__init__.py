"""Dataset construction.

    download_public_datasets.py   WikiANN (bn+en), MultiCoNER, Re-DocRED,
                                  SemEval-2010-8, gazetteer seed
    prepare_ner_dataset.py        silver NER spans → unified BIO train/valid/test
    prepare_re_dataset.py         entity pairs → [E1]/[E2]-marked relation examples
    prepare_evidence_dataset.py   (target, sentence) pairs with evidence labels

Silver labels come from the LLM teacher pass in ``newsintel_staging`` — the LLM
is used only to *build* these datasets, never at inference time. See
docs/architecture/ml-pipeline.md.
"""
