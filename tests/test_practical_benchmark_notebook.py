import json
import re
from pathlib import Path


def test_kaggle_benchmark_notebook_is_valid_and_checks_adapter_base():
    notebook_path = Path(__file__).parents[1] / "notebooks" / "aurora-practical-benchmark-kaggle.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = notebook["cells"]
    source = "\n".join("".join(cell.get("source", [])) for cell in cells)
    code_source = "\n".join(
        "".join(cell.get("source", []))
        for cell in cells
        if cell.get("cell_type") == "code"
    )

    assert 'adapter_dir=ADAPTER_STORE/"adapters"/BASE_ID' in source
    assert 'adapter_base=adapter_config.get("base_model_name_or_path")' in source
    assert 'adapter_base != BASES[BASE_ID]' in source
    assert "adapter_config.json" in source
    assert "DATASET_REVISION" in source
    assert "ADAPTER_REVISION" in source
    assert "MODEL_REVISION" in source
    assert "reproducible_revisions_pinned" in source
    assert "revision=DATASET_REVISION" in source
    assert "revision=ADAPTER_REVISION" in source

    # The notebook is inference-only. Check executable code for training APIs,
    # rather than banning the word "training" in safety/report metadata.
    forbidden_training_calls = (
        r"\b(?:Trainer|SFTTrainer|TrainerCallback)\s*\(",
        r"\boptimizer\s*\.\s*step\s*\(",
        r"\bAccelerator\s*\(.*\bgradient_accumulation",
    )
    for pattern in forbidden_training_calls:
        assert re.search(pattern, code_source) is None

    assert 'comparison["training_authorized"]=False' in code_source
    assert 'comparison["capability_claim"]=False' in code_source
