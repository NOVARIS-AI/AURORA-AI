import json
from pathlib import Path

def test_kaggle_benchmark_notebook_is_valid_and_checks_adapter_base():
    notebook_path = Path(__file__).parents[1] / "notebooks" / "aurora-practical-benchmark-kaggle.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert 'adapter_dir=ADAPTER_STORE/"adapters"/BASE_ID' in source
    assert 'adapter_base=adapter_config.get("base_model_name_or_path")' in source
    assert 'adapter_base != BASES[BASE_ID]' in source
    assert 'adapter_config.json' in source
    assert "training" not in source[source.index("## Generate base-model predictions"):]
