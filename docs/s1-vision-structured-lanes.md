# S1 starter lanes 4–5: vision and structured data

The S1 builder now stages two additional source families:

- **Vision / diagrams:** `tasksource/ai2d`, a parquet-formatted AI2D release with image-question-answer records.
- **Structured data:** `bentrevett/wikitablequestions`, a parquet copy of WikiTableQuestions that avoids executing the legacy dataset loading script.

The builder resolves an immutable Hugging Face revision, reads the dataset-card metadata and README, and applies the automatic source policy. It does not execute dataset-provided Python scripts. Image features are kept lazy (including nested image columns); the builder records image references and hashes for inline bytes rather than decoding or writing image payloads. Table rows are normalized into readable Markdown tables with their question and answer.

## Automatic eligibility result

Both sources currently carry **CC BY-SA 4.0** upstream terms. The automatic policy deliberately excludes ShareAlike sources from the current training allowlist. They can be staged as research-only examples for schema/normalizer development, but their records are marked `training_candidate: false` with an exclusion reason. No data is silently promoted to training eligibility.

The Hugging Face AI2D card reports CC BY-SA 4.0 and points back to the original AI2D source. WikiTableQuestions' card identifies Creative Commons Attribution Share Alike 4.0; the parquet mirror says it is unchanged and follows the original dataset licence. Sources: [AI2D Hub card](https://huggingface.co/datasets/tasksource/ai2d), [WikiTableQuestions Hub card](https://huggingface.co/datasets/stanfordnlp/wikitablequestions), [parquet mirror](https://huggingface.co/datasets/bentrevett/wikitablequestions).

This is collection/normalization work, not media materialization, training authorization, or pretraining. The S1 workflow sample cap is increased to 200 so the four enabled starter lanes can each contribute up to 50 examples.
