# Modern candidate compute benchmark

Run a synthetic forward/backward benchmark before planning a real AURORA
foundation-model run:

```bash
python scripts/benchmark_modern_candidate.py --device auto
```

The default 512-token sequence is a conservative execution smoke test. To
measure the configured 4096-token context on the selected runner:

```bash
python scripts/benchmark_modern_candidate.py --device cuda --sequence-length 4096 --measured-steps 5
```

The command uses random synthetic token IDs, checks finite loss and gradients,
and reports throughput and CUDA peak allocated/reserved memory when available.
It deliberately performs **no optimizer step**, writes no checkpoint, and
does not access any corpus. A successful short-sequence run does not establish
that a full-context training job will fit in memory or converge. Run the
full-context check on the actual intended training hardware and compare the
measured throughput with the compute estimate before authorizing pretraining.

This benchmark does not replace the rights, privacy, quality, tokenizer,
manifest, model-authorization, or corpus-scale gates in
`scripts/preflight_modern_pretraining.py`.
