# AAIA-Gated Software Capability Registry

Software and tool traces are learning inputs too. Before a capability can be staged for AURORA, AAIA must approve the exact artifact SHA-256 and exact automated test-report SHA-256. The candidate must also carry provenance, permission basis, privacy/safety/quality review, human approval, an independent evaluation plan and a least-privilege review.

Example:

```bash
python scripts/register_software_capability.py \
  --artifact capabilities/local_search.py \
  --test-report reports/local_search-tests.json \
  --aaia-gate-report experiments/software-aaia-gate.json \
  --capability-id local-search \
  --version 1.0 \
  --description "Read-only local document search"
```

The registry is append-only. Registration means `approved_staged_not_deployed`; it does not execute code, install a connector, grant permissions, or change model weights. Deployment must be a separate reviewed action. Tool traces use `--kind tool_trace` and require the same exact-hash controls.
