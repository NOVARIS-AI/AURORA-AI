# Running AURORA dataset discovery on GitHub Actions

AURORA has a manually triggered, bounded discovery workflow at
`.github/workflows/bounded-dataset-discovery.yml`.

## Start a run

1. Open the repository's **Actions** tab.
2. Select **bounded-dataset-discovery**.
3. Choose a maximum of 1–4 dataset cards and 1–3 sample rows per dataset.
4. Select **Run workflow**.

The job searches public Hugging Face dataset metadata and its bounded viewer API,
then runs the staged sample records through ADIPE and AAIA's pre-review gate.

## Safety and output

- The workflow has read-only repository permissions and is manually triggered.
- It does not download complete datasets, approve training, or change model weights.
- The runner prints only aggregate counts and deletes its temporary working directory
  when the job exits.
- Raw samples, manifests and review packs are deliberately not uploaded as public
  workflow artifacts because the current privacy scan is heuristic, not comprehensive.
- Dataset-card licence claims are leads for review, not proof of permission.
- AAIA's pending evidence means the candidates remain blocked until the required
  source-level rights, privacy, safety, quality, provenance and evaluation review
  is completed.

A successful workflow run proves the discovery and pre-review pipeline executed.
It does not mean AURORA has been trained.
