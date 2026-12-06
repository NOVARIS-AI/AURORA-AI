# Modality-by-modality Knowledge Ocean

AURORA's Knowledge Ocean is deliberately split into modality lanes. Each ingestion run works on one modality only. A text run cannot silently ingest image, audio, video, code, or sensor records.

## Current lane: text

The active text source registry is `configs/knowledge-ocean-source-registry.json`.

| Source | What it contributes | Trust/quality role | Reuse note | Adapter |
|---|---|---|---|---|
| English Wikipedia | Broad encyclopaedic explanations | Community-edited secondary reference with page history and citations; claims still need assessment | Generally CC BY-SA 4.0/GFDL; preserve attribution and share-alike obligations; check imported-content notices | Active |
| Wikidata | Entity labels, descriptions, aliases, statements and references | Structured community knowledge graph; statements can be incomplete or wrong | Structured data is CC0; media and linked works have separate terms | Active |
| English Wiktionary | Definitions, etymologies, pronunciations and translations | Dictionary reference; entry quality and completeness vary | Generally CC BY-SA/GFDL; check entry notices | Planned |
| NASA | Mission and space-science explanations | Primary institutional source for NASA missions and publications | Item-level third-party material and notices still matter | Catalogued; not ingested |
| NIST | Measurement, standards and technical reference material | Primary institutional source for NIST standards and reference work | Some Standard Reference Data and external material have distinct rights | Catalogued; not ingested |
| NCBI Bookshelf / NIH-hosted books | Biomedical reference text | Institutional hosting; underlying publishers/authors vary | Hosting does not make every book public domain; check each item | Catalogued; not ingested |

"Trusted source" is recorded as a source-quality/authority assessment, not a guarantee that every claim is correct. Source authority, claim verification, and reuse permission are three different fields.

## Current implementation

Run the text lane:

```bash
python scripts/collect_wikipedia_knowledge.py --max-pages 30
python scripts/collect_wikidata_knowledge.py --max-entities 30
```

The GitHub Actions workflow runs the two adapters as separate steps and uploads their records and reports together as a text-modality snapshot. Each adapter checks the source registry before it runs.

### Wikipedia adapter

Preserves bounded article extracts, page and revision IDs, revision URLs, categories, external links, detected reference markup, retrieval time, content hash and attribution metadata. A detected reference is not independently verified evidence.

### Wikidata adapter

Preserves bounded entity labels, descriptions, aliases, English Wikipedia links, statement ranks, mainsnaks, qualifiers, reference blocks, and detected reference URLs. The structured data is CC0. A reference URL or preferred-rank statement is not proof that the claim is true.

## The ingest-first, assess-without-erasing rule

The Knowledge Ocean does not silently delete content because it is uncertain, disputed, missing references, or low confidence. It preserves the source record and adds status metadata. The claim layer can distinguish supported, refuted, mixed, disputed, and insufficiently supported claims. This prevents "not yet verified" from being confused with "false".

This is not permission to present every ingested statement as fact. AURORA's answer/retrieval layer must display the appropriate uncertainty and source provenance.

## Training is a separate downstream use

Ingestion does not equal training approval. Public availability is not itself a training licence. Each source's terms, individual item notices, privacy, provenance, and intended use must be considered. The existing exact-sample rights gate remains required before the text trainer can update weights. The current adapters set `training_approved=false` and do not train the model.

## Later modality lanes

The registry lists future lanes such as image, audio, music, video, code, mathematics, scientific data, biological sequences, geospatial, sensor time series and 3D geometry. They remain planned until their own vetted source catalogue, ingestion adapter, provenance schema, quality checks and tests are implemented. We do not mix them into the text crawl.

## Official source references

- Wikimedia free APIs and dumps: https://enterprise.wikimedia.com/docs/data-dictionary/
- Wikidata data access and CC0 terms: https://www.wikidata.org/wiki/Wikidata:Data_access
- Wikimedia reuse and attribution: https://foundation.wikimedia.org/wiki/Terms_of_Use
- NIST item-specific copyright and licensing: https://www.nist.gov/open/copyright-fair-use-and-licensing-statements-srd-data-software-and-technical-series-publications
- U.S. government open-data licensing guidance: https://resources.data.gov/open-licenses/
