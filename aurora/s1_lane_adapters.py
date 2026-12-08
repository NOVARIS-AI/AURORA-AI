"""Lane-aware normalizers for AURORA's remaining S1 capability lanes.

This module defines deterministic text/metadata views for future source adapters.
It does not download media, execute source code, or grant training permission.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from aurora.frontier_corpus_stream import _collect_media_references, _safe_value

EXTENDED_LANE_CATALOGUE = [
    {"lane":"audio_speech","modality":"audio_text","adapter":"speech_transcript","sources":[{"name":"Emilia","id":"amphion/Emilia-Dataset"},{"name":"Common Voice 17","id":"mozilla-foundation/common_voice_17_0"}]},
    {"lane":"music","modality":"audio_text","adapter":"music_caption_metadata","sources":[{"name":"MusicCaps","id":"google/MusicCaps"},{"name":"Free Music Archive","id":"FMA"}]},
    {"lane":"video_motion","modality":"video_text","adapter":"video_caption_temporal","sources":[{"name":"FineVideo","id":"HuggingFaceFV/finevideo"},{"name":"InternVid","id":"OpenGVLab/InternVid"}]},
    {"lane":"science_physics","modality":"text_structured","adapter":"scientific_explanation","sources":[{"name":"SciQ","id":"allenai/sciq"},{"name":"CAMEL-AI Physics","id":"camel-ai/physics"},{"name":"arXiv bulk","id":"arXiv"}]},
    {"lane":"biology_microscopy","modality":"image_text_sequence","adapter":"biology_observation","sources":[{"name":"Human Protein Atlas","id":"HPA"},{"name":"UniRef50","id":"UniProt/UniRef50"}]},
    {"lane":"chemistry_molecules","modality":"molecule_graph_text","adapter":"molecule_representation","sources":[{"name":"QM9","id":"deepchem/qm9"},{"name":"ChEMBL","id":"ChEMBL"},{"name":"Open Catalyst OC20/OC22","id":"OC20/OC22"}]},
    {"lane":"geospatial","modality":"geospatial_image","adapter":"geo_observation","sources":[{"name":"SatlasPretrain","id":"allenai/satlaspretrain"},{"name":"BigEarthNet","id":"reben-reben/BigEarthNet"}]},
    {"lane":"sensors_timeseries","modality":"sensor_timeseries","adapter":"timestamped_signal","sources":[{"name":"Monash Time Series Repository","id":"monash_tsf"},{"name":"PhysioNet","id":"PhysioNet"}]},
    {"lane":"robotics_actions","modality":"video_sensor_action","adapter":"robot_trajectory","sources":[{"name":"Open X-Embodiment","id":"jxu124/OpenX-Embodiment"},{"name":"DROID","id":"cadene/droid"}]},
    {"lane":"three_d_spatial","modality":"3d_geometry","adapter":"spatial_geometry","sources":[{"name":"Objaverse-XL","id":"allenai/objaverse-xl"},{"name":"ABC CAD Dataset","id":"ABC"}]},
    {"lane":"graphs_networks","modality":"graph_text","adapter":"graph_structure","sources":[{"name":"Open Graph Benchmark","id":"snap-stanford/ogb"},{"name":"Wikidata5M","id":"intfloat/wikidata5m"}]},
    {"lane":"documents","modality":"document_image_text","adapter":"document_layout_text","sources":[{"name":"Dolma","id":"allenai/dolma"},{"name":"peS2o","id":"allenai/peS2o"},{"name":"DocVQA","id":"lmms-lab/DocVQA"}]},
    {"lane":"haptics","modality":"tactile_sensor","adapter":"tactile_observation","sources":[{"name":"Touch and Go","id":"Touch-and-Go"},{"name":"ObjectFolder","id":"ObjectFolder"},{"name":"VisGel","id":"VisGel"}]},
    {"lane":"real_time_streams","modality":"synchronized_multistream","adapter":"timestamped_event","sources":[{"name":"Ego4D","id":"Ego4D"},{"name":"ActivityNet-Captions","id":"iejMac/CLIP-ActivityNet"}]},
    {"lane":"long_context_memory","modality":"long_text_code","adapter":"long_context_document","sources":[{"name":"Long-Data-Collections","id":"togethercomputer/Long-Data-Collections"},{"name":"RULER","id":"RULER"}]},
]

_FIELD_MAP = {
    "audio_speech": ("transcription","transcript","sentence","text","caption"),
    "music": ("caption","description","text","title","tags","genre"),
    "video_motion": ("caption","description","transcript","text","action","summary"),
    "science_physics": ("question","problem","abstract","explanation","solution","answer","text","content"),
    "biology_microscopy": ("caption","description","observation","label","species","tissue","text"),
    "chemistry_molecules": ("smiles","canonical_smiles","formula","molecule","description","property","text"),
    "geospatial": ("caption","description","location","instruction","label","text"),
    "sensors_timeseries": ("description","signal_name","sensor","target","label","text","series"),
    "robotics_actions": ("language_instruction","instruction","task","action","description","text"),
    "three_d_spatial": ("name","object_name","description","caption","geometry","mesh","text"),
    "graphs_networks": ("question","description","label","node","edge","relation","text"),
    "documents": ("question","answer","ocr","text","document_text","caption","description"),
    "haptics": ("instruction","task","tactile_description","contact","force","text","label"),
    "real_time_streams": ("event","caption","transcript","message","text","description"),
    "long_context_memory": ("long_text","document","content","text","code","body"),
}

def _pick(row: dict[str, Any], keys: tuple[str, ...]) -> list[tuple[str, Any]]:
    result = []
    for key in keys:
        value = row.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if hasattr(value, "tolist") and callable(value.tolist):
            value = value.tolist()
        if isinstance(value, (str, int, float, bool)):
            rendered = str(value).strip()
        else:
            rendered = json.dumps(_safe_value(value), ensure_ascii=False, sort_keys=True)
        if rendered:
            result.append((key, rendered[:50000]))
    return result

def normalize_extended_record(lane: str, row: dict[str, Any], index: int,
                              source_meta: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Return the stable six-field S1 envelope for one extended-lane row."""
    spec = next((item for item in EXTENDED_LANE_CATALOGUE if item["lane"] == lane), None)
    if spec is None or not isinstance(row, dict):
        raise ValueError(f"Unsupported extended S1 lane: {lane}")
    fields = _pick(row, _FIELD_MAP[lane])
    text = "\n".join(f"{key}: {value}" for key, value in fields)
    media_names = {
        "audio_speech": ["audio"], "music": ["audio"], "video_motion": ["video"],
        "biology_microscopy": ["image"], "geospatial": ["image"],
        "robotics_actions": ["video"], "three_d_spatial": [],
        "documents": ["image"], "haptics": [], "real_time_streams": ["video","audio"],
    }.get(lane, [])
    media_paths = _collect_media_references(row, media_names) if media_names else []
    safe_row = _safe_value(row)
    if not text and not media_paths:
        # Preserve useful structured/scientific rows without dumping arbitrary
        # oversized objects or binary payloads into the text view.
        text = json.dumps(safe_row, ensure_ascii=False, sort_keys=True)[:50000]
    if not text.strip() and not media_paths:
        return None
    digest_payload = json.dumps({"lane":lane,"text":text,"media_paths":media_paths},
                                ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")
    digest = hashlib.sha256(digest_payload).hexdigest()
    metadata = {
        "adapter": spec["adapter"],
        "source_row_index": index,
        "sample_sha256": digest,
        "source_candidates": [item["id"] for item in spec["sources"]],
        "rights_status": "not_established",
        "privacy_status": "not_independently_reviewed",
        "quality_status": "not_independently_reviewed",
        "training_status": "not_approved",
        "training_candidate": False,
        "training_exclusion_reason": "extended_lane_source_not_yet_verified",
        "media_payload_policy": "reference_only_no_binary_write",
    }
    metadata.update(_safe_value(source_meta or {}))
    metadata["source_row_index"] = index
    metadata["sample_sha256"] = digest
    metadata["training_candidate"] = False
    metadata["training_status"] = "not_approved"
    return {
        "id": f"aurora_{lane}_{index:06d}_{digest[:12]}",
        "lane": lane,
        "modality": spec["modality"],
        "text": text,
        "media_paths": media_paths,
        "metadata": metadata,
    }
