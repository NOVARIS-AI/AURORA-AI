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
    {"lane":"audio_speech","modality":"audio_text","adapter":"speech_transcript","enabled":False,"training_candidate":False,"sources":[{"name":"common_voice_17_0","id":"mozilla-foundation/common_voice_17_0"},{"name":"datasets","id":"esb/datasets"},{"name":"open-asr-leaderboard","id":"hf-audio/open-asr-leaderboard"},{"name":"Emilia-Dataset","id":"amphion/Emilia-Dataset"}]},
    {"lane":"music","modality":"audio_text","adapter":"music_caption_metadata","enabled":False,"training_candidate":False,"sources":[{"name":"MusicCaps","id":"google/MusicCaps"},{"name":"WavCaps","id":"cvssp/WavCaps"},{"name":"AudioSkills","id":"nvidia/AudioSkills"},{"name":"audio-datasets","id":"gijs/audio-datasets"}]},
    {"lane":"video_motion","modality":"video_text","adapter":"video_caption_temporal","enabled":False,"training_candidate":False,"sources":[{"name":"finevideo","id":"HuggingFaceFV/finevideo"},{"name":"InternVid","id":"OpenGVLab/InternVid"},{"name":"aug_text","id":"wufeim/aug_text"},{"name":"ucf101","id":"nateraw/ucf101"}]},
    {"lane":"science_physics","modality":"text_structured","adapter":"scientific_explanation","enabled":False,"training_candidate":False,"sources":[{"name":"sciq","id":"allenai/sciq"},{"name":"Sci-Base","id":"opendatalab/Sci-Base"},{"name":"physics","id":"camel-ai/physics"},{"name":"openbookqa","id":"allenai/openbookqa"}]},
    {"lane":"biology_microscopy","modality":"image_text_sequence","adapter":"biology_observation","enabled":False,"training_candidate":False,"sources":[{"name":"HASSL-SingleCellBench","id":"tum-ai/HASSL-SingleCellBench"},{"name":"microscopy-datasets-index","id":"Laborator/microscopy-datasets-index"},{"name":"UniRef50","id":"UniProt/UniRef50"}]},
    {"lane":"chemistry_molecules","modality":"molecule_graph_text","adapter":"molecule_representation","enabled":False,"training_candidate":False,"sources":[{"name":"moldata-qm9","id":"liuganghuggingface/moldata-qm9"},{"name":"moldata-chembl_37","id":"liuganghuggingface/moldata-chembl_37"},{"name":"moldata-pcqm4mv2","id":"liuganghuggingface/moldata-pcqm4mv2"},{"name":"qm9","id":"deepchem/qm9"}]},
    {"lane":"geospatial","modality":"geospatial_image","adapter":"geo_observation","enabled":False,"training_candidate":False,"sources":[{"name":"bigearthnet","id":"torchgeo/bigearthnet"},{"name":"eurosat","id":"torchgeo/eurosat"},{"name":"EuroSAT","id":"luismidv/EuroSAT"},{"name":"BigEarthNet.txt","id":"BIFOLD-BigEarthNetv2-0/BigEarthNet.txt"},{"name":"satlaspretrain","id":"allenai/satlaspretrain"}]},
    {"lane":"sensors_timeseries","modality":"sensor_timeseries","adapter":"timestamped_signal","enabled":False,"training_candidate":False,"sources":[{"name":"monash_tsf","id":"Monash-University/monash_tsf"},{"name":"monash_tsf","id":"adgtest/monash_tsf"}]},
    {"lane":"robotics_actions","modality":"video_sensor_action","adapter":"robot_trajectory","enabled":False,"training_candidate":False,"sources":[{"name":"droid","id":"cadene/droid"},{"name":"OpenX-Embodiment","id":"jxu124/OpenX-Embodiment"},{"name":"PhysicalAI-Robotics-Open-H-Embodiment","id":"nvidia/PhysicalAI-Robotics-Open-H-Embodiment"},{"name":"droid_1.0.1","id":"lerobot/droid_1.0.1"},{"name":"SMART-Data","id":"TeleEmbodied/SMART-Data"}]},
    {"lane":"three_d_spatial","modality":"3d_geometry","adapter":"spatial_geometry","enabled":False,"training_candidate":False,"sources":[{"name":"objaverse","id":"allenai/objaverse"},{"name":"Objaverse-2026","id":"Objaverse-2026/Objaverse-2026"},{"name":"ShapeNetCore","id":"ShapeNet/ShapeNetCore"},{"name":"Mesh4Phys","id":"Mexapod/Mesh4Phys"},{"name":"shapenetcore-glb","id":"ShapeNet/shapenetcore-glb"}]},
    {"lane":"graphs_networks","modality":"graph_text","adapter":"graph_structure","enabled":False,"training_candidate":False,"sources":[{"name":"MUTAG","id":"graphs-datasets/MUTAG"},{"name":"PROTEINS","id":"graphs-datasets/PROTEINS"},{"name":"alchemy","id":"graphs-datasets/alchemy"},{"name":"graphinfer","id":"graphinfer/graphinfer"},{"name":"wikidata5m","id":"intfloat/wikidata5m"}]},
    {"lane":"documents","modality":"document_image_text","adapter":"document_layout_text","enabled":False,"training_candidate":False,"sources":[{"name":"Docmatix","id":"HuggingFaceM4/Docmatix"},{"name":"docvqa_train","id":"vidore/docvqa_train"},{"name":"arxivqa_train","id":"vidore/arxivqa_train"},{"name":"UDD","id":"danelcsb/UDD"},{"name":"DocVQA","id":"lmms-lab/DocVQA"}]},
    {"lane":"haptics","modality":"tactile_sensor","adapter":"tactile_observation","enabled":False,"training_candidate":False,"sources":[{"name":"ToucHD-Sim","id":"BAAI/ToucHD-Sim"},{"name":"OpenNeoData","id":"NeoteAIEmbodied/OpenNeoData"},{"name":"PhysicalAI-Robotics-Open-H-Embodiment","id":"nvidia/PhysicalAI-Robotics-Open-H-Embodiment"}]},
    {"lane":"real_time_streams","modality":"synchronized_multistream","adapter":"timestamped_event","enabled":False,"training_candidate":False,"sources":[{"name":"droid","id":"cadene/droid"},{"name":"PhysicalAI-Robotics-Open-H-Embodiment","id":"nvidia/PhysicalAI-Robotics-Open-H-Embodiment"},{"name":"CLIP-ActivityNet","id":"iejMac/CLIP-ActivityNet"}]},
    {"lane":"long_context_memory","modality":"long_text_code","adapter":"long_context_document","enabled":False,"training_candidate":False,"sources":[{"name":"LongAlign-10k","id":"zai-org/LongAlign-10k"},{"name":"Long-Data-Collections","id":"togethercomputer/Long-Data-Collections"},{"name":"LongBench","id":"THUDM/LongBench"},{"name":"RULER","id":"RULER"}]},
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
    media_paths = [item for item in media_paths if item.get("reference")]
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
