from aurora.worldwide_metadata_enrichment import enrich_record_metadata, enrich_records


def test_normalizes_explicit_source_fields_and_keeps_provenance():
    row = {"region": "South America", "country_code": "br", "language": "PT_BR",
           "subject_id": "Botany", "education_mode": "community-transmitted"}
    result = enrich_record_metadata(row)
    assert result["fields"]["world_region"]["values"] == ["south_america"]
    assert result["fields"]["country_codes"]["values"] == ["BR"]
    assert result["fields"]["language_codes"]["values"] == ["pt-br"]
    assert result["fields"]["subject_ids"]["values"] == ["botany"]
    assert result["fields"]["learning_pathways"]["values"] == ["community_transmitted"]
    assert result["fields"]["world_region"]["source_field"] == "region"


def test_does_not_guess_from_publisher_url_or_free_text():
    row = {"publisher_country": "FR", "url": "https://example.fr",
           "author_affiliation": "Tokyo University", "content": "A text about Kenya and Swahili"}
    result = enrich_record_metadata(row)
    assert result["fields"] == {}
    assert set(result["unresolved_fields"]) == {
        "world_region", "country_codes", "language_codes", "subject_ids", "learning_pathways"
    }
    assert result["inference_from_free_text"] is False


def test_unknown_values_are_preserved_not_silently_dropped():
    result = enrich_record_metadata({"world_region": "Unknown island region",
                                     "learning_pathway": "craft apprenticeship"})
    assert result["fields"]["world_region"]["values"] == ["unknown_island_region"]
    assert result["fields"]["learning_pathways"]["values"] == ["craft_apprenticeship"]


def test_batch_report_never_approves_training():
    enriched, report = enrich_records([{"language_code": "yo"}, {"title": "untagged"}])
    assert len(enriched) == 2
    assert report["records_processed"] == 2
    assert report["training_approved"] is False
    assert report["training_started"] is False
    assert report["unresolved_field_counts"]["world_region"] == 2
