from aurora.worldwide_relationships import build_relationship_graph


def test_links_shared_explicit_subject_and_language():
    graph=build_relationship_graph([
        {"source_id":"a","subject_ids":["biology"],"language_code":"en"},
        {"source_id":"b","subject_id":"biology","language_code":"en"},
    ])
    assert graph["summary"]["nodes"]==2
    assert {e["relation"] for e in graph["edges"]}=={"same_subject","same_language"}
    assert all(e["confidence"]=="candidate_not_semantically_verified" for e in graph["edges"])


def test_does_not_infer_links_from_prose_or_publisher_location():
    graph=build_relationship_graph([
        {"source_id":"a","content":"Both records mention Nigeria and mathematics","publisher_country":"NG"},
        {"source_id":"b","content":"Nigeria mathematics","publisher_country":"NG"},
    ])
    assert graph["edges"]==[]


def test_unknown_fields_and_training_status_remain_conservative():
    graph=build_relationship_graph([{"source_id":"a"},{"source_id":"b"}])
    assert graph["summary"]["candidate_edges"]==0
    assert graph["limits"]["training_approved"] is False
    assert all(node["training_approved"] is False for node in graph["nodes"])


def test_relationships_are_undirected_candidates():
    graph=build_relationship_graph([
        {"source_id":"a","country_code":"NG"},
        {"source_id":"b","country_code":"NG"},
        {"source_id":"c","country_code":"NG"},
    ])
    edges=graph["edges"]
    assert len(edges)==2
    assert all(e["directional"] is False for e in edges)
