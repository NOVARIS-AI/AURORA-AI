from aurora.adaptive_discovery import plan_adaptive_text_queries

def test_suggests_missing_cross_modal_support_topics_without_fetch_or_training():
 guidance={"cross_modal_text_topics":{"audio":["phonetics","acoustics"],"image":["image captions","optics"]}}
 rows=[{"title":"Basic optics and image captions","text":"Optics and visual image captions"}]
 result=plan_adaptive_text_queries(rows,guidance,max_queries=10)
 queries=[x["query"] for x in result["suggested_queries"]]
 assert any("phonetics" in q for q in queries)
 assert not any("image captions" in q for q in queries)
 assert result["summary"]["content_fetched"] is False
 assert result["summary"]["training_started"] is False

def test_query_planner_is_bounded_and_marks_suggestions_as_unapproved():
 guidance={"cross_modal_text_topics":{"video":["scene transcripts","subtitles"]}}
 result=plan_adaptive_text_queries([{"title":"nothing related"}],guidance,max_queries=1)
 assert len(result["suggested_queries"])<=1
 assert all(row["fetch_authorized"] is False for row in result["suggested_queries"])


def test_rare_term_suggestions_exclude_metadata_noise_and_identifiers():
 guidance={"cross_modal_text_topics":{}}
 rows=[{"title":"DOI 10.1234/biology.2026", "description":"primary sources methods reference DOI PMCID PMC123456"}]
 result=plan_adaptive_text_queries(rows,guidance,max_queries=20)
 queries=[x["query"] for x in result["suggested_queries"]]
 assert not any("doi" in q.lower() or "pmcid" in q.lower() or "reference" in q.lower() for q in queries)
 assert all(q.split()[0].isalpha() for q in queries)
