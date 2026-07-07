from agent import compute_tfidf_similarities, normalize_scores, blend_scores

def test_tfidf_similarity_ranks_relevant_higher():
    jd = "Python backend engineer with Django and REST API experience"
    resumes = {
        "strong": {"text": "Senior Python developer, Django REST APIs, 5 years backend"},
        "weak": {"text": "Graphic designer skilled in Photoshop and Illustrator"},
    }
    scores = compute_tfidf_similarities(jd, resumes)
    assert scores["strong"] > scores["weak"]

def test_normalize_scores_range():
    normalized = normalize_scores({"a": 5.0, "b": 15.0, "c": 25.0})
    assert normalized["a"] == 0.0
    assert normalized["c"] == 100.0

def test_blend_scores():
    assert blend_scores(tfidf_score=50, llm_score=80, tfidf_weight=0.4) == 68.0