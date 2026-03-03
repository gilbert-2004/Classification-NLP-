from src.preprocess import clean_text


def test_clean_text_lowercase():
    assert clean_text("Chaussures SPORT") == "chaussures sport"


def test_clean_text_removes_digits():
    result = clean_text("Taille 42")
    assert "42" not in result


def test_clean_text_removes_punctuation():
    result = clean_text("Chapeau, écharpe!")
    assert "," not in result
    assert "!" not in result


def test_clean_text_removes_stopwords():
    result = clean_text("les chaussures de sport")
    assert "les" not in result
    assert "de" not in result
