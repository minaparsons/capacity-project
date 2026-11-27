import pytest

from src.tutor import clean_tutor_row

# ---------- clean_tutor_row ----------


def test_clean_row_lowercases_and_deduplicates_subjects():
    assert clean_tutor_row(5, [" Maths", "maths", "English"], 0) == (5, ["maths", "english"], 0)


@pytest.mark.parametrize(
    "hours, subjects, gender, message",
    [
        (10, ["maths"], 2, "gender"),
        (10, ["maths"], "1", "gender"),
        (-1, ["maths"], 0, "hours"),
        (2.5, ["maths"], 0, "hours"),
        (10, [], 0, "at least one subject"),
    ],
)
def test_invalid_row_rejected(hours, subjects, gender, message):
    with pytest.raises(ValueError, match=message):
        clean_tutor_row(hours, subjects, gender)

