# A tutor is just a row of (weekly hours available, subjects, gender) - no identity is kept.
# clean_tutor_row checks a row; capacity.py turns rows into covered demand.


def clean_tutor_row(hours, subjects, gender):
    """Validate a (hours, subjects, gender) row; return it with subjects lower-cased and de-duplicated."""
    if gender not in (0, 1):
        raise ValueError(f"gender must be 0 or 1, got {gender!r}")
    if not isinstance(hours, int) or hours < 0:
        raise ValueError(f"hours must be a whole number >= 0, got {hours!r}")
    subjects = list(dict.fromkeys(s.strip().lower() for s in subjects))
    if not subjects:
        raise ValueError("tutor must teach at least one subject")
    return hours, subjects, gender

