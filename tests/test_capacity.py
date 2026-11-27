import pytest

from src.capacity import available_hours, covered_demand, update_hours


def test_single_subject_tutors_cover_up_to_demand():
    tutors = [(10, ["Maths"], 1), (4, ["maths"], 1), (6, ["Maths"], 0)]
    assert covered_demand(tutors, {"maths": {1: 20, 0: 3}}) == {"maths": {1: 14, 0: 3}}


def test_shared_tutors_avoid_false_shortfall():
    # a proportional split would give the first tutor 5 maths/5 physics and leave maths 5 short
    tutors = [(10, ["maths", "physics"], 0), (10, ["physics", "chemistry"], 0)]
    demand = {"maths": {0: 10}, "physics": {0: 10}, "chemistry": {0: 0}}
    assert covered_demand(tutors, demand) == demand


def test_shared_hours_are_not_double_counted():
    covered = covered_demand([(10, ["maths", "english"], 1)], {"maths": {1: 8}, "english": {1: 8}})
    assert covered["maths"][1] + covered["english"][1] == 10


def test_genders_use_their_own_tutors():
    assert covered_demand([(10, ["maths"], 0)], {"maths": {0: 5, 1: 5}}) == {"maths": {0: 5, 1: 0}}


def test_untaught_subject_uncovered_and_unneeded_subject_ignored():
    covered = covered_demand([(10, ["maths", "art"], 0)], {"physics": {0: 4}, "maths": {0: 2}})
    assert covered == {"physics": {0: 0}, "maths": {0: 2}}


def test_float_demand_rounded_up():
    assert covered_demand([(20, ["maths"], 0)], {"maths": {0: 10.2}}) == {"maths": {0: 11}}


def test_subjects_are_case_insensitive():
    assert covered_demand([(10, ["Maths"], 0)], {"MATHS": {0: 4}}) == {"maths": {0: 4}}


def test_row_order_does_not_change_total_covered():
    tutors = [(12, ["maths"], 1), (10, ["maths", "english"], 1), (9, ["english", "physics"], 1)]
    demand = {"maths": {1: 16}, "english": {1: 8}, "physics": {1: 4}}

    def total(covered):
        return sum(h for by_gender in covered.values() for h in by_gender.values())

    assert total(covered_demand(tutors, demand)) == total(covered_demand(tutors[::-1], demand)) == 28


def test_no_tutors_or_no_demand():
    assert covered_demand([], {}) == {}
    assert covered_demand([], {"maths": {0: 3}}) == {"maths": {0: 0}}


def test_new_tutor_adds_hours_to_each_subject():
    tutors = update_hours([], [(2, ["Maths", "science"], 1)])
    assert available_hours(tutors, "maths") == available_hours(tutors, "Science") == 2


def test_client_from_shared_tutor_reduces_every_subject():
    tutors = update_hours([(10, ["maths", "science"], 1)], [(-1, ["science", "maths"], 1)])
    assert tutors == [(9, ["maths", "science"], 1)]
    assert available_hours(tutors, "maths") == available_hours(tutors, "science") == 9


def test_same_combination_is_merged():
    tutors = [(5, ["maths", "science"], 0), (1, ["science", "maths"], 0)]
    assert update_hours(tutors, [(3, ["Science", "maths"], 0)]) == [(9, ["maths", "science"], 0)]


def test_change_only_affects_its_own_combination():
    tutors = [(10, ["maths"], 0), (10, ["maths", "english"], 0)]
    tutors = update_hours(tutors, [(-4, ["maths"], 0)])
    assert available_hours(tutors, "maths") == 16
    assert available_hours(tutors, "english") == 10


def test_available_hours_by_gender():
    tutors = [(10, ["maths"], 0), (4, ["maths", "english"], 1)]
    assert available_hours(tutors, "maths", 1) == 4
    assert available_hours(tutors, "maths") == 14
    assert available_hours(tutors, "physics") == 0


def test_cannot_take_more_than_combination_has():
    # the maths+english tutor's hours can't cover a maths-only entry
    with pytest.raises(ValueError, match="only 0 hours left"):
        update_hours([(5, ["maths", "english"], 0)], [(-1, ["maths"], 0)])


def test_fractional_changes_round_down():
    assert update_hours([], [(2.5, ["maths"], 0)]) == [(2, ["maths"], 0)]
    assert update_hours([(5, ["maths"], 0)], [(-1.5, ["maths"], 0)]) == [(3, ["maths"], 0)]


def test_combination_with_no_hours_left_is_dropped():
    assert update_hours([(5, ["maths"], 0)], [(-5, ["maths"], 0)]) == []


def test_shared_hours_shortfall_still_found():
    # per-subject totals show 10 maths and 10 science, but it's the same 10 hours
    tutors = update_hours([], [(10, ["maths", "science"], 0)])
    covered = covered_demand(tutors, {"maths": {0: 8}, "science": {0: 8}})
    assert covered["maths"][0] + covered["science"][0] == 10


def test_invalid_row_rejected():
    with pytest.raises(ValueError, match="gender"):
        covered_demand([(10, ["maths"], 2)], {})
