import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow

from .tutor import clean_tutor_row

# Capacity as a flow network: source -> tutor row (its hours) -> subjects it teaches
# for its gender -> sink (that subject x gender's hours). Max flow shares each tutor's
# hours out in the best way, so nothing is double-counted or split in advance.
# Tutor rows are anonymous: a row is a graph node only for the duration of the call.


def covered_demand(tutors, demand):
    """Most of each subject x gender's demand the tutors can cover between them.

    tutors: (hours available, subjects, gender) rows. demand: {subject: {gender: weekly hours}},
    e.g. the forecast for next month; rounded up to whole hours.
    Returns {subject: {gender: hours covered}} with the same keys as demand.
    Shortfall is demand - covered. Where shared tutors could cover either of two
    subjects, which one ends up short is not unique.
    """
    rows = [clean_tutor_row(*row) for row in tutors]
    demand = _whole_hours(demand)
    targets = _keys(demand)
    graph, sink = _build_graph(rows, targets, demand)
    flow = maximum_flow(graph, 0, sink).flow.toarray()
    first = len(rows) + 1
    covered = {s: {} for s in demand}
    for j, (s, g) in enumerate(targets):
        covered[s][g] = int(flow[first + j, sink])
    return covered


def update_hours(tutors, entries):
    """Apply changes in available weekly hours; return rows merged by subject combination.

    entries: (hours, subjects, gender). Positive adds hours (new tutor, client ends),
    negative takes them off (confirmed client, tutor cuts hours). Hours are rounded
    down so capacity is never overstated. Rows with the same subjects and gender are
    merged; rows left with 0 hours are dropped. A combination can't go below 0.
    """
    pool = {}
    for hours, subjects, gender in (clean_tutor_row(*row) for row in tutors):
        key = (tuple(sorted(subjects)), gender)
        pool[key] = pool.get(key, 0) + hours
    for hours, subjects, gender in entries:
        _, subjects, gender = clean_tutor_row(0, subjects, gender)
        key = (tuple(sorted(subjects)), gender)
        before, change = pool.get(key, 0), math.floor(hours)
        if before + change < 0:
            raise ValueError(f"only {before} hours left for {list(key[0])} tutors "
                             f"with gender {gender}, cannot take {-change}")
        pool[key] = before + change
    return [(h, list(s), g) for (s, g), h in pool.items() if h > 0]


def available_hours(tutors, subject, gender=None):
    """Weekly hours available for one subject, counting every tutor who teaches it.

    Shared tutors count in full for each of their subjects, so totals for different
    subjects can't be added together; use covered_demand to check several at once.
    gender: 0 or 1, or None for both.
    """
    subject = subject.strip().lower()
    return sum(h for h, s, g in (clean_tutor_row(*row) for row in tutors)
               if subject in s and gender in (None, g))


def _whole_hours(by_subject):
    return {s.lower(): {g: math.ceil(h) for g, h in by_gender.items()}
            for s, by_gender in by_subject.items()}


def _keys(by_subject):
    return [(s, g) for s, by_gender in by_subject.items() for g in by_gender]


def _build_graph(rows, targets, sink_hours):
    """Nodes: 0 source, 1..n tutor rows, then one per (subject, gender) target, then sink."""
    first = len(rows) + 1
    node = {key: first + j for j, key in enumerate(targets)}
    sink = first + len(targets)
    edges = {}
    for i, (hours, subjects, gender) in enumerate(rows, start=1):
        edges[0, i] = hours
        for s in subjects:
            if (s, gender) in node:  # subjects nobody needs are left out
                edges[i, node[s, gender]] = hours
    for (s, g), j in node.items():
        edges[j, sink] = sink_hours[s][g]
    src, dst = zip(*edges) if edges else ((), ())
    graph = csr_matrix((np.array(list(edges.values()), dtype=np.int32), (src, dst)),
                       shape=(sink + 1, sink + 1))
    return graph, sink
