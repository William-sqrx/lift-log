"""Leave-one-site-out folds and their inner hold-outs.

Outer fold for test site s: train videos = every video of the other four sites.
Inner hold-out inside it: one of those four sites is held out, the model is trained on the
other three. The inner model for (outer s, inner x) is trained on all sites but {s, x},
so it is the same model as for (outer x, inner s): one model per unordered pair of sites.
"""

from itertools import combinations

SITES = ["A", "B", "C", "D", "E"]
VIDEOS = ["A1", "A2", "B1", "B2", "C1", "C2", "D1", "E1"]


def site_of(v):
    return v[0]


def videos_of(sites):
    return [v for v in VIDEOS if site_of(v) in set(sites)]


def outer(test_site):
    """(train videos, test videos) for one outer fold."""
    assert test_site in SITES
    return videos_of([s for s in SITES if s != test_site]), videos_of([test_site])


def inner(test_site):
    """[(held-out inner site, train videos, inner validation videos)] for one outer fold.
    Never contains a video of the test site."""
    rest = [s for s in SITES if s != test_site]
    return [(x, videos_of([s for s in rest if s != x]), videos_of([x])) for x in rest]


def pair_models():
    """The 10 unordered pairs {s, x}; the model for a pair is trained on the other 3 sites."""
    return [frozenset(p) for p in combinations(SITES, 2)]


def pair_train(pair):
    return videos_of([s for s in SITES if s not in pair])
