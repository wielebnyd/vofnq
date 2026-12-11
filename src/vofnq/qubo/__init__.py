"""vofnq.qubo: is a QUBO resolvable on a quantum annealer?

Precision after hardware autoscaling and robustness of solution comparisons to
control errors: systematic part as qOFN (alpha-cuts), random part as Gaussian.
Requires the optional dependency ``dimod`` (``pip install vofnq[qubo]``).
"""
from .fuzzy import flip_qofn, interval_qofn  # noqa: F401
from .noise import NoiseModel  # noqa: F401
from .report import compare_pair, compare_variants, from_cqm, precision_report, ranking_report  # noqa: F401
