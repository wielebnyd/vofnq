"""vofnq: quantum state-vector simulator whose gate parameters are qOFN
(``vofnq.vofn.QOFN``), a stepped K-level generalisation of the classical vOFN of
Zarzycki, Zak and Czerniak (2025). See docs/en/qOFN.md."""
from .vofn import QOFN, StepVOFN  # noqa: F401
from .grid import LevelGrid  # noqa: F401
