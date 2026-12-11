"""Default rule base: spread of outcome probabilities -> action."""
from .inference import MamdaniEngine, Rule, Term


def default_engine() -> MamdaniEngine:
    return MamdaniEngine(
        inputs={
            "support_width": [
                Term("small", -1, -1, 0.02, 0.05),
                Term("medium", 0.02, 0.05, 0.10, 0.20),
                Term("large", 0.10, 0.20, 2, 2),
            ],
            "deviation": [
                Term("small", -1, -1, 0.02, 0.05),
                Term("large", 0.02, 0.10, 2, 2),
            ],
        },
        output=[
            Term("continue", -1, -1, 0.2, 0.4),
            Term("recalibrate", 0.2, 0.4, 0.6, 0.8),
            Term("abort", 0.6, 0.8, 2, 2),
        ],
        rules=[
            Rule({"support_width": "small", "deviation": "small"}, "continue"),
            Rule({"support_width": "medium"}, "recalibrate"),
            Rule({"support_width": "large"}, "abort"),
            Rule({"deviation": "large"}, "abort"),
        ],
    )
