"""GHZ state with a drifting RY angle: fuzzy outcome profile + decision."""
import torch

from vofnq.circuit import Circuit, run
from vofnq.grid import LevelGrid
from vofnq.inference import decide
from vofnq.measure import probabilities
from vofnq.vofn import QOFN

device = "cuda" if torch.cuda.is_available() else "cpu"
G = LevelGrid(4)
for label, theta in [("crisp", torch.pi / 2),
                     ("small drift", QOFN.drift(torch.pi / 2, 0.04, G)),
                     ("large drift", QOFN.drift(torch.pi / 2, 0.45, G))]:
    c = Circuit(3).ry(theta, 0).cx(0, 1).cx(1, 2)
    st = run(c, G, device=device)
    p = probabilities(st)
    print(f"== {label} ({device})")
    for idx in (0, 7):
        q = p[idx]
        lo, hi = q.support(); clo, chi = q.core()
        print(f"  P(|{idx:03b}>): support [{lo:.4f}, {hi:.4f}] core [{clo:.4f}, {chi:.4f}] "
              f"direction {int(q.direction()):+d} centroid {float(q.centroid()):.4f}")
    d = decide(st)
    print(f"  decision: {d.label} (degree {d.degree:.2f})")
