import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def qiskit_statevector(qc: QuantumCircuit) -> np.ndarray:
    return Statevector.from_instruction(qc.remove_final_measurements(inplace=False)).data
