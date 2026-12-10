"""Varshney et al. (2011) C. elegans Somatic Connectome Ingestion & Provenance (M1).

Loads the canonical 279-neuron C. elegans connectome from `openworm/VarshneyEtAl2011`:
  - `W_chem[src, dst]` : Directed weighted chemical synapse count matrix (279 x 279, 2,194 edges)
  - `W_gap[src, dst]`  : Symmetric weighted gap-junction matrix (279 x 279, 514 undirected edges,
                         with the 3 superfluous self-loops (94, 106, 216) zeroed per `datareader.m`!)
  - `names`            : 279 neuron labels
  - `raw_types`        : Raw Varshney ganglion/LR/class codes (e.g., 'ARS', 'CLI', 'GUM')
  - `classes`          : Coarse class ('S' sensory, 'I' interneuron, 'M' motor, 'mixed')
  - `is_gaba`          : Confirmed GABAergic neurons from McIntire et al. (1993) (`GABA.m`, 26 neurons)
                         (All other chemical synapses keep polarity explicitly UNCERTAIN!)
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import scipy.io

DEFAULT_VARSHNEY_DIR = Path(r"D:\another_llm\data\connectome\varshney2011")


@dataclass
class ConnectomeDataset:
    name: str
    W_chem: np.ndarray       # [N, N] float64, src -> dst
    W_gap: np.ndarray        # [N, N] float64, symmetric
    names: List[str]
    raw_types: List[str]
    classes: List[str]
    is_gaba: np.ndarray      # [N] bool (confirmed GABAergic; non-GABA polarity remains uncertain!)
    sha256: Dict[str, str]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _parse_gaba_m(path: Path, expected_n: int = 279) -> np.ndarray:
    text = path.read_text(encoding="latin-1")
    m = re.search(r"GABAergic\s*=\s*\[(.*?)\]", text, flags=re.S)
    assert m is not None, f"Could not parse GABAergic vector in {path}"
    vals = [int(tok) for tok in re.findall(r"\b[01]\b", m.group(1))]
    assert len(vals) == expected_n, f"Expected {expected_n} entries in GABA.m, got {len(vals)}"
    return np.asarray(vals, dtype=np.bool_)


def _coarse_class(code: str) -> str:
    has_s = "S" in code[2:]
    has_i = "I" in code[2:]
    has_m = "M" in code[2:]
    flags = int(has_s) + int(has_i) + int(has_m)
    if flags == 1:
        return "S" if has_s else ("I" if has_i else "M")
    return "mixed"


def load_varshney_2011(data_dir: Path = DEFAULT_VARSHNEY_DIR) -> ConnectomeDataset:
    conn_p = data_dir / "ConnOrdered_040903.mat"
    type_p = data_dir / "NeuronTypeOrdered_040903.mat"
    gaba_p = data_dir / "GABA.m"
    assert conn_p.exists() and type_p.exists() and gaba_p.exists(), (
        f"Missing Varshney 2011 files in {data_dir}"
    )

    c_mat = scipy.io.loadmat(conn_p)
    t_mat = scipy.io.loadmat(type_p)

    W_chem = np.asarray(c_mat["A_init_t_ordered"].toarray(), dtype=np.float64)
    W_gap = np.asarray(c_mat["Ag_t_ordered"].toarray(), dtype=np.float64)
    # Remove 3 superfluous self-loops documented in Varshney's datareader.m (1-indexed 95, 107, 217)
    for idx in (94, 106, 216):
        W_gap[idx, idx] = 0.0
    np.fill_diagonal(W_chem, 0.0)
    np.fill_diagonal(W_gap, 0.0)

    names = [str(x[0][0]).strip() for x in c_mat["Neuron_ordered"]]
    raw_types = [str(x[0][0]).strip() for x in t_mat["NeuronType_ordered"]]
    classes = [_coarse_class(rt) for rt in raw_types]
    is_gaba = _parse_gaba_m(gaba_p, expected_n=len(names))

    assert W_chem.shape == (279, 279) and W_gap.shape == (279, 279)
    assert np.allclose(W_gap, W_gap.T), "Gap junction matrix must be symmetric"

    return ConnectomeDataset(
        name="C. elegans somatic connectome (Varshney et al. 2011)",
        W_chem=W_chem,
        W_gap=W_gap,
        names=names,
        raw_types=raw_types,
        classes=classes,
        is_gaba=is_gaba,
        sha256={
            "ConnOrdered_040903.mat": _sha256(conn_p),
            "NeuronTypeOrdered_040903.mat": _sha256(type_p),
            "GABA.m": _sha256(gaba_p),
        },
    )
