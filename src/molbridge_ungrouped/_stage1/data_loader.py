from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from .data_schema import MoleculeRecord


def load_candidate_records(candidate_csv: str | Path) -> List[MoleculeRecord]:
    df = pd.read_csv(candidate_csv)
    return [MoleculeRecord.from_dict(row.dropna().to_dict()) for _, row in df.iterrows()]
