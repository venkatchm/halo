from pathlib import Path

import pytest

from eval.bfcl_eval import main

BFCL = Path(__file__).resolve().parents[1] / "data" / "raw" / "bfcl"


@pytest.mark.skipif(not (BFCL / "possible_answer").is_dir(), reason="BFCL not downloaded (make bfcl)")
def test_gold_answers_score_one():
    rep = main(["--bfcl-dir", str(BFCL), "--selftest"])
    assert rep["macro_exact_acc_mean"] == 1.0
