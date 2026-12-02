"""table_main bolds the best value per column among adversarially trained models only (NOTES.md N25)."""
import json
import os

from src import aggregate


def _metrics(out, exp, seed, **vals):
    d = os.path.join(out, "runs", exp, f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump({"exp": exp, "seed": seed, **vals}, f)


def test_table_main_bolds_only_adversarially_trained_rows(tmp_path):
    out = str(tmp_path)
    # GTSRB seed-0 numbers: E0/E4 win clean, FGSM and patch without being robust
    _metrics(out, "E0_standard", 0, clean=99.32, fgsm=60.51, pgd20=17.09, autoattack=10.35, patch={"6": 60.40})
    _metrics(out, "E4_fd_clean", 0, clean=99.28, fgsm=82.49, pgd20=26.59, autoattack=10.30, patch={"6": 85.35})
    _metrics(out, "E3_base", 0, clean=90.02, fgsm=73.40, pgd20=66.79, autoattack=61.55, patch={"6": 61.50})
    _metrics(out, "E6_dat", 0, clean=91.77, fgsm=75.65, pgd20=68.00, autoattack=62.85, patch={"6": 59.35})
    res = os.path.join(out, "results")
    os.makedirs(res)
    aggregate.table_main(aggregate.load_all(out), res)
    md = open(os.path.join(res, "table_main.md"), encoding="utf-8").read()
    rows = {line.split("|")[1].strip(): line for line in md.splitlines() if line.startswith("| E")}
    assert "**" not in rows["E0 Standard"] and "**" not in rows["E4 FreqDebias-Clean"]
    for v in ("**91.77**", "**75.65**", "**68.00**", "**62.85**"):              # clean, FGSM, PGD-20, AA
        assert v in rows["E6 DAT (Arm B)"]
    assert "**61.50**" in rows["E3 Base-AT"]                                    # patch: best robust model
    assert aggregate.BOLD_NOTE in md
