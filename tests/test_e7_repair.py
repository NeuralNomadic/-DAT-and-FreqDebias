"""E7 repairs to FreqDebias-AT (NOTES.md N33): defaults leave E5 unchanged, the switches do what they say, the
Gate-2 term-wise forward follows them, aggregate and e7_check handle E7. Synthetic data, CPU."""
import copy
import json
import os

import numpy as np
import pytest
import torch
import yaml

from src import aggregate
from src import e7_check as e7
from src import gate2_e5_audit as g2
from src.common import REPO_ROOT, load_config

CPU = torch.device("cpu")


def _setup(tmp_path, **over):
    from src.data import synthetic_train_val
    from src.models import build_model
    from src.train import load_fomixup_masks
    ds, _, st = synthetic_train_val(with_partner=True, n=64)
    masks = load_fomixup_masks(str(tmp_path), True, ds, CPU)
    cfg = {**load_config(os.path.join(REPO_ROOT, "configs", "E5_fd_at.yaml")), **over}
    torch.manual_seed(0)
    net = build_model(cfg, st["mean"], st["std"])
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False)))
    return cfg, net, masks, batch


def _step(cfg, net, masks, batch, seed=5):
    """One train_step with lr 0 on a copy of `net` (weights unchanged), fixed RNG."""
    from src.methods import build_method
    n = copy.deepcopy(net)
    m = build_method(cfg, n, CPU, {"fomixup_masks": masks})
    torch.manual_seed(seed)
    return m.train_step(batch, torch.optim.SGD(n.parameters(), lr=0.0),
                        torch.amp.GradScaler("cpu", enabled=False), amp=False)


def test_e7_config_differs_from_e5_only_by_the_two_repairs():
    a = yaml.safe_load(open(os.path.join(REPO_ROOT, "configs", "E5_fd_at.yaml")))
    b = yaml.safe_load(open(os.path.join(REPO_ROOT, "configs", "E7_fd_fixed.yaml")))
    diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
    assert diff == {"exp", "confidence_sampling", "kd_t2_scale"}
    assert b["confidence_sampling"] is False and b["kd_t2_scale"] is True


def test_defaults_are_off_so_e5_is_unchanged(tmp_path):
    from src.methods import build_method
    cfg, net, masks, _ = _setup(tmp_path)
    m = build_method(cfg, net, CPU, {"fomixup_masks": masks})
    assert m.kd_t2 is False and m.conf_keep_hard is False and m.conf_sampling is True


def test_tau2_scales_only_the_two_consistency_terms(tmp_path):
    cfg, net, masks, batch = _setup(tmp_path)
    a = _step(cfg, net, masks, batch)
    b = _step({**cfg, "kd_t2_scale": True}, net, masks, batch)
    t2 = cfg["tau"] ** 2
    assert a["l_at_x"] == pytest.approx(b["l_at_x"], rel=1e-5)
    assert a["l_at_xtilde"] == pytest.approx(b["l_at_xtilde"], rel=1e-5)
    assert b["l_consistency"] == pytest.approx(t2 * a["l_consistency"], rel=1e-4)
    assert b["l_att"] == pytest.approx(t2 * a["l_att"], rel=1e-4)
    extra = (t2 - 1) * (cfg["consistency_weight"] * a["l_consistency"] + cfg["delta"] * a["l_att"])
    assert b["loss"] == pytest.approx(a["loss"] + extra, rel=1e-4, abs=1e-6)


def test_keep_hard_takes_the_complement_and_keep_all_takes_everything(tmp_path):
    from src.methods import build_method
    cfg, net, masks, batch = _setup(tmp_path)
    x = batch["x"]
    easy = build_method(cfg, net, CPU, {"fomixup_masks": masks})._confidence_keep(x)
    hard = build_method({**cfg, "confidence_keep_hard": True}, net, CPU, {"fomixup_masks": masks})._confidence_keep(x)
    allk = build_method({**cfg, "confidence_sampling": False}, net, CPU, {"fomixup_masks": masks})._confidence_keep(x)
    assert len(easy) == len(hard) == 8 and set(easy.tolist()).isdisjoint(hard.tolist())
    assert torch.equal(allk, torch.arange(len(x)))
    # hard keeps the highest-entropy images
    net.eval()
    with torch.no_grad():
        p = torch.softmax(net(x, bn="B").float(), 1)
    ent = -(p * torch.log(p.clamp_min(1e-12))).sum(1)
    assert ent[hard].min() >= ent[easy].max() - 1e-6


def test_keep_frac_above_one_does_not_crash(tmp_path):
    from src.methods import build_method
    cfg, net, masks, batch = _setup(tmp_path, confidence_keep=1.5)
    keep = build_method(cfg, net, CPU, {"fomixup_masks": masks})._confidence_keep(batch["x"])
    assert len(keep) == len(batch["x"])


def test_e7_train_step_and_gate2_terms_agree(tmp_path):
    from src.methods import build_method
    _, net, masks, batch = _setup(tmp_path)
    cfg7 = load_config(os.path.join(REPO_ROOT, "configs", "E7_fd_fixed.yaml"))
    out = _step(cfg7, net, masks, batch)
    assert all(np.isfinite(v) for k, v in out.items() if isinstance(v, float))
    m = build_method(cfg7, copy.deepcopy(net), CPU, {"fomixup_masks": masks})
    torch.manual_seed(5)
    terms = g2.fd_terms(m, batch)
    assert sum(v.item() for v in terms.values()) == pytest.approx(out["loss"], abs=1e-4)


# ---------------------------------------------------------------------------------------------- aggregate
def _metrics(out, exp, seed, **vals):
    d = os.path.join(out, "runs", exp, f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "metrics.json"), "w") as f:
        json.dump({"exp": exp, "seed": seed, **vals}, f)


def test_aggregate_repair_table_is_seed_matched(tmp_path):
    out = str(tmp_path)
    for s, v in ((0, 60.0), (1, 62.0), (2, 64.0)):
        _metrics(out, "E5_fd_at", s, clean=90.0, pgd20=v, autoattack=v - 5, corruption_mean=70.0)
    _metrics(out, "E7_fd_fixed", 0, clean=91.0, pgd20=63.0, autoattack=58.0, corruption_mean=71.0)
    _metrics(out, "E7_fd_fixed", 2, clean=91.0, pgd20=67.0, autoattack=62.0, corruption_mean=71.0)
    res = os.path.join(out, "results")
    os.makedirs(res)
    rows = aggregate.load_all(out)
    aggregate.table_main(rows, res)
    aggregate.table_ablation(rows, res, aggregate.REPAIRS, "table_e5_repair", paired=True)
    md = open(os.path.join(res, "table_e5_repair.md"), encoding="utf-8").read()
    # E7 mean over seeds 0, 2 = 65; E5 over the same seeds = 62 -> +3.00 (not 65 - 60 = +5 against seed 0 only)
    assert "| 3.00 |" in md and "| 5.00 |" not in md
    assert "E7 FreqDebias-AT, repaired" in open(os.path.join(res, "table_main.md"), encoding="utf-8").read()


# ---------------------------------------------------------------------------------------------- e7_check
def test_e7_check_localised_recovery(tmp_path):
    inp = e7._smoke_inputs([0, 1, 2])
    grads = {"E5": [{"g1": 1.0, "g2": 1.0, "g3": 0.01, "g4": 0.001}],
             "E7": [{"g1": 1.0, "g2": 1.0, "g3": 0.2, "g4": 0.02}]}
    r = e7.analyse(inp, grads, str(tmp_path), quiet=True)
    assert r["verdict"] == "RECOVERS (localised)" and r["F1"] is True and r["F2"] is True
    assert r["P1"]["p"] < 0.01 and r["share_E5"] < 0.05 <= r["share_E7"]
    for f in ("e7_report.md", "e7_per_class.csv", "e7_grad_norms.csv", "e7_verdict.json"):
        assert os.path.exists(os.path.join(tmp_path, f))


def test_e7_check_verdict_rules():
    assert e7.verdict(None, True) == "INCOMPLETE"
    assert e7.verdict(1.0, False) == "RECOVERS (not localised)"
    assert e7.verdict(0.4, True) == "NO CLEAR CHANGE"
    assert e7.verdict(-1.2, True) == "WORSE THAN E5"


def test_e7_check_survives_missing_everything(tmp_path):
    inp = e7.collect(str(tmp_path), [0, 1, 2])
    r = e7.analyse(inp, {}, str(tmp_path / "res"), quiet=True)
    assert r["verdict"] == "INCOMPLETE" and r["F1"] is None and r["F2"] is None and r["P1"] is None


def test_e7_check_no_change_with_failed_fix_gets_caveats(tmp_path):
    inp = e7._smoke_inputs([0])
    inp["metrics"]["E7_fd_fixed"][0]["autoattack"] = inp["metrics"]["E5_fd_at"][0]["autoattack"] + 0.3
    inp["curriculum"]["E7_fd_fixed"][0]["diff"] = -0.1
    r = e7.analyse(inp, {"E7": [{"g1": 1.0, "g2": 1.0, "g3": 0.01, "g4": 0.0}]}, str(tmp_path), quiet=True)
    assert r["verdict"] == "NO CLEAR CHANGE" and r["F1"] is False and r["F2"] is False
    assert any("F1" in c for c in r["caveats"]) and any("F2" in c for c in r["caveats"])
    assert any("One seed" in c for c in r["caveats"])


def test_e7_check_smoke_cli(tmp_path):
    e7.main(["--data", str(tmp_path / "d"), "--out", str(tmp_path), "--seeds", "0", "--smoke"])
    v = json.load(open(os.path.join(tmp_path, "results", "e7_repair_smoke", "e7_verdict.json")))
    assert v["share_E7"] is not None and v["share_E5"] is not None
