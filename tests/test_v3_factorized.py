"""Unit tests for ThermoRNA v3 biophysically factorized structural accessibility architecture."""

from __future__ import annotations

import numpy as np
import pytest
import thermorna_rs

torch = pytest.importorskip("torch")

from thermorna.features import (
    build_biophysical_node_features,
    build_local_assay_features,
    build_pair_tensors,
    extract_rust_multitemp_dataset,
)
from thermorna.models import ThermoRNAFactorizedNet, biophysical_gauge_loss


def test_build_local_assay_features_shapes_and_invariants() -> None:
    seqs = [
        "GGAAACGAAACGCCGAAACGGAA",
        "GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA",
    ]
    rust_out = extract_rust_multitemp_dataset(seqs, max_span=0, bpp_cutoff=1e-3, num_threads=2)
    for seq, th in zip(seqs, rust_out["thermo"]):
        L = len(seq)
        d3, d5, loop5, lag_diff, loc = build_local_assay_features(seq, th)
        assert d3.shape == (L,) and d3.dtype == np.int64
        assert d5.shape == (L,) and d5.dtype == np.int64
        assert loop5.shape == (L, 5) and loop5.dtype == np.float32
        assert lag_diff.shape == (L,) and lag_diff.dtype == np.float32
        assert loc.shape == (L, 77) and loc.dtype == np.float32
        assert int(d3.min()) >= 0 and int(d3.max()) <= 15
        assert int(d5.min()) >= 0 and int(d5.max()) <= 15
        assert np.all(np.isfinite(loc))
        # Exact antisymmetric lag contrast at interior positions: p50[i+1] - p50[i-1]
        p50 = th[:, 24]
        assert np.allclose(lag_diff[1:-1], p50[2:] - p50[:-2], atol=1e-6)
        # Unpaired loop5 sums to p_unpaired at 37C
        assert np.allclose(loop5.sum(axis=1), th[:, 12], atol=1e-5)


def test_factorized_net_zero_init_prior_and_stop_grad_isolation() -> None:
    torch.manual_seed(0)
    seq = "GGAAACGCUUCGGCGUUUGGAAACGCUUCGGCGAAA"
    L = len(seq)
    rust_out = extract_rust_multitemp_dataset([seq], max_span=0, bpp_cutoff=1e-3, num_threads=2)
    th = rust_out["thermo"][0]
    node = build_biophysical_node_features(seq, th)
    bpp, pf = build_pair_tensors(L, rust_out["bpp_24"][0], rust_out["bpp_37"][0], rust_out["bpp_50"][0])
    d3, d5, loop5, lag_diff, loc = build_local_assay_features(seq, th)

    model = ThermoRNAFactorizedNet(in_dim=100, loc_dim=77, d_model=48, n_layers=2, n_heads=4, pair_dim=7, out_dim=5)
    model.eval()

    x_t = torch.from_numpy(node[None])
    b_t = torch.from_numpy(bpp[None])
    p_t = torch.from_numpy(pf[None])
    p50_t = torch.from_numpy(th[:, 24][None].astype(np.float32))
    loc_t = torch.from_numpy(loc[None])

    with torch.no_grad():
        y_full, y_fact, access, delta = model(x_t, b_t, p_t, p50_t, loc_t)
    assert y_full.shape == (1, L, 5)
    assert y_fact.shape == (1, L, 5)
    assert access.shape == (1, L)
    assert delta.shape == (1, L)

    # Zero-init struct_head guarantees exact prior identity at initialization
    assert float(delta.abs().max()) < 1e-7
    expected_prior = p50_t.clamp(1e-5, 1.0 - 1e-5)
    assert float((access - expected_prior).abs().max()) < 1e-5

    # Stop-gradient isolation: backprop through y_fact + gauge loss must NOT touch trunk or main head
    model.train()
    model.zero_grad(set_to_none=True)
    y_full, y_fact, _, delta = model(x_t, b_t, p_t, p50_t, loc_t)
    lg = biophysical_gauge_loss(
        delta,
        torch.from_numpy(d3[None]),
        torch.from_numpy(d5[None]),
        torch.from_numpy(loop5[None]),
        torch.from_numpy(lag_diff[None]),
    )
    loss_fact_only = y_fact.pow(2).mean() + lg + delta.pow(2).mean()
    loss_fact_only.backward()

    for name, param in model.named_parameters():
        if name.startswith(("stem.", "blocks.", "norm_out.", "head.")):
            assert param.grad is None, f"Unexpected gradient leaked into trunk/main head param: {name}"
        else:
            assert param.grad is not None, f"Missing gradient on factorized branch param: {name}"


def test_biophysical_gauge_loss_detects_dinucleotide_bias() -> None:
    B, L = 4, 32
    d3 = torch.arange(L).repeat(B, 1) % 16
    d5 = (torch.arange(L).repeat(B, 1) + 3) % 16
    loop5 = torch.full((B, L, 5), 0.1, dtype=torch.float32)
    lag_diff = torch.linspace(-0.5, 0.5, L).repeat(B, 1)

    zero_delta = torch.zeros((B, L), dtype=torch.float32)
    assert float(biophysical_gauge_loss(zero_delta, d3, d5, loop5, lag_diff)) < 1e-12

    # Injecting systematic 3'-dinucleotide bias must incur strictly positive penalty
    biased_delta = torch.where(d3 == 3, torch.ones((B, L)), -torch.ones((B, L)))
    assert float(biophysical_gauge_loss(biased_delta, d3, d5, loop5, lag_diff)) > 0.5


def test_build_v3_delta_internal_pareto_selection_invariant_to_degscore() -> None:
    """Verify build_v3_delta selects strictly nondominated winners by internal 50C objective (zero DegScore selection)."""
    import copy
    import json
    import sys
    from pathlib import Path

    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if not (scripts_dir / "build_v3_delta.py").is_file():
        pytest.skip("Monorepo build_v3_delta.py script not present in standalone package checkout")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import build_v3_delta

    pareto_path = Path(__file__).resolve().parents[1] / "results" / "pareto_therapeutic_designs.json"
    if not pareto_path.exists():
        return
    pj = json.loads(pareto_path.read_text())

    expected_winners = {
        "hEPO": "ThermoRNA-Pareto-UltraStable",
        "eGFP": "ThermoRNA-Pareto-ColdChain",
        "hFIX": "ThermoRNA-Pareto-ColdChain",
        "Firefly_Luciferase": "ThermoRNA-Pareto-ColdChain",
        "Human_CFTR": "ThermoRNA-Pareto-ColdChain",
    }
    for t_name, exp_lbl in expected_winners.items():
        designs = pj["targets"][t_name]["designs"]
        winner = build_v3_delta.select_internal_pareto_winner(designs)
        assert winner["label"] == exp_lbl
        assert winner["is_pareto_3obj"] is True
        assert int(winner["max_homopolymer"]) <= 4

        # Perturb / invert external DegScore arbitrarily: winner must remain 100% invariant
        perturbed = copy.deepcopy(designs)
        for idx, d in enumerate(perturbed):
            d["rel_degscore_hl_vs_cai"] = 0.01 if d["label"] == exp_lbl else 99.0 + idx
            d["vienna_mfe_dg_37"] = 0.0 if d["label"] == exp_lbl else -99999.0
        winner_pert = build_v3_delta.select_internal_pareto_winner(perturbed)
        assert winner_pert["label"] == exp_lbl


def test_verify_thermorna_thread_cap_env_override(monkeypatch) -> None:
    """Verify verify_thermorna respects RAYON_NUM_THREADS / OMP_NUM_THREADS and defaults to <= 2."""
    import importlib.util
    from pathlib import Path

    pytest.importorskip("RNA")
    vpath = Path(__file__).resolve().parents[1] / "verify_thermorna.py"
    spec = importlib.util.spec_from_file_location("verify_thermorna_mod", vpath)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert mod._resolve_thread_cap("RAYON_NUM_THREADS", fallback_var="OMP_NUM_THREADS", default=2) == 2

    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    assert mod._resolve_thread_cap("RAYON_NUM_THREADS", fallback_var="OMP_NUM_THREADS", default=2) == 1

    monkeypatch.setenv("RAYON_NUM_THREADS", "2")
    assert mod._resolve_thread_cap("RAYON_NUM_THREADS", fallback_var="OMP_NUM_THREADS", default=2) == 2


def test_load_v3_factorized_models_rejects_incomplete_seed_dir(tmp_path) -> None:
    """3-seed v3 checkpoint loader must fail loudly when any required seed (42/43/44) is missing."""
    import shutil
    import sys
    from pathlib import Path
    import pytest

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if not (scripts_dir / "run_v3_factorized_and_external_eval.py").is_file():
        pytest.skip("Monorepo v3 eval scripts not present in standalone package checkout")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import run_v3_factorized_and_external_eval as eval_mod
    import run_v3_persist_global_vs_banded as persist_mod

    real_ckpt_dir = repo_root / "results" / "checkpoints_v3"
    seed42 = real_ckpt_dir / "thermorna_factorized_v3_seed42.pt"
    seed43 = real_ckpt_dir / "thermorna_factorized_v3_seed43.pt"
    seed44 = real_ckpt_dir / "thermorna_factorized_v3_seed44.pt"
    if not (seed42.is_file() and seed43.is_file() and seed44.is_file()):
        pytest.skip("Local v3 3-seed checkpoints not present")

    # 1. Directory with ONLY seed 42 MUST raise FileNotFoundError by default (never silently return 1-seed ensemble)
    one_seed_dir = tmp_path / "only_seed42"
    one_seed_dir.mkdir()
    shutil.copy2(seed42, one_seed_dir / seed42.name)
    with pytest.raises(FileNotFoundError, match=r"missing required seed\(s\) \[43, 44\]"):
        eval_mod.load_v3_factorized_models(one_seed_dir, torch.device("cpu"))
    with pytest.raises(FileNotFoundError, match=r"missing seed\(s\) \[43, 44\]"):
        persist_mod.load_v3_factorized(torch.device("cpu"), ckpt_dir=one_seed_dir)

    # 2. Directory with 2 seeds (missing seed 44) MUST also raise FileNotFoundError by default
    two_seed_dir = tmp_path / "two_seeds"
    two_seed_dir.mkdir()
    shutil.copy2(seed42, two_seed_dir / seed42.name)
    shutil.copy2(seed43, two_seed_dir / seed43.name)
    with pytest.raises(FileNotFoundError, match=r"missing required seed\(s\) \[44\]"):
        eval_mod.load_v3_factorized_models(two_seed_dir, torch.device("cpu"))

    # 3. Empty directory MUST raise FileNotFoundError
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        eval_mod.load_v3_factorized_models(empty_dir, torch.device("cpu"))

    # 4. Explicit allow_partial=True opt-in loads the single seed intentionally
    partial_models, partial_meta = eval_mod.load_v3_factorized_models(
        one_seed_dir, torch.device("cpu"), allow_partial=True
    )
    assert len(partial_models) == 1
    assert partial_meta["n_seeds"] == 1
    assert [s["seed"] for s in partial_meta["seeds"]] == [42]

    # 5. Complete 3-seed directory (even outside PROJECT_ROOT) loads all 3 seeds cleanly
    full_dir = tmp_path / "full_3seeds"
    full_dir.mkdir()
    for p in (seed42, seed43, seed44):
        shutil.copy2(p, full_dir / p.name)
    full_models, full_meta = eval_mod.load_v3_factorized_models(full_dir, torch.device("cpu"))
    assert len(full_models) == 3
    assert full_meta["n_seeds"] == 3
    assert [s["seed"] for s in full_meta["seeds"]] == [42, 43, 44]
    assert len({s["tensor_sha256"] for s in full_meta["seeds"]}) == 3


def test_checkpoint_loaders_reject_duplicate_and_mislabeled_seeds(tmp_path) -> None:
    """Both v3 and v2 3-seed loaders must reject duplicate tensors (e.g., seed 42 copied under seed 43)."""
    import shutil
    import sys
    from pathlib import Path
    import pytest

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if not (scripts_dir / "run_v3_factorized_and_external_eval.py").is_file():
        pytest.skip("Monorepo v3 eval scripts not present in standalone package checkout")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import run_v3_factorized_and_external_eval as eval_mod
    import run_v3_persist_global_vs_banded as persist_mod

    v3_dir = repo_root / "results" / "checkpoints_v3"
    v2_dir = repo_root / "results" / "checkpoints"
    v3_42, v3_43, v3_44 = [v3_dir / f"thermorna_factorized_v3_seed{s}.pt" for s in (42, 43, 44)]
    v2_42, v2_43, v2_44 = [v2_dir / f"thermorna_hybrid_seed{s}.pt" for s in (42, 43, 44)]
    if not all(p.is_file() for p in (v3_42, v3_43, v3_44, v2_42, v2_43, v2_44)):
        pytest.skip("Local v2/v3 3-seed checkpoints not present")

    cpu = torch.device("cpu")

    # 1. Exact attack (v3): copy genuine seed 42 under seed 43 filename -> BOTH default loaders MUST raise ValueError
    dup_v3_dir = tmp_path / "dup_v3"
    dup_v3_dir.mkdir()
    shutil.copy2(v3_42, dup_v3_dir / v3_42.name)
    shutil.copy2(v3_42, dup_v3_dir / v3_43.name)
    shutil.copy2(v3_44, dup_v3_dir / v3_44.name)
    with pytest.raises(ValueError, match="Duplicate parameter tensors"):
        eval_mod.load_v3_factorized_models(dup_v3_dir, cpu)
    with pytest.raises(ValueError, match="Duplicate parameter tensors"):
        persist_mod.load_v3_factorized(cpu, ckpt_dir=dup_v3_dir)
    # Even with verify_canonical=False, pairwise tensor distinctness MUST reject duplicate tensors
    with pytest.raises(ValueError, match="Duplicate parameter tensors"):
        eval_mod.load_v3_factorized_models(dup_v3_dir, cpu, verify_canonical=False)
    with pytest.raises(ValueError, match="Duplicate parameter tensors"):
        persist_mod.load_v3_factorized(cpu, ckpt_dir=dup_v3_dir, verify_canonical=False)

    # 2. Exact attack (v2): copy genuine v2 seed 42 under seed 43 filename -> BOTH default loaders MUST raise ValueError
    dup_v2_dir = tmp_path / "dup_v2"
    dup_v2_dir.mkdir()
    shutil.copy2(v2_42, dup_v2_dir / v2_42.name)
    shutil.copy2(v2_42, dup_v2_dir / v2_43.name)
    shutil.copy2(v2_44, dup_v2_dir / v2_44.name)
    with pytest.raises(ValueError, match="Duplicate parameter tensors"):
        eval_mod.load_v2_hybrid_models(cpu, ckpt_dir=dup_v2_dir)
    with pytest.raises(ValueError, match="Duplicate parameter tensors"):
        persist_mod.load_v2_hybrid(cpu, ckpt_dir=dup_v2_dir)

    # 3. Re-serialized clone (different file hash, identical tensors) -> STILL raises ValueError under verify_canonical=False
    resaved_v3_dir = tmp_path / "resaved_v3"
    resaved_v3_dir.mkdir()
    shutil.copy2(v3_42, resaved_v3_dir / v3_42.name)
    shutil.copy2(v3_44, resaved_v3_dir / v3_44.name)
    ckpt42 = eval_mod.load_torch_checkpoint(v3_42)
    ckpt42["best_epoch"] = 999
    torch.save(ckpt42, resaved_v3_dir / v3_43.name)
    with pytest.raises(ValueError, match="Duplicate parameter tensors"):
        eval_mod.load_v3_factorized_models(resaved_v3_dir, cpu, verify_canonical=False)
    with pytest.raises(ValueError, match="Duplicate parameter tensors"):
        persist_mod.load_v3_factorized(cpu, ckpt_dir=resaved_v3_dir, verify_canonical=False)

    # 4. Swapped canonical seeds (42 <-> 43) -> rejected by canonical identity check
    swap_v3_dir = tmp_path / "swap_v3"
    swap_v3_dir.mkdir()
    shutil.copy2(v3_43, swap_v3_dir / v3_42.name)
    shutil.copy2(v3_42, swap_v3_dir / v3_43.name)
    shutil.copy2(v3_44, swap_v3_dir / v3_44.name)
    with pytest.raises(ValueError, match="Mislabeled"):
        eval_mod.load_v3_factorized_models(swap_v3_dir, cpu)
    with pytest.raises(ValueError, match="Mislabeled"):
        persist_mod.load_v3_factorized(cpu, ckpt_dir=swap_v3_dir)

    # 5. Embedded metadata seed mismatch (even with unique tensors & verify_canonical=False) -> raises ValueError
    meta_dir = tmp_path / "meta_mismatch"
    meta_dir.mkdir()
    shutil.copy2(v3_42, meta_dir / v3_42.name)
    shutil.copy2(v3_44, meta_dir / v3_44.name)
    ckpt43_bad = eval_mod.load_torch_checkpoint(v3_43)
    ckpt43_bad["seed"] = 42
    torch.save(ckpt43_bad, meta_dir / v3_43.name)
    with pytest.raises(ValueError, match="embedded metadata seed"):
        eval_mod.load_v3_factorized_models(meta_dir, cpu, verify_canonical=False)
    with pytest.raises(ValueError, match="embedded metadata seed"):
        persist_mod.load_v3_factorized(cpu, ckpt_dir=meta_dir, verify_canonical=False)


def test_build_v3_delta_fails_loudly_on_missing_eternabench_fields(tmp_path) -> None:
    """build_v3_delta.py must raise KeyError loudly if any EternaBench accounting field is deleted."""
    import json
    import shutil
    import sys
    from pathlib import Path
    import pytest

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if not (scripts_dir / "build_v3_delta.py").is_file():
        pytest.skip("Monorepo build_v3_delta.py script not present in standalone package checkout")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import build_v3_delta

    results_src = repo_root / "results"
    required_jsons = [
        "ood_benchmarks.json",
        "cross_dataset_zero_shot.json",
        "pareto_therapeutic_designs.json",
        "v3_factorized_and_external_benchmarks.json",
        "m1psi_benchmark.json",
        "v3_persist_global_vs_banded.json",
    ]
    if not all((results_src / fn).is_file() for fn in required_jsons):
        pytest.skip("Required results JSONs not present")

    # 1. Real JSON reproduces publications/thermorna_v3/v3_delta.md byte-identically
    rendered_real = build_v3_delta.render_v3_delta()
    assert rendered_real == build_v3_delta.OUT_PATH.read_text()

    eb_fields = [
        "n_per_construct_gt0_sites",
        "n_excluded_lt15_gt0_constructs",
        "n_excluded_lt15_gt0_sites",
        "n_probed_gt0_sites",
        "n_trimmed_p95_sites",
        "n_p95_excluded_sites",
        "p95_threshold_gt0",
    ]

    tmp_results = tmp_path / "results"
    tmp_results.mkdir()
    for fn in required_jsons:
        shutil.copy2(results_src / fn, tmp_results / fn)
    fact_path = tmp_results / "v3_factorized_and_external_benchmarks.json"
    orig_fact = json.loads(fact_path.read_text())

    # 2. Deleting ALL 7 EternaBench accounting fields MUST raise KeyError
    all_del = json.loads(json.dumps(orig_fact))
    for k in eb_fields:
        del all_del["eternabench_cm_test60_zero_shot"][k]
    fact_path.write_text(json.dumps(all_del))
    with pytest.raises(KeyError):
        build_v3_delta.render_v3_delta(results_dir=tmp_results)

    # 3. Deleting ANY SINGLE ONE of the 7 EternaBench accounting fields MUST raise KeyError
    for k in eb_fields:
        one_del = json.loads(json.dumps(orig_fact))
        del one_del["eternabench_cm_test60_zero_shot"][k]
        fact_path.write_text(json.dumps(one_del))
        with pytest.raises(KeyError, match=k):
            build_v3_delta.render_v3_delta(results_dir=tmp_results)


def test_build_v3_delta_rejects_string_and_bool_eternabench_counts(tmp_path) -> None:
    """build_v3_delta.py must reject string (e.g. '1'), bool, and float integer counts with TypeError without rendering."""
    import json
    import shutil
    import sys
    from pathlib import Path
    import pytest

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if not (scripts_dir / "build_v3_delta.py").is_file():
        pytest.skip("Monorepo build_v3_delta.py script not present in standalone package checkout")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import build_v3_delta

    results_src = repo_root / "results"
    required_jsons = [
        "ood_benchmarks.json",
        "cross_dataset_zero_shot.json",
        "pareto_therapeutic_designs.json",
        "v3_factorized_and_external_benchmarks.json",
        "m1psi_benchmark.json",
        "v3_persist_global_vs_banded.json",
    ]
    if not all((results_src / fn).is_file() for fn in required_jsons):
        pytest.skip("Required results JSONs not present")

    tmp_results = tmp_path / "results"
    tmp_results.mkdir()
    for fn in required_jsons:
        shutil.copy2(results_src / fn, tmp_results / fn)
    fact_path = tmp_results / "v3_factorized_and_external_benchmarks.json"
    orig_fact = json.loads(fact_path.read_text())

    # Exact audit attack: string "1" on n_per_construct_gt0_sites, plus bool/float/string-float mutations
    bad_type_cases = [
        ("n_per_construct_gt0_sites", "1"),
        ("n_per_construct_gt0_sites", "91064"),
        ("n_per_construct_gt0_sites", True),
        ("n_per_construct_gt0_sites", 91064.0),
        ("n_probed_gt0_sites", "91343"),
        ("n_trimmed_p95_sites", "86775"),
        ("p95_threshold_gt0", "2.04078"),
        ("p95_threshold_gt0", True),
    ]
    for field, bad_val in bad_type_cases:
        mutated = json.loads(json.dumps(orig_fact))
        mutated["eternabench_cm_test60_zero_shot"][field] = bad_val
        fact_path.write_text(json.dumps(mutated))
        with pytest.raises(TypeError, match=field):
            build_v3_delta.render_v3_delta(results_dir=tmp_results)


def test_build_v3_delta_rejects_contradictory_eternabench_counts(tmp_path) -> None:
    """build_v3_delta.py must reject contradictory integer counts (e.g. 1) and arithmetic violations with ValueError."""
    import json
    import shutil
    import sys
    from pathlib import Path
    import pytest

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if not (scripts_dir / "build_v3_delta.py").is_file():
        pytest.skip("Monorepo build_v3_delta.py script not present in standalone package checkout")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import build_v3_delta

    results_src = repo_root / "results"
    required_jsons = [
        "ood_benchmarks.json",
        "cross_dataset_zero_shot.json",
        "pareto_therapeutic_designs.json",
        "v3_factorized_and_external_benchmarks.json",
        "m1psi_benchmark.json",
        "v3_persist_global_vs_banded.json",
    ]
    if not all((results_src / fn).is_file() for fn in required_jsons):
        pytest.skip("Required results JSONs not present")

    tmp_results = tmp_path / "results"
    tmp_results.mkdir()
    for fn in required_jsons:
        shutil.copy2(results_src / fn, tmp_results / fn)
    fact_path = tmp_results / "v3_factorized_and_external_benchmarks.json"
    orig_fact = json.loads(fact_path.read_text())

    # Exact audit attack: contradictory integer 1 on n_per_construct_gt0_sites, plus all 3 arithmetic equations & <= 0 bounds
    bad_value_cases = [
        ({"n_per_construct_gt0_sites": 1}, "site accounting contradiction"),
        ({"n_excluded_lt15_gt0_sites": 280}, "site accounting contradiction"),
        ({"n_excluded_lt15_gt0_constructs": 28}, "construct accounting contradiction"),
        ({"n_probed_gt0_seqs": 1464}, "construct accounting contradiction"),
        ({"n_trimmed_p95_sites": 86774}, "P95 trim accounting contradiction"),
        ({"n_p95_excluded_sites": 4569}, "P95 trim accounting contradiction"),
        ({"n_per_construct_gt0_sites": 0}, ">= 1"),
        ({"n_p95_excluded_sites": 0}, ">= 1"),
        ({"p95_threshold_gt0": 0.0}, "> 0"),
        ({"p95_threshold_gt0": -1.5}, "> 0"),
    ]
    for updates, err_pat in bad_value_cases:
        mutated = json.loads(json.dumps(orig_fact))
        mutated["eternabench_cm_test60_zero_shot"].update(updates)
        fact_path.write_text(json.dumps(mutated))
        with pytest.raises(ValueError, match=err_pat):
            build_v3_delta.render_v3_delta(results_dir=tmp_results)


def test_verify_thermorna_uses_explicit_non_cov2_egfp_long_rna_fixture() -> None:
    """verify_thermorna.py must pin non-CoV2 cellular-UTR eGFP reporter 130006D1 with accurate F30-Pepper provenance."""
    import importlib.util
    from pathlib import Path

    pytest.importorskip("RNA")
    vpath = Path(__file__).resolve().parents[1] / "verify_thermorna.py"
    spec = importlib.util.spec_from_file_location("verify_thermorna_fixture_mod", vpath)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod.BENIGN_PERSIST_FIXTURE_ID == "130006D1"
    assert mod.BENIGN_PERSIST_FIXTURE_LEN == 1215
    assert "cov" not in mod.BENIGN_PERSIST_FIXTURE_NAME.lower()
    src_text = vpath.read_text()
    assert 'pc["RNA.sequence"].iloc[0]' not in src_text
    assert "BENIGN_PERSIST_FIXTURE_ID" in src_text
    assert "zero viral elements" not in src_text.lower()
    assert "strictly non-viral" not in src_text.lower()
    assert "f30" in src_text.lower() and "phage prna" in src_text.lower()


def test_build_v3_delta_rejects_impossible_combinatorial_eternabench_counts(tmp_path) -> None:
    """Adversarial test: sum-preserving impossible site counts
    (90,964 + 379 = 91,343 where 27 <15-site constructs can contribute at most 27 * 14 = 378 sites)
    and other combinatorial bound violations MUST raise ValueError without rendering.
    """
    import json
    import shutil
    import sys
    from pathlib import Path
    import pytest

    repo_root = Path(__file__).resolve().parents[1]
    scripts_dir = repo_root / "scripts"
    if not (scripts_dir / "build_v3_delta.py").is_file():
        pytest.skip("Monorepo build_v3_delta.py script not present in standalone package checkout")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import build_v3_delta

    results_src = repo_root / "results"
    required_jsons = [
        "ood_benchmarks.json",
        "cross_dataset_zero_shot.json",
        "pareto_therapeutic_designs.json",
        "v3_factorized_and_external_benchmarks.json",
        "m1psi_benchmark.json",
        "v3_persist_global_vs_banded.json",
    ]
    if not all((results_src / fn).is_file() for fn in required_jsons):
        pytest.skip("Required results JSONs not present")

    tmp_results = tmp_path / "results"
    tmp_results.mkdir()
    for fn in required_jsons:
        shutil.copy2(results_src / fn, tmp_results / fn)
    fact_path = tmp_results / "v3_factorized_and_external_benchmarks.json"
    orig_fact = json.loads(fact_path.read_text())

    # Adversarial bound attack: 90,964 + 379 = 91,343 (379 > 27 * 14 = 378!)
    impossible_cases = [
        (
            {"n_per_construct_gt0_sites": 90964, "n_excluded_lt15_gt0_sites": 379},
            "upper-bound contradiction",
        ),
        (
            {"n_per_construct_gt0_sites": 91344, "n_excluded_lt15_gt0_sites": -1},
            ">= 0",
        ),
        (
            # Violates >=15 sites per probed construct (1465 * 15 = 21,975) while keeping sum = 22,000
            {
                "n_per_construct_gt0_sites": 21974,
                "n_excluded_lt15_gt0_sites": 26,
                "n_probed_gt0_sites": 22000,
                "n_trimmed_p95_sites": 20900,
                "n_p95_excluded_sites": 1100,
            },
            ">=15-site construct threshold contradiction",
        ),
        (
            # Violates <P95 upper bound: 86,776 > floor(0.95 * 91,342) + 1 = 86,775 while keeping sum = 91,343
            {"n_trimmed_p95_sites": 86776, "n_p95_excluded_sites": 4567},
            "<P95 upper-bound contradiction",
        ),
        (
            # Violates inclusion-exclusion: 1465 + 1484 - 1492 = 1457 minimum probed zero-20mer constructs
            {"n_probed_gt0_zero20_seqs": 1456},
            "inclusion-exclusion contradiction",
        ),
        (
            # Violates exact_overlap + zero20 <= n_total (9 + 1484 > 1492)
            {"exact_overlap_with_ov107": 9},
            "overlap/zero-20mer disjointness contradiction",
        ),
    ]
    for updates, err_pat in impossible_cases:
        mutated = json.loads(json.dumps(orig_fact))
        mutated["eternabench_cm_test60_zero_shot"].update(updates)
        fact_path.write_text(json.dumps(mutated))
        with pytest.raises(ValueError, match=err_pat):
            build_v3_delta.render_v3_delta(results_dir=tmp_results)

    # Exact mathematical boundary: 27 * 14 = 378 excluded sites (90,965 + 378 = 91,343) IS combinatorially feasible
    boundary_ok = json.loads(json.dumps(orig_fact))
    boundary_ok["eternabench_cm_test60_zero_shot"]["n_per_construct_gt0_sites"] = 90965
    boundary_ok["eternabench_cm_test60_zero_shot"]["n_excluded_lt15_gt0_sites"] = 378
    fact_path.write_text(json.dumps(boundary_ok))
    rendered = build_v3_delta.render_v3_delta(results_dir=tmp_results)
    assert "90,965" in rendered and "378" in rendered


def test_build_v3_delta_exact_p95_linear_percentile_boundary(tmp_path) -> None:
    """Adversarial test (exact P95 linear-percentile boundary):
    At n = 91,341 pooled sites, linear percentile 0.95 * (n - 1) = 86,773.0 is an exact integer,
    so at most 86,773 sites can be strictly < P95. n_trimmed_p95_sites = 86,774 MUST raise ValueError
    while 86,773 is accepted; at genuine n = 91,343, 86,775 is accepted while 86,776 raises ValueError.
    Also verifies 0 bare `assert` nodes in verify_thermorna.py and build_v3_delta.py under -OB.
    """
    import ast
    import json
    import shutil
    import sys
    from pathlib import Path
    import pytest

    repo_root = Path(__file__).resolve().parents[1]
    for rel_py in ("verify_thermorna.py", "scripts/build_v3_delta.py"):
        p = repo_root / rel_py
        if not p.is_file():
            continue
        tree = ast.parse(p.read_text())
        assert_lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert assert_lines == [], f"{rel_py} contains bare assert node(s) at lines {assert_lines}"

    scripts_dir = repo_root / "scripts"
    if not (scripts_dir / "build_v3_delta.py").is_file():
        pytest.skip("Monorepo build_v3_delta.py script not present in standalone package checkout")
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import build_v3_delta

    results_src = repo_root / "results"
    required_jsons = [
        "ood_benchmarks.json",
        "cross_dataset_zero_shot.json",
        "pareto_therapeutic_designs.json",
        "v3_factorized_and_external_benchmarks.json",
        "m1psi_benchmark.json",
        "v3_persist_global_vs_banded.json",
    ]
    if not all((results_src / fn).is_file() for fn in required_jsons):
        pytest.skip("Required results JSONs not present")

    tmp_results = tmp_path / "results"
    tmp_results.mkdir()
    for fn in required_jsons:
        shutil.copy2(results_src / fn, tmp_results / fn)
    fact_path = tmp_results / "v3_factorized_and_external_benchmarks.json"
    orig_fact = json.loads(fact_path.read_text())

    # Exact integer-index boundary n = 91,341: 0.95 * 91,340 = 86,773.0 -> 86,774 MUST raise ValueError!
    bad_91341 = json.loads(json.dumps(orig_fact))
    bad_91341["eternabench_cm_test60_zero_shot"].update(
        {
            "n_per_construct_gt0_sites": 91062,
            "n_excluded_lt15_gt0_sites": 279,
            "n_probed_gt0_sites": 91341,
            "n_trimmed_p95_sites": 86774,
            "n_p95_excluded_sites": 4567,
        }
    )
    fact_path.write_text(json.dumps(bad_91341))
    with pytest.raises(ValueError, match="<P95 upper-bound contradiction"):
        build_v3_delta.render_v3_delta(results_dir=tmp_results)

    # Exact feasible boundary at n = 91,341: 86,773 MUST be accepted!
    ok_91341 = json.loads(json.dumps(bad_91341))
    ok_91341["eternabench_cm_test60_zero_shot"].update(
        {
            "n_trimmed_p95_sites": 86773,
            "n_p95_excluded_sites": 4568,
        }
    )
    fact_path.write_text(json.dumps(ok_91341))
    rendered_ok = build_v3_delta.render_v3_delta(results_dir=tmp_results)
    assert "86,773" in rendered_ok and "91,341" in rendered_ok

    # Real dataset n = 91,343: genuine 86,775 accepted, 86,776 rejected
    fact_path.write_text(json.dumps(orig_fact))
    rendered_real = build_v3_delta.render_v3_delta(results_dir=tmp_results)
    assert "86,775" in rendered_real and "91,343" in rendered_real





