#!/usr/bin/env python3
"""Step 45. Matched state substitutions and fixed-person observation curves.

Run from the Step 43 environment, without -O. Durations count consecutive
retained clean epochs; rejected wall-clock intervals cannot be reconstructed.
AB follows the legacy FM/training caps. C measures all epochs per slice.
Bootstrap inference conditions on fitted OOF scores (no CV refitting).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time

sys.dont_write_bytecode = True
RES_DIR = Path("${WAVEEDIT_WORK_ROOT}/results")
MAX_EP = 32
SEED = 20261212
TASKS = ("TDBRAIN_MDD_vs_HC", "TDBRAIN_ADHD_vs_HC", "EXT5_ds003490_PD_vs_HC", "ASEEG_SCZ_vs_HC")
SHORT = ("MDD", "ADHD", "PD", "SCZ")
GRIDS = {
    "TDBRAIN_MDD_primary_64s": (0, [8, 16, 32, 64]),
    "TDBRAIN_MDD_ext_96s": (0, [8, 16, 32, 64, 96]),
    "TDBRAIN_ADHD_primary_64s": (1, [8, 16, 32, 64]),
    "TDBRAIN_ADHD_ext_96s": (1, [8, 16, 32, 64, 96]),
    "ds003490_PD_primary_32s": (2, [8, 16, 32]),
    "ds003490_PD_ext_48s": (2, [8, 16, 32, 48]),
    "ASEEG_SCZ_full_128s": (3, [8, 16, 32, 64, 128]),
}
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np


def save(path, items):
    assert path.parent.resolve() == RES_DIR
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        if path.suffix == ".json":
            f.write(json.dumps(items, indent=2, allow_nan=False).encode())
        else:
            np.savez_compressed(f, **items)
    tmp.replace(path)


def take(data, idx):
    return {k: v[idx] for k, v in data.items()}


def small(y, n=5):
    return np.concatenate([np.flatnonzero(y == c)[:n] for c in (0, 1)])


def subjects():
    """Keep original row ordering, including Step 3's DEV4 label join."""
    out = {}
    with np.load(s7.EXT5_NPZ, allow_pickle=True) as ext:
        labels4 = ext["dev4_label_code"].astype(str)
        ids4 = ext["dev4_anon_person_id"]
        codes4 = ext["dev4_cohort_code"].astype(str)
    for j, path in enumerate((s7.DEV4_NPZ, s7.EXT5_NPZ, RES_DIR / "waveform_aseeg_sub8ep.npz")):
        with np.load(path, allow_pickle=True) as z:
            p = z["anon_person_id"].astype(int)
            co = z["cohort_code"].astype(str)
            if j == 0:
                assert np.array_equal(p, ids4) and np.array_equal(co, codes4)
            labels = labels4 if j == 0 else z["label_code"].astype(str)
            x, o = z["X_ec_sub8"], z["X_eo_sub8"]
            l, r = z["len_ec_sub8"].astype(int), z["len_eo_sub8"].astype(int)
            if j == 2:
                qc = z["qc_pass_0p5_100uv"].astype(bool)
            else:
                qc = np.array([s43.s32.qc_valid_subject(*row) for row in zip(x, l, o, r)])
            for i in ((0, 1), (2,), (3,))[j]:
                pos = ("MDD", "ADHD", "PARKINSON", "SCZ")[i]
                mask = qc & (2 * (np.minimum(l, r) // 2) >= 4)
                if not j:
                    mask &= (co == "tdbrain") & np.isin(labels, [pos, "HC"])
                elif j == 1:
                    mask &= co == "ds003490"
                assert mask.any()
                out[i] = dict(X_ec=x[mask], X_eo=o[mask], n_ec=l[mask], n_eo=r[mask],
                              y=(labels[mask] == pos).astype(int), pids=p[mask])
    return out


def raw_one(item):
    kind, job = item
    if kind == "aseeg":
        import step34_preprocess_aseeg as ase
        return ase.preprocess_one(job)[0][:MAX_EP].copy()
    import step3_extract_5ext_cohorts_waveforms as raw
    worker = raw.ocl._worker_load_one if kind == "tdbrain" else raw.orbl._worker_load_route_b
    rec = worker(job)
    if rec is None:
        return None
    ep = np.asarray(rec["epochs_16_200hz"], dtype=np.float32)
    block = ep[:MAX_EP]
    return (str(rec["cohort_code"]).lower(), int(rec["visit_idx"]), str(rec["eye_state"]),
            len(ep), float(rec["dur_s"]), block - block.mean(axis=1, keepdims=True))


def raw_pairs(pool, kind, wanted):
    """As in Steps 1/3, align successful jobs in order BEFORE filtering visits."""
    import step3_extract_5ext_cohorts_waveforms as raw
    if kind == "tdbrain":
        jobs = raw.ocl._build_internal_jobs(cohorts=(kind,))
        path = raw.MAIN_CACHE / "eegpt_full.npz"
    else:
        jobs = raw.orbl.build_route_b_jobs(cohorts=(kind,))
        path = raw.SUPP_CACHE / "eegpt_supplement.npz"
    with np.load(path, allow_pickle=True) as z:
        m = np.char.lower(z["cohort_code"].astype(str)) == kind
        rows = list(zip(z["anon_person_id"][m], z["visit_idx"][m], z["eye_state"].astype(str)[m],
                        z["n_ep"][m], z["dur_s"][m], strict=True))
    results = pool.imap(raw_one, ((kind, job) for job in jobs), chunksize=2)
    waves = {}
    for rec, row in zip((v for v in results if v is not None), rows, strict=True):
        c, visit, eye, n, dur, block = rec
        pid, v, e, count, seconds = row
        assert (c, visit, eye, n) == (kind, int(v), str(e), count) and abs(dur - seconds) < 1e-3
        if visit == 0 and pid in wanted and eye in ("EC", "EO"):
            key = (int(pid), eye.lower())
            assert key not in waves
            waves[key] = block
    return waves


def aseeg_pairs(pool, data):
    import step34_preprocess_aseeg as ase
    jobs = {}
    pid = 900001
    labels = dict(zip(data["pids"], data["y"]))
    for y, group in enumerate(("normal", "sz")):
        maps = {eye: {p.stem: p for p in (ase.DATA_DIR / f"{group}_{eye}_raw_mat").rglob("*.mat")}
                for eye in ("ec", "eo")}
        for sid in sorted(maps["ec"].keys() & maps["eo"].keys(), key=ase._natural_key):
            if pid in labels:
                assert labels[pid] == y
                for eye in maps:
                    jobs[pid, eye] = ("aseeg", maps[eye][sid])
            pid += 1
    return dict(zip(jobs, pool.imap(raw_one, jobs.values()), strict=True))


def check_cache(data, ref):
    for k in ("pids", "y"):
        np.testing.assert_array_equal(data[k], ref[k])
    for eye in ("ec", "eo"):
        x, n = data["X_" + eye], data["n_" + eye]
        l = ref["n_" + eye]
        assert x.shape == (len(l), MAX_EP, 16, 800) and np.all(n <= MAX_EP)
        np.testing.assert_array_equal(np.minimum(n, 8), l)
        for a, b, length in zip(x, ref["X_" + eye], l):
            np.testing.assert_allclose(a[:length], b[:length], rtol=1e-5, atol=1e-5, equal_nan=False)


def build_or_load_multiduration_cache(refs, smoke):
    path = RES_DIR / ("waveform_4cohorts_multiduration_cache" + ("_smoke" if smoke else "") + ".npz")
    ids = [2] if smoke else list(refs)
    cache = {}
    if path.exists():
        with np.load(path) as z:
            for i in ids:
                cache[i] = {k: z[f"{TASKS[i]}__{k}"] for k in refs[i]}
                check_cache(cache[i], refs[i])
        return cache
    with mp.get_context("fork").Pool(16) as pool:
        for kind, group in (("tdbrain", [0, 1]), ("ds003490", [2]), ("aseeg", [3])):
            if group[0] not in ids:
                continue
            wanted = set(np.concatenate([refs[i]["pids"] for i in group]))
            waves = aseeg_pairs(pool, refs[3]) if kind == "aseeg" else raw_pairs(pool, kind, wanted)
            assert set(waves) == {(p, e) for p in wanted for e in ("ec", "eo")}
            for i in group:
                d = cache[i] = {k: refs[i][k] for k in ("pids", "y")}
                for e in ("ec", "eo"):
                    x = np.zeros((len(d["y"]), MAX_EP, 16, 800), np.float32)
                    n = np.array([len(waves[p, e]) for p in d["pids"]])
                    for row, p, length in zip(x, d["pids"], n):
                        row[:length] = waves[p, e]
                    d["X_" + e], d["n_" + e] = x, n
                check_cache(d, refs[i])
            del waves
    save(path, {f"{TASKS[i]}__{k}": v for i in ids for k, v in cache[i].items()})
    return cache


def bootstrap_weights(groups, count, seed):
    """One multiplicity per union PID per draw. Reject single-class draws jointly."""
    assert all(np.array_equal(np.unique(d["y"]), [0, 1]) for d in groups)
    union = np.unique(np.concatenate([d["pids"] for d in groups]))
    idx = [np.searchsorted(union, d["pids"]) for d in groups]
    rng = np.random.default_rng(seed)
    chunks = []
    left = count
    while left:
        w = rng.multinomial(len(union), np.full(len(union), 1 / len(union)), size=left)
        valid = np.ones(left, bool)
        for d, ix in zip(groups, idx):
            for c in (0, 1):
                valid &= w[:, ix[d["y"] == c]].sum(1) > 0
        chunks.append(w[valid])
        left -= int(valid.sum())
    weights = np.vstack([np.ones(len(union)), *chunks])
    return [weights[:, ix] for ix in idx]


def auc_draws(y, scores, w):
    """Exact weighted Mann–Whitney AUROCs. Row 0 is the observed sample."""
    denom = w[:, y == 1].sum(1) * w[:, y == 0].sum(1)
    assert np.all(denom > 0)
    out = []
    for score in scores:
        idx = np.argsort(score)
        starts = np.r_[0, np.flatnonzero(np.diff(score[idx])) + 1]
        pos = np.add.reduceat(w[:, idx] * y[idx], starts, axis=1)
        neg = np.add.reduceat(w[:, idx] * (1 - y[idx]), starts, axis=1)
        out.append((pos * (np.cumsum(neg, axis=1) - .5 * neg)).sum(1) / denom)
    return np.asarray(out)


def contrast(delta):
    draws = delta[1:]
    tail = min(np.count_nonzero(draws <= 0), np.count_nonzero(draws >= 0))
    return dict(delta_mean10_auroc=float(delta[0]), ci95=np.percentile(draws, [2.5, 97.5]).tolist(),
                p_two_sided=min(1., 2 * (1 + tail) / (len(draws) + 1)))


def summarize(probs, names, y, w):
    summary, means = {}, {}
    for arm, scores in probs.items():
        assert np.isfinite(scores).all() and np.all((scores >= 0) & (scores <= 1))
        auc = auc_draws(y, scores, w)
        by_model = dict(zip(names, auc[:, 0].tolist()))
        entry = dict(auroc=by_model, mean8_auroc=float(np.mean([by_model[k] for k in FEATURES])))
        if len(names) >= 10:
            means[arm] = auc[:10].mean(0)
            entry["mean10_auroc"] = float(means[arm][0])
        summary[arm] = entry
    return summary, means


def gains(means, duals=("AB", "AA", "BA")):
    return {f"{dual}_G_{e}": means["Real_Dual_" + dual] - means["Sustained_" + e]
            for dual in duals for e in ("EC", "EO")}


def interactions(runs, count):
    families = {f"{dual}_G_{e}": {} for dual in ("AB", "AA") for e in ("EC", "EO")}
    for i, j in ((0, 2), (3, 2), (1, 2), (0, 1), (0, 3), (3, 1)):
        shared = np.intersect1d(runs[i][0]["pids"], runs[j][0]["pids"])
        pair = f"{SHORT[i]} - {SHORT[j]}"
        if shared.size:
            weights = bootstrap_weights([runs[i][0], runs[j][0]], count, SEED + 700 + 4*i + j)
            pair_gains = []
            for k, w in zip((i, j), weights):
                data, probs, _ = runs[k]
                means = {a: auc_draws(data["y"], probs[a][:10], w).mean(0)
                         for a in ("Real_Dual_AB", "Real_Dual_AA", "Sustained_EC", "Sustained_EO")}
                pair_gains.append(gains(means, ("AB", "AA")))
        else:
            # Within-task streams use distinct seeds, hence independent draws.
            pair_gains = [runs[k][2] for k in (i, j)]
        for key, family in families.items():
            family[pair] = dict(**contrast(pair_gains[0][key] - pair_gains[1][key]),
                                shared_pids=int(shared.size),
                                resampling="joint_union" if shared.size else "independent")
    for family in families.values():
        q = s24.bh_fdr([v["p_two_sided"] for v in family.values()])
        for entry, value in zip(family.values(), q):
            entry["q_bh"] = value
    return families

def load_models(device, need_ab):
    fm = (*s7.load_frozen_labram_ch16(device), *s7.load_frozen_eegpt_ch16(device),
          s9.load_frozen_biot(device), s9.load_frozen_cbramod(device),
          *s9.load_frozen_neurorvq(device), device)
    for idx in (0, 2, 5, 6, 7):
        fm[idx].eval()
    sources = {}
    with np.load(s7.DEV4_NPZ, allow_pickle=True) as z:
        co, p = z["cohort_code"].astype(str), z["anon_person_id"].astype(int)
        x, l = z["X_ec_sub8"], z["len_ec_sub8"].astype(int)
        for name in ("3src_loco", "dev4"):
            mask = co != "tdbrain" if name == "3src_loco" else np.ones(len(p), bool)
            bundles = []
            for v, loader in (("v3", s43.s24e.load_waveedit_v3_checkpoint),
                              ("v4", s42.load_waveedit_v4_checkpoint)):
                if not need_ab and v == "v4":
                    continue
                path = RES_DIR / f"waveedit_{v}_locked_checkpoints" / f"waveedit_{v}_{name}_locked.pt"
                bundle = loader(path, device)
                ix = np.flatnonzero(mask)[bundle["ok_mask"]]
                np.testing.assert_array_equal(p[ix], bundle["pid_src"])
                np.testing.assert_array_equal(co[ix], bundle["c_src"])
                if name == "3src_loco":
                    assert not np.intersect1d(p[ix], p[~mask]).size
                if v == "v3":
                    ref = s14.riemannian_mean(s14.compute_spd_covariances(x[ix], l[ix], shrink=.05))
                bundles.append(bundle)
            sources[name] = (ref, bundles)
    return fm, sources


def fit_feature(args):
    """One fitted fold model predicts both native and any frozen-model test views."""
    train, tests, y, p, folds, seed = args
    result = {k: np.full(len(y), np.nan) for k in tests}
    for fi, (tr, va) in enumerate(folds):
        # Step 43 asserts group disjointness on each actual inner split and
        # estimates scaling inside inner training, then refits on outer training.
        clf, mu, sd, _ = s43.fit_logreg_inner_cv_strict(train[tr], y[tr], p[tr], seed + 41*fi)
        for key, features in tests.items():
            result[key][va] = s43.pred_logreg(clf, mu, sd, features[va])
    return result


class Panel:
    """One fixed subject set and fold plan. Keys (training view, inference view)."""
    def __init__(self, data, seed, pool, device, smoke):
        self.y, self.p = data["y"], data["pids"]
        self.seed, self.pool, self.device = seed, pool, device
        self.epochs = 4 if smoke else 35
        self.folds = s43.make_strict_person_folds(self.y, self.p, seed=seed, n_splits=5)
        self.fold_id = np.full(len(self.y), -1)
        for fi, (tr, va) in enumerate(self.folds):
            assert not np.intersect1d(self.p[tr], self.p[va]).size
            assert np.all(self.fold_id[va] == -1)
            self.fold_id[va] = fi
        assert np.all(self.fold_id >= 0)

    def predict(self, key, view, names, extra=None, full_training=False):
        x, l, feats = view
        tests = {key: view, **(extra or {})}
        out = {k: np.full((len(names), len(self.y)), np.nan) for k in tests}
        jobs = {}
        for row, model in enumerate(names):
            if model in s24.CNNS:
                continue
            test_features = {k: val[2][model] for k, val in tests.items()}
            args = (feats[model], test_features, self.y, self.p, self.folds, self.seed)
            jobs[row] = self.pool.apply_async(fit_feature, (args,))
        for row, arch in enumerate(names):
            if arch not in s24.CNNS:
                continue
            for fi, (tr, va) in enumerate(self.folds):
                seed = self.seed + 100*fi
                groups, y = self.p[tr], self.y[tr]
                xt, lt = x[tr], l[tr]
                if full_training and l.max() > 4:
                    # Step 24c clips each row to four epochs. Use one row per
                    # epoch with the SAME PID. Both trainers split unique PIDs
                    # before flattening, preserving subject order and isolation.
                    assert np.all(lt == xt.shape[1])
                    groups, y = np.repeat(groups, lt), np.repeat(y, lt)
                    xt = xt.reshape(-1, 1, 16, 800)
                    lt = np.ones(len(y), dtype=int)
                ug = np.random.default_rng(seed).permutation(np.unique(groups))
                val = np.isin(groups, ug[:max(2, round(.15*len(ug)))])
                assert not np.intersect1d(groups[val], groups[~val]).size
                fitted = s43.s24c.train_cnn_unified(arch, xt, lt, y, "clf", self.device,
                                                    epochs=self.epochs, seed=seed, groups_tr=groups)
                for k, (tx, tl, _) in tests.items():
                    out[k][row, va] = s24.infer_eeg_cnn(*fitted, tx[va], tl[va], "clf", self.device)[0]
        for row, job in jobs.items():
            for k, values in job.get().items():
                out[k][row] = values
        return out

    def record(self, archive, prefix, probs, names):
        archive.update({prefix + "__" + key: value for key, value in dict(
            oof_probs=np.stack(list(probs.values())), arms=np.array(list(probs)), models=np.array(names),
            pids=self.p, y=self.y, fold=self.fold_id).items()})


def ab_task(i, data, source, fm, panel, archive, count):
    ref, (v3, v4) = source
    k = 2 * (np.minimum(data["n_ec"], data["n_eo"]) // 2)
    waves = {}
    for e in ("EC", "EO"):
        x = s24.apply_car(data["X_" + e.lower()], k)
        a, h, b, _ = s43.slice_halves(x, k)
        waves[e], waves[e+"A"], waves[e+"B"] = (x, k), (a, h), (b, h)
    ec, eo = waves["ECB"][0], waves["EOB"][0]
    fwd, rev = s43.synth_bidir_v3_fast(ec, h, eo, h, v3, panel.device)
    waves["ECv3"], waves["EOv3"] = (fwd, h), (rev, h)
    waves["ECv4"] = (s42.synth_eo2ec_v4(eo, h, v4, panel.device, ages_tgt=None)["WaveEdit_v4_ZS"], h)
    waves["EOv4"] = (s42.synth_ec2eo_v4(ec, h, v4, panel.device), h)
    views = {}
    for key, (x, l) in waves.items():
        feats = s24.encode_8_feature_backbones(x, l, ref, fm)
        feats["neurophys_12d"] = np.array([s43.extract_12dim_state_vector(a, int(n)) for a, n in zip(x, l)])
        views[key] = (x, l, feats)
    names = (*s43.DECODERS_10, "neurophys_12d")
    pred = {}
    for key, view in views.items():
        extra = {}
        if key in ("ECB", "EOB"):
            other = "EOB" if key == "ECB" else "ECB"
            extra = {t: views[t] for t in (other, key[:2]+"v3", key[:2]+"v4")}
        for test, prob in panel.predict(key, view, names, extra).items():
            pred[key, test] = prob

    def fuse(a, b, test=None):
        return .5 * (pred[a, a] + pred[b, test or b])

    probs = dict(Single_EC_Full=pred["EC", "EC"], Single_EO_Full=pred["EO", "EO"],
                 Sustained_EC=fuse("ECA", "ECB"), Sustained_EO=fuse("EOA", "EOB"),
                 Real_Dual_AB=fuse("ECA", "EOB"), Real_Dual_BA=fuse("EOA", "ECB"),
                 Real_Dual_AA=fuse("ECA", "EOA"))
    comparisons = []
    for src, dst in (("EC", "EO"), ("EO", "EC")):
        mismatch = f"FrozenReal_DirectMismatch_{src}_in_{dst}"
        probs[mismatch] = fuse(src+"A", dst+"B", src+"B")
        for v in ("v3", "v4"):
            sim = f"Sim_Dual_{src}_to_{dst}_{v}"
            fixed = f"FrozenReal_SimDual_{src}_to_{dst}_{v}"
            probs[sim] = fuse(src+"A", dst+v)
            probs[fixed] = fuse(src+"A", dst+"B", dst+v)
            comparisons.extend([("Real_Dual_AB", sim), (sim, "Sustained_"+src),
                                (fixed, mismatch), ("Real_Dual_AB", fixed)])
            if src == "EO":
                comparisons.extend([("Real_Dual_BA", sim), ("Real_Dual_BA", fixed)])
    prefix = "ab__" + TASKS[i]
    panel.record(archive, prefix, probs, names)
    archive[prefix+"__K_even"] = k
    w, = bootstrap_weights([data], count, SEED + 500 + i)
    summary, means = summarize(probs, names, panel.y, w)
    g = gains(means)
    tests = {key: contrast(val) for key, val in g.items()}
    tests.update({a+" - "+b: contrast(means[a]-means[b]) for a, b in comparisons})
    assert len(probs) == 17 and len(tests) == 26
    result = dict(n=len(k), cases=int(panel.y.sum()), seed=panel.seed,
                  seconds_counts={str(4*n): int(sum(k == n)) for n in np.unique(k)},
                  checkpoint="3src_loco" if i < 2 else "dev4", arms=summary, contrasts=tests)
    return result, (dict(y=panel.y, pids=panel.p), probs, g)


def epoch_features(x, fm):
    """Step 9 on singleton epoch rows bypasses both legacy two-epoch caps."""
    flat = x.reshape(-1, 1, 16, 800)
    chunks = []
    for start in range(0, len(flat), 512):
        batch = flat[start:start+512]
        chunks.append(s9.encode_all_5_fms(batch, np.ones(len(batch), int), *fm))
    return {m: np.concatenate([c[m] for c in chunks]).reshape(*x.shape[:2], -1) for m in s24.FM_NAMES}


def slice_features(x, l, embeddings, ref):
    w = s7.extract_welch_and_morphology(x, l)
    cov = s14.compute_spd_covariances(x, l, shrink=.05)
    return dict(welch_165d=w["feat_165"].astype(np.float32),
                welch_si85d=w["feat_si85"].astype(np.float32),
                riemannian_spd=s14.tangent_space_project(cov, ref).astype(np.float64),
                **{m: z.mean(axis=1) for m, z in embeddings.items()})


def duration_plan(seconds):
    """Each branch key is (state, start epoch, exclusive stop)."""
    k = seconds // 4
    h = k // 2
    ea, eb, oa, ob = ("ec", 0, h), ("ec", h, k), ("eo", 0, h), ("eo", h, k)
    core = dict(Single_EC=((1., ("ec", 0, k)),), Single_EO=((1., ("eo", 0, k)),),
                Sustained_2EC=((.5, ea), (.5, eb)), Sustained_2EO=((.5, oa), (.5, ob)),
                Real_Dual_50_50=((.5, ea), (.5, ob)), Real_Dual_50_50_AA=((.5, ea), (.5, oa)))
    sweep = {}
    if k >= 4:
        for pct in (75, 25):
            cut = k*pct//100
            for label, weight in (("weighted", pct/100), ("equal", .5)):
                sweep[f"Dual_{pct}EC_{100-pct}EO_{label}"] = (
                    (weight, ("ec", 0, cut)), (1-weight, ("eo", cut, k)))
    return core, sweep

def duration_grid(grid, times, panel, data, embeddings, ref, archive, count, boot_seed):
    plans = {t: duration_plan(t) for t in times}
    required = {key for core, _ in plans.values() for arm in core.values() for _, key in arm}
    keys = {key for pair in plans.values() for arms in pair for arm in arms.values() for _, key in arm}
    names = tuple(s43.DECODERS_10)
    rows = [names.index(m) for m in FEATURES]
    preds = {}
    for key in sorted(keys):
        e, a, b = key
        x = data["X_"+e][:, a:b]
        l = np.full(len(panel.y), b-a, int)
        z = {m: val[:, a:b] for m, val in embeddings[e].items()}
        feats = slice_features(x, l, z, ref)
        models = names if key in required else FEATURES
        preds[key] = panel.predict(key, (x, l, feats), models, full_training=True)[key]

    def combine(plan, sweep):
        result = {}
        for arm, parts in plan.items():
            result[arm] = sum(weight * (preds[k][rows] if sweep and k in required else preds[k])
                              for weight, k in parts)
        return result

    w, = bootstrap_weights([data], count, boot_seed)
    results, curves = {}, {}
    for t, (core, sweep) in plans.items():
        prefix = f"c__{grid}__{t}s"
        probs = combine(core, False)
        panel.record(archive, prefix, probs, names)
        arms, means = summarize(probs, names, panel.y, w)
        tests = {}
        curves[t] = means.copy()
        for base in ("Sustained_2EC", "Sustained_2EO", "Single_EC", "Single_EO"):
            key = "Real_Dual_50_50 - " + base
            curves[t][key] = means["Real_Dual_50_50"] - means[base]
            tests[key] = contrast(curves[t][key])
        if sweep:
            alloc = combine(sweep, True)
            panel.record(archive, prefix+"__allocation", alloc, FEATURES)
            arms.update(summarize(alloc, FEATURES, panel.y, w)[0])
        results[str(t)] = dict(arms=arms, contrasts=tests)
    # Common bootstrap weights for both endpoints, including change in dual gain.
    change = {f"{times[-1]}s - {t}s": {a: contrast(v-curves[t][a]) for a, v in curves[times[-1]].items()}
              for t in (8, 32) if t in times and t < times[-1]}
    return dict(n=len(panel.y), cases=int(panel.y.sum()), seed=panel.seed, bootstrap_seed=boot_seed,
                seconds=results, duration_changes=change)


def run_c(cache, sources, fm, pool, smoke, archive, count):
    results = {}
    shared_features = {}
    shared = set(np.intersect1d(cache[0]["pids"], cache[1]["pids"])) if not smoke else set()
    for i, original in cache.items():
        grids = [(g, ts) for g, (j, ts) in GRIDS.items() if i == j]
        if smoke:
            grids = [("ds003490_PD_smoke_32s", [8, 16, 32])]
        ref = sources["3src_loco" if i < 2 else "dev4"][0]
        length = np.minimum(original["n_ec"], original["n_eo"])
        idx = np.flatnonzero(length >= grids[0][1][-1]//4)
        if smoke:
            idx = idx[small(original["y"][idx])]
        length = np.minimum(length[idx], grids[-1][1][-1]//4)
        # Compute each retained epoch once across both grids. Pad only after encoding.
        embeddings, waves = {}, {}
        for e in ("ec", "eo"):
            x = s24.apply_car(original["X_"+e][idx, :length.max()], length)
            waves["X_"+e] = x
            valid = np.arange(x.shape[1])[None, :] < length[:, None]
            # The two TDBRAIN tasks refer to the same raw HC recordings.
            # Reuse only label-free embeddings, never fits or predictions.
            pids = original["pids"][idx]
            reuse = np.array([i == 1 and p in shared for p in pids])
            encode = valid & ~reuse[:, None]
            flat = epoch_features(x[encode][:, None], fm)
            embeddings[e] = {}
            for m, values in flat.items():
                z = np.zeros((*valid.shape, values.shape[-1]), np.float32)
                z[encode] = values[:, 0]
                if i < 2:
                    for row, pid in enumerate(pids):
                        if pid in shared:
                            key = (pid, e, m)
                            n = length[row]
                            if i == 0:
                                shared_features[key] = z[row, :n].copy()
                            else:
                                z[row, :n] = shared_features.pop(key)
                embeddings[e][m] = z
            # Compare all eight feature paths at the common legacy horizon.
            sample = x[:3, :2]
            l = np.full(len(sample), 2)
            direct = s24.encode_8_feature_backbones(sample, l, ref, fm)
            fast = slice_features(sample, l, {m: z[:3, :2] for m, z in embeddings[e].items()}, ref)
            for m in FEATURES:
                np.testing.assert_allclose(fast[m], direct[m], rtol=1e-3, atol=2e-3,
                                           equal_nan=False, err_msg=m)
        for j, (grid, times) in enumerate(grids):
            keep = length >= times[-1]//4
            data = dict(y=original["y"][idx[keep]], pids=original["pids"][idx[keep]], **take(waves, keep))
            emb = {e: take(z, keep) for e, z in embeddings.items()}
            print(grid, len(data["y"]), flush=True)
            panel = Panel(data, SEED+101+i, pool, fm[-1], smoke)
            results[grid] = duration_grid(grid, times, panel, data, emb, ref, archive, count, SEED+800+2*i+j)
    assert not shared_features
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("all", "ab", "cache", "c"), default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions are required")
    assert RES_DIR.resolve() == RES_DIR and RES_DIR.is_dir()
    start = time.monotonic()
    suffix = "_smoke" if args.smoke else ""
    for var in ("TMPDIR", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH", "MPLCONFIGDIR"):
        os.environ[var] = str(RES_DIR / ("step45_runtime"+suffix))
    Path(os.environ["TMPDIR"]).mkdir(exist_ok=True)
    global s43, s42, s7, s9, s24, s14, FEATURES, torch
    import torch
    import step43_equal_duration_10dec_and_oos_electrophys as s43
    import step42_method_upgrade_ocular_and_adaptive_prior as s42
    from threadpoolctl import threadpool_limits
    s7, s9, s24, s14 = s43.s7, s43.s9, s43.s24, s43.s14
    FEATURES = (*s24.TRAD_ML, *s24.FM_NAMES)
    assert s43.SEED == SEED and len(s43.DECODERS_10) == 10 and s7.FM_MAX_EP == 2
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    random.seed(SEED)
    np.random.seed(SEED)
    refs = subjects()
    if args.part != "ab":
        cache = build_or_load_multiduration_cache(refs, args.smoke)
        print("Verified cache against sub8", flush=True)
        if args.part == "cache":
            return
    count = 200 if args.smoke else 2000
    path = RES_DIR / (Path(__file__).stem + suffix + ".json")
    npz = RES_DIR / ("step45_oof_predictions" + suffix + ".npz")
    report = dict(seed=SEED, smoke=args.smoke, n_boot=count,
                  panel=list(s43.DECODERS_10), allocation_panel=list(FEATURES),
                  duration_unit="4 s per retained clean epoch, not necessarily contiguous wall time",
                  gain="G_EC and G_EO subtract Sustained_EC and Sustained_EO respectively",
                  allocation="weighted uses duration proportions, equal uses 0.5 per branch",
                  inference="Percentile CI on paired fixed OOF mean of 10 AUROCs. Twice smaller sign tail with +1 correction. Single-class redraw.",
                  interactions_method="Joint union PID counts for overlap, independent streams otherwise. BH per six pairs per dual and baseline.",
                  oof_axes=["arm", "model", "row"],
                  exposure="AB Step43: first 2 epochs per FM, up to 4 CNN training epochs of signal per person, all CNN test windows. C uses all clean epochs.",
                  cnn_epochs=dict(EEGNet=4 if args.smoke else 35, ShallowConvNet=4 if args.smoke else 25),
                  cache_check="PID, label, length and all valid sub8 samples (rtol=atol=1e-5) for C")
    archive = {}
    if args.part != "all" and (path.exists() or npz.exists()):
        previous = json.loads(path.read_text())
        other = "ab" if args.part == "c" else "c"
        if other in previous:
            report[other] = previous[other]
            with np.load(npz) as z:
                archive.update({k: z[k] for k in z.files if k.startswith(other+"__")})
    # Start CPU workers before initializing the accelerator. No CUDA work in children.
    with mp.get_context("fork").Pool(10) as pool:
        device = torch.device("cuda")
        torch.manual_seed(SEED)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        fm, sources = load_models(device, args.part != "c")
        if args.part != "c":
            runs, tasks = {}, {}
            for i, name in enumerate(TASKS):
                d = refs[i]
                if args.smoke:
                    d = take(d, small(d["y"]))
                print(name, len(d["y"]), flush=True)
                if not args.smoke:
                    baseline = RES_DIR / "step43_equal_duration_10dec_and_oos_electrophys.json"
                    if baseline.exists():
                        prior = json.loads(baseline.read_text())["part1_equal_duration_10dec_tasks"][name]
                        assert (len(d["y"]), int(d["y"].sum())) == (prior["n_subjects"], prior["n_pos"])
                panel = Panel(d, SEED+101+i, pool, device, args.smoke)
                source = sources["3src_loco" if i < 2 else "dev4"]
                tasks[name], runs[i] = ab_task(i, d, source, fm, panel, archive, count)
            report["ab"] = dict(tasks=tasks, interactions=interactions(runs, count))
            save(npz, archive)
            save(path, report)
        if args.part != "ab":
            report["c"] = run_c(cache, sources, fm, pool, args.smoke, archive, count)
            save(npz, archive)
            save(path, report)
    print(path, npz, "elapsed seconds", round(time.monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    main()
