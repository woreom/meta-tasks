"""Tests from the independent review: each one kills mutants that the first suite let through."""
import copy, csv, hashlib, json, math, os, sys
import numpy as np, pytest, torch, torch.nn as nn, torch.nn.functional as F
from interface_test import attach as A, config as C, cost as K, data as D, evaluate as E, learners as L, models as M, objectives as O, summarize as S, train as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class HandAdam:
    def __init__(s, lr): s.lr, s.t, s.m, s.v = lr, 0, None, None
    def step(s, g):
        s.t += 1
        s.m = [0.1 * x if s.m is None else 0.9 * s.m[k] + 0.1 * x for k, x in enumerate(g)] if s.m is None else [0.9 * m + 0.1 * x for m, x in zip(s.m, g)]
        s.v = [0.001 * x * x for x in g] if s.v is None else [0.999 * v + 0.001 * x * x for v, x in zip(s.v, g)]
        return [s.lr * (m / (1 - 0.9 ** s.t)) / ((v / (1 - 0.999 ** s.t)).sqrt() + 1e-8) for m, v in zip(s.m, s.v)]

def _mk(obj, att, w, learner="pn"):
    enc = M.build_encoder("test", 0); o = O.build(obj, enc, 96, 64, 0)
    ln = L.build(learner).double(); enc.double(); o.head.double()
    return enc, o, ln, A.Trainer(enc, ln, o, att, w, alpha=1e-4, lam=1e-6, head_lr=3e-4, way=2, shot=2)

@pytest.mark.parametrize("diag", [False, True])
@pytest.mark.parametrize("obj", ["rec_mean", "rotation", "arcface"])
@pytest.mark.parametrize("att,w", [("slot", None), ("sum", 0.37)])
def test_three_steps_equal_a_hand_written_implementation(att, w, obj, diag):
    enc, o, ln, st = _mk(obj, att, w)
    e, h = copy.deepcopy(enc), copy.deepcopy(o.head)
    th, ph = list(e.parameters()), list(h.parameters())
    oT, oM, oH = HandAdam(1e-4), HandAdam(1e-6), HandAdam(3e-4)
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    yb, yq = torch.tensor([7, 7, 3, 3, 7, 7, 3, 3]), torch.tensor([0, 0, 1, 1])
    for k in range(3):
        x = torch.rand(8, 3, 96, 96, generator=torch.Generator().manual_seed(k)).double()
        d = st.step(x, yb, yq, g1, diagnostics=diag)
        e.train(); h.train(); z = e(x); f = z.flatten(1)
        lg = -((f[4:, None] - f[:4].view(2, 2, -1).mean(1)[None]) ** 2).sum(-1) / f.shape[1] ** 0.5
        jt = F.cross_entropy(lg, yq)
        if obj == "rec_mean": jm = ((h(z) - x) ** 2).mean()
        elif obj == "arcface": jm = F.cross_entropy(h(f, yb), yb)
        else:
            r = torch.randint(0, 4, (8,), generator=g2)
            xr = torch.stack([torch.rot90(x[i], int(r[i]), (1, 2)) for i in range(8)])
            keep = {nm: b.clone() for nm, b in e.named_buffers()}
            jm = F.cross_entropy(h(e(xr).flatten(1)), r)
        gT = torch.autograd.grad(jt, th, retain_graph=True); gM = torch.autograd.grad(jm, th + ph); n = len(th)
        if obj == "rotation":
            for nm, b in e.named_buffers(): b.copy_(keep[nm])
        dT = oT.step(list(gT) if att == "slot" else [a + w * b for a, b in zip(gT, gM)])
        dM = oM.step(list(gM[:n])) if att == "slot" else None; dH = oH.step(list(gM[n:]))
        nrm = lambda v: math.sqrt(sum(float((u ** 2).sum()) for u in v))
        assert float(d["J_T"]) == pytest.approx(float(jt), rel=1e-6)
        assert float(d["J_M"]) == pytest.approx(float(jm), rel=1e-6)
        assert float(d["acc"]) == pytest.approx(float((lg.argmax(1) == yq).float().mean()))
        if diag:
            N = sum(u.numel() for u in th)
            assert d["norm_g_T"] == pytest.approx(nrm(gT), rel=1e-6) and d["norm_g_M"] == pytest.approx(nrm(gM[:n]), rel=1e-6)
            assert d["learner_step_rms"] == pytest.approx(nrm(dT) / math.sqrt(N), rel=1e-5)
            if att == "slot":
                assert d["aux_step_rms"] == pytest.approx(nrm(dM) / math.sqrt(N), rel=1e-5)
                assert d["aux_step_max"] == pytest.approx(max(float(u.abs().max()) for u in dM), rel=1e-6)
        with torch.no_grad():
            for i, p in enumerate(th): p -= dT[i] + (dM[i] if dM else 0)
            for i, p in enumerate(ph): p -= dH[i]
    for a, b in zip(list(enc.parameters()) + list(o.head.parameters()), th + ph):
        assert float((a - b).abs().max()) < 1e-8
    for (n1, a), (_, b) in zip(enc.named_buffers(), e.named_buffers()):
        assert torch.allclose(a.double(), b.double(), atol=1e-8), n1

@pytest.mark.parametrize("name", ["pn", "ridge"])
def test_learner_gradients_equal_the_explicit_formula(name):
    z = torch.randn(10, 6, dtype=torch.float64, requires_grad=True); yq = torch.tensor([0, 0, 0, 1, 1, 1])
    ln = L.build(name).double()
    g = torch.autograd.grad(F.cross_entropy(ln.logits(z, 2, 2), yq), z)[0]
    zs, zq = z[:4], z[4:]
    if name == "pn":
        lg = -((zq[:, None] - zs.view(2, 2, -1).mean(1)[None]) ** 2).sum(-1) / z.shape[1] ** 0.5
    else:
        Y = torch.tensor([[1., 0], [1, 0], [0, 1], [0, 1]]).double()
        lg = 10. * zq @ torch.inverse(zs.t() @ zs + 50. * torch.eye(6).double()) @ zs.t() @ Y
    assert torch.allclose(g, torch.autograd.grad(F.cross_entropy(lg, yq), z)[0], atol=1e-8)

def test_input_normalisation():
    enc = M.build_encoder("test", 0).eval(); x = torch.rand(2, 3, 96, 96)
    assert torch.allclose(enc(x), enc.body(2 * x - 1), atol=1e-5)

def test_rotation_objective_sees_the_rotated_images_with_batch_statistics():
    enc = M.build_encoder("test", 0); o = O.build("rotation", enc, 96, 64, 0); enc.train(); x = torch.rand(8, 3, 96, 96)
    ref = copy.deepcopy(enc).train(); xr, r = O.rotate_batch(x, torch.Generator().manual_seed(5))
    got = o.loss(enc, enc(x), x, None, torch.Generator().manual_seed(5))
    assert torch.allclose(got, F.cross_entropy(o.head(ref(xr).flatten(1)), r), atol=1e-5)

def test_arcface_settings_and_labels():
    enc = M.build_encoder("test", 0); o = O.build("arcface", enc, 96, 64, 0)
    assert (o.head.s, o.head.m) == (30.0, 0.5) and o.head.weight.shape[0] == 64

@pytest.mark.parametrize("name", ["rec_mean", "rotation", "arcface"])
def test_heads_differ_between_seeds(name):
    enc = M.build_encoder("test", 0)
    a, b = (next(p for p in O.build(name, enc, 96, 64, s).head.parameters() if p.dim() > 1) for s in (0, 1))
    assert not torch.equal(a, b)

def test_resize_scales_and_aligns():
    x = torch.randint(0, 256, (2, 3, 84, 84), dtype=torch.uint8)
    assert torch.allclose(D.resize(x, 96), F.interpolate(x.float() / 255, (96, 96), mode="bilinear", align_corners=False))

def test_augmentation_geometry_and_jitter():
    x = torch.randint(1, 256, (1, 3, 20, 20), dtype=torch.uint8, generator=torch.Generator().manual_seed(0)).repeat(64, 1, 1, 1)
    out = D.augment(x, 20, torch.Generator().manual_seed(0), pad=2, jitter=0.0)
    big = F.pad(x[0].float() / 255, (2, 2, 2, 2)); found = set()
    for v in out:
        hit = [(t, l, f) for t in range(5) for l in range(5) for f in (0, 1)
               if torch.allclose(v, big[:, t:t + 20, l:l + 20].flip(2) if f else big[:, t:t + 20, l:l + 20], atol=1e-5)]
        assert len(hit) == 1; found.add(hit[0])
    for k, n in ((0, 5), (1, 5), (2, 2)):
        assert len({h[k] for h in found}) == n
    j = D.augment(x, 20, torch.Generator().manual_seed(0), pad=0, jitter=0.4)
    assert len({round(float(v.mean()), 3) for v in j}) > 10

def test_load_split_keeps_channels_and_orientation(tmp_path):
    import pickle
    img = np.random.RandomState(0).randint(0, 256, (4, 84, 84, 3)).astype(np.uint8)
    pickle.dump({"data": img, "labels": [1, 0, 1, 0]}, open(tmp_path / "miniImageNet_category_split_val.pickle", "wb"))
    x = D.load_split(str(tmp_path), "val", per_class=2)
    assert np.array_equal(x[0, 1].numpy(), img[3].transpose(2, 0, 1)) and np.array_equal(x[1, 0].numpy(), img[0].transpose(2, 0, 1))

def test_embed_equals_the_encoder_image_by_image(tiny_images):
    enc = M.build_encoder("test", 0); enc.train(); z = E.embed(enc, tiny_images, 96, batch=7)
    enc.eval()
    with torch.no_grad():
        for c, i in ((0, 1), (2, 5), (5, 23)):
            want = enc(F.interpolate(tiny_images[c, i][None].float() / 255, (96, 96), mode="bilinear", align_corners=False)).flatten()
            assert torch.allclose(z[c, i], want, atol=1e-4)

def _cfg():
    cfg = C.load(os.path.join(ROOT, "configs", "mini_imagenet.yaml")); t = cfg["interface_test"]
    t.update(backbone="test", train_episodes=6, val_at=[2, 4, 6], equal_time_episodes=8, head_lr=3e-4)
    cfg["episodes"].update(val=20, test=30); cfg["dataset"]["classes"] = {"train": 6, "val": 6, "test": 6}
    return cfg

def _data():
    g = torch.Generator().manual_seed(1)
    return {s: torch.randint(0, 256, (6, 24, 3, 84, 84), dtype=torch.uint8, generator=g) for s in ("train", "val", "test")}

def _h(v): return hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest()

def test_setup_passes_every_rate_and_weight():
    cfg, d = _cfg(), _data()
    for a in C.arms(cfg):
        st, _ = T.setup(cfg, a, 0, d, torch.device("cpu"))
        assert st.opt.param_groups[0]["lr"] == 1e-4 and st.w == a.get("w")
        if a["attach"] == "slot": assert st.opt_aux.param_groups[0]["lr"] == 1e-6
        if st.phi: assert st.opt_head.param_groups[0]["lr"] == 3e-4
        for o in st.optimizers(): assert o.param_groups[0]["betas"] == (0.9, 0.999) and o.param_groups[0]["eps"] == 1e-8
        if a["attach"] == "sum": assert a["name"].startswith("pn_sum_w%s_" % ("%g" % a["w"]).replace(".", "p"))
        assert a["name"].startswith(a["learner"])

def test_stream_stays_identical_across_arms_after_several_steps():
    cfg, d, out = _cfg(), _data(), {}
    for n in ("pn_base", "pn_slot_rotation", "pn_sum_w1_rotation", "pn_slot_arcface", "pn_slot_rec_mean", "ridge_base"):
        a = [v for v in C.arms(cfg) if v["name"] == n][0]; st, s = T.setup(cfg, a, 0, d, torch.device("cpu")); hs = []
        for _ in range(3):
            x, yb, yq = s.next(); hs.append(_h(x) + _h(yb)); st.step(x, yb, yq, s.gen_aux)
        out[n] = tuple(hs)
    assert len(set(out.values())) == 1 and len(set(out["pn_base"])) == 3

def test_episodes_and_augmentation_change_with_the_seed(monkeypatch):
    cfg, d = _cfg(), _data()
    s0, s1 = (T.Stream(cfg, d["train"], s, torch.device("cpu")) for s in (0, 1))
    assert not torch.equal(s0.sampler.sample()[1], s1.sampler.sample()[1])
    for a in ("gen_aug", "gen_aux"):
        assert getattr(s0, a).initial_seed() != getattr(s1, a).initial_seed()
    calls = []
    monkeypatch.setattr(D, "augment", lambda x, size, gen: (calls.append(gen), D.resize(x, size))[1])
    s0.next(); assert calls == [s0.gen_aug]

@pytest.mark.parametrize("name", ["pn_slot_rec_mean", "ridge_base"])
def test_selection_uses_validation_and_test_uses_the_selected_weights(tmp_path, monkeypatch, name):
    cfg, d = _cfg(), _data(); arm = [a for a in C.arms(cfg) if a["name"] == name][0]; log = []
    real = E.embed
    def embed(enc, img, size, batch=200):
        log.append([id(img), _h(torch.cat([v.double().flatten() for v in enc.state_dict().values()])), None, None]); return real(enc, img, size, batch)
    accs = iter([0.9, 0.5, 0.4, 0.3])
    def epacc(z, ep, learner, way, shot):
        log[-1][2] = _h(torch.as_tensor(ep[1])); log[-1][3] = [float(p) for p in learner.parameters()]
        return np.full(len(ep[0]), next(accs)) + np.linspace(-.01, .01, len(ep[0]))
    monkeypatch.setattr(E, "embed", embed); monkeypatch.setattr(E, "episode_accuracies", epacc)
    r = T.run(cfg, arm, 3, d, str(tmp_path), "cpu")
    v, t = log[:-1], log[-1]
    assert len(v) == 3 and all(x[0] == id(d["val"]) for x in v) and t[0] == id(d["test"])
    fx = {s: _h(torch.as_tensor(D.fixed_episodes(6, 24, 5, 5, 15, n, sd)[1])) for s, n, sd in (("val", 20, T.VAL_SEED), ("test", 30, T.TEST_SEED))}
    assert all(x[2] == fx["val"] for x in v) and t[2] == fx["test"]
    assert r["selected_episode"] == 2 and r["test"]["acc"] == pytest.approx(30.0, abs=1e-6)
    assert t[1] == v[0][1] and t[3] == v[0][3] and v[0][1] != v[2][1]
    if name == "ridge_base": assert v[0][3] != v[2][3]
    ck = torch.load(str(tmp_path / (name + "_s3.pt")))
    assert _h(torch.cat([x.double().flatten() for x in ck["enc"].values()])) == v[0][1]

def test_macs_strided_and_grouped():
    assert K.macs(nn.Conv2d(4, 8, 3, stride=2, padding=1, groups=2, bias=False), torch.zeros(1, 4, 8, 8)) == 4 * 8 // 2 * 9 * 16
    assert K.macs(nn.Conv2d(4, 8, (3, 1), bias=False), torch.zeros(1, 4, 8, 8)) == 4 * 8 * 3 * 6 * 8
    assert K.macs(M.build_encoder("resnet18", 0), torch.zeros(1, 3, 96, 96)) == 333103104

def test_summary_ridge_base_val_curve_and_csv(tmp_path, monkeypatch):
    def fake(name, s, acc, val, **kw):
        json.dump({"arm": dict(name=name, learner=name.split("_")[0], **kw), "seed": s, "test": {"acc": acc, "ci": .2, "episodes": 10},
                   "val": [{"episode": 500, "acc": val}, {"episode": 1000, "acc": val + 10}], "selected_episode": 500, "episodes": 20000, "code": "c", "config": {"interface_test": {}}, "diagnostics": []}, open(os.path.join(str(tmp_path), "%s_s%d.json" % (name, s)), "w"))
    for s in range(3):
        fake("pn_base", s, 50. + s, 30. + s, attach="none", objective="none"); fake("ridge_base", s, 60. + 2 * s, 40. + s, attach="none", objective="none")
        fake("ridge_slot_rotation", s, 61. + s, 41. + s, attach="slot", objective="rotation")
    r = {x["name"]: x for x in S.rows(str(tmp_path), [0, 1, 2])}
    assert r["ridge_slot_rotation"]["delta_per_seed"] == pytest.approx([1, 0, -1])
    assert r["ridge_base"]["val"] == {"500": pytest.approx(41.), "1000": pytest.approx(51.)}
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(tmp_path)]); S.main()
    rows = {x["name"]: x for x in csv.DictReader(open(str(tmp_path / "summary.csv")))}
    for n, x in r.items():
        assert rows[n]["mean"] == "%.2f" % x["mean"] and rows[n]["sd"] == "%.2f" % x["sd"] and rows[n]["delta"] == "%+.2f" % x["delta"]
        assert [rows[n]["seed%d" % s] for s in range(3)] == ["%.2f" % v for v in x["per_seed"]]

def test_val_points_always_end_at_the_last_episode():
    cfg = C.load(os.path.join(ROOT, "configs", "mini_imagenet.yaml")); cfg["interface_test"]["equal_time_episodes"] = 43210
    arm = [a for a in C.arms(cfg) if a["length"] == "equal_time"][0]; p = C.val_points(cfg, arm)
    assert p[-1] == 43210 and p[:7] == cfg["interface_test"]["val_at"] and p == sorted(set(p))

def test_fixed_episodes_reject_duplicates():
    c, i = D.fixed_episodes(3, 3, 2, 1, 1, 20, 0)
    assert len({D.episode_key(a, b) for a, b in zip(c, i)}) == 20
