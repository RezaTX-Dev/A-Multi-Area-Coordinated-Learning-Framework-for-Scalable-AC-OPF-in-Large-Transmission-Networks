# =====================================================================
# hierarchical_opf_synthetic.py  —  synthetic-only learning version
# Run:  python hierarchical_opf_synthetic.py
# Requires: pip install pandapower torch scikit-learn networkx numpy pandas
# NOTE: No OPF solver is used. Labels are analytical synthetic targets.
# =====================================================================

# =====================================================================
# ███  MASTER CONTROL PANEL  ███
# =====================================================================
CFG = {
    # ---------- network ----------
    "network":   "case14",

    # ---------- synthetic data ----------
    "n_samples": 2000,
    "seed_data": 1,

    # ---------- partitioning ----------
    "n_areas":   2,

    # ---------- split ----------
    "split":      (0.8, 0.1),
    "seed_split": 123,

    # ---------- training ----------
    "seed_train":           0,
    "epochs":               200,
    "lr":                   1e-3,
    "batch":                64,
    "weight_decay":         1e-4,
    "grad_clip":            1.0,
    "early_stop_patience":  30,
    "log_every":            10,

    # ---------- architecture ----------
    "hidden_area":  64,
    "hidden_local": 96,
    "hidden_mlp":   256,
    "hidden_pignn": 128,

    # ---------- feasibility / post-projection ----------
    "taus":             [1e-2, 1e-3, 1e-4, 1e-5],
    "post_projection":  False,  # optional AC-PF check disabled by default
    "pp_pf_max_iter":   50,
    "pp_voltage_tol":   0.06,

    # ---------- runtime ----------
    "device":        "auto",
    "debug_cuda":    False,
    "deterministic": True,
    "verbose":       True,

    # ---------- output ----------
    "save_csv": True,
    "out_dir":  "results_synth",
}
# =====================================================================
# ███  END OF CONFIG  ███
# =====================================================================

import os, copy, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import networkx as nx
import pandapower as pp
import pandapower.networks as pn
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

# ---------------- device ----------------
if CFG["device"] == "auto":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    DEVICE = torch.device(CFG["device"])

if CFG["debug_cuda"] and torch.cuda.is_available():
    torch.cuda.set_sync_debug_mode("error")

if CFG["save_csv"]:
    os.makedirs(CFG["out_dir"], exist_ok=True)


def seed_everything(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if CFG["deterministic"]:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def reset_mem():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_mem():
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


print("Device :", DEVICE)
print("Network:", CFG["network"])
print("Data mode: SYNTHETIC ONLY (no OPF solver)")


# ----------------------------------------------------------------------
# 0.  Network factory
# ----------------------------------------------------------------------
_NETWORKS = {
    "case14":        pn.case14,
    "case118":        pn.case118,
    "case300":        pn.case300,
    "case1354pegase": pn.case1354pegase,
    "case1888rte":    pn.case1888rte,
    "case2869pegase": pn.case2869pegase,
    "case9241pegase": pn.case9241pegase,
    "case3120sp":     pn.case3120sp,
}


def build_network():
    key = CFG["network"]
    if key not in _NETWORKS:
        raise ValueError(f"Unknown network '{key}'. Choose from {list(_NETWORKS)}")
    net = _NETWORKS[key]()

    # Synthetic benchmark bounds. Some test cases place most base dispatch
    # at ext_grid and have near-zero p_mw in net.gen. Broaden the synthetic
    # generator ranges so analytical allocation is not clipped immediately.
    total_load = float(net.load.p_mw.sum()) if len(net.load) else 1.0
    n_gen = max(len(net.gen), 1)
    synthetic_p_cap = 1.5 * total_load / n_gen
    net.gen["min_p_mw"] = 0.0
    net.gen["max_p_mw"] = np.maximum(
        net.gen["p_mw"].to_numpy(dtype=float) * 2.0 + 1.0,
        synthetic_p_cap
    )
    net.gen["min_q_mvar"] = -0.5 * net.gen["max_p_mw"]
    net.gen["max_q_mvar"] = 0.5 * net.gen["max_p_mw"]
    net.gen["c2"] = 0.01
    net.gen["c1"] = 10.0
    net.gen["c0"] = 0.0
    return net


def save_df(df, name):
    if CFG["verbose"]:
        print(df.to_string(index=False))
    if CFG["save_csv"]:
        df.to_csv(os.path.join(CFG["out_dir"], name), index=False)


def build_case118():
    return build_network()


# ----------------------------------------------------------------------
# 1.  Ybus
# ----------------------------------------------------------------------
def build_ybus_manual(net):
    n_bus   = len(net.bus)
    Ybus    = np.zeros((n_bus, n_bus), dtype=complex)
    baseMVA = net.sn_mva
    Z_base  = net.bus.vn_kv.values**2 / baseMVA

    for line in net.line.itertuples():
        if not line.in_service:
            continue
        i, j   = line.from_bus, line.to_bus
        n_par  = getattr(line, 'parallel', 1) or 1
        r      = line.r_ohm_per_km * line.length_km / n_par
        x      = line.x_ohm_per_km * line.length_km / n_par
        c_nf   = getattr(line, 'c_nf_per_km', 0.0) * line.length_km * n_par
        z_pu   = (r + 1j * x) / Z_base[i]
        y_ser  = 1.0 / z_pu if abs(z_pu) > 1e-12 else 0.0
        b_sh   = 2 * np.pi * 50 * c_nf * 1e-9 * Z_base[i]
        Ybus[i, j] -= y_ser
        Ybus[j, i] -= y_ser
        Ybus[i, i] += y_ser + 1j * b_sh / 2
        Ybus[j, j] += y_ser + 1j * b_sh / 2

    for trafo in net.trafo.itertuples():
        if not trafo.in_service:
            continue
        i, j  = trafo.hv_bus, trafo.lv_bus
        vk    = trafo.vk_percent / 100.0
        z_pu  = 1j * vk * (baseMVA / trafo.sn_mva)
        y_ser = 1.0 / z_pu
        Ybus[i, j] -= y_ser
        Ybus[j, i] -= y_ser
        Ybus[i, i] += y_ser
        Ybus[j, j] += y_ser
    return Ybus


# ----------------------------------------------------------------------
# 1b.  Branch list (needed for thermal-violation and tie-flow metrics)
# ----------------------------------------------------------------------
def build_branches(net):
    baseMVA = net.sn_mva
    Z_base  = net.bus.vn_kv.values**2 / baseMVA
    branches = []
    for line in net.line.itertuples():
        if not line.in_service:
            continue
        i, j   = line.from_bus, line.to_bus
        n_par  = getattr(line, 'parallel', 1) or 1
        r      = line.r_ohm_per_km * line.length_km / n_par
        x      = line.x_ohm_per_km * line.length_km / n_par
        c_nf   = getattr(line, 'c_nf_per_km', 0.0) * line.length_km * n_par
        z_pu   = (r + 1j * x) / Z_base[i]
        y_ser  = 1.0 / z_pu if abs(z_pu) > 1e-12 else 0.0
        b_sh   = 2 * np.pi * 50 * c_nf * 1e-9 * Z_base[i]
        S_rated = (np.sqrt(3) * line.max_i_ka * net.bus.vn_kv.values[i] * n_par / baseMVA
                   if getattr(line, "max_i_ka", 0) > 0 else 100.0)
        branches.append(dict(i=i, j=j, y_ser=y_ser, b_sh=b_sh, S_rated=S_rated))
    for trafo in net.trafo.itertuples():
        if not trafo.in_service:
            continue
        i, j = trafo.hv_bus, trafo.lv_bus
        vk   = trafo.vk_percent / 100.0
        z_pu = 1j * vk * (baseMVA / trafo.sn_mva)
        y_ser = 1.0 / z_pu
        branches.append(dict(i=i, j=j, y_ser=y_ser, b_sh=0.0,
                             S_rated=trafo.sn_mva / baseMVA))
    return branches


# ----------------------------------------------------------------------
# 2.  Synthetic data
# ----------------------------------------------------------------------
def _bounded_allocation(total, weights, lower, upper):
    """
    Deterministically allocate a requested total across units while
    respecting box limits. This is an analytical synthetic dispatch rule,
    NOT an OPF solution.
    """
    weights = np.asarray(weights, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    weights = np.maximum(weights, 1e-8)

    total = float(np.clip(total, lower.sum(), upper.sum()))
    out = lower.copy()
    remaining = total - out.sum()
    active = np.ones(len(out), dtype=bool)

    for _ in range(len(out) + 2):
        if remaining <= 1e-10 or not active.any():
            break
        w = weights * active
        proposal = remaining * w / max(w.sum(), 1e-12)
        room = upper - out
        add = np.minimum(proposal, room)
        out += add
        remaining = total - out.sum()
        active = room - add > 1e-10

    return out


def generate_synthetic_data(net, n_samples=2000, seed=0):
    """
    Create an explicitly synthetic supervised mapping.

    Inputs:
        X = [Pd(bus), Qd(bus), Pres(bus)]

    Targets:
        Y = [Pg(generator), Qg(generator), Vm(bus), theta(bus)]

    The targets are generated from deterministic analytical rules:
      * active generation is allocated proportionally to nominal capacity,
        after subtracting renewable injections;
      * reactive generation is allocated from aggregate reactive demand;
      * voltage magnitudes are generated from local reactive stress and
        local renewable support;
      * voltage angles are obtained from a linearized DC network equation.

    No pandapower.runopp(), OPF solver, or power-flow solver is called here.
    These are synthetic labels, not optimal AC-OPF solutions.
    """
    rng = np.random.default_rng(seed)
    n_bus, n_gen = len(net.bus), len(net.gen)
    baseMVA = float(net.sn_mva)

    p_nom = np.zeros(n_bus, dtype=float)
    q_nom = np.zeros(n_bus, dtype=float)
    for row in net.load.itertuples():
        p_nom[int(row.bus)] += float(row.p_mw)
        q_nom[int(row.bus)] += float(row.q_mvar)

    gen_bus = net.gen.bus.to_numpy(dtype=int)
    p_gen_nom = np.maximum(net.gen.p_mw.to_numpy(dtype=float), 1.0)
    p_gen_min = net.gen.min_p_mw.to_numpy(dtype=float)
    p_gen_max = net.gen.max_p_mw.to_numpy(dtype=float)
    q_gen_min = net.gen.min_q_mvar.to_numpy(dtype=float)
    q_gen_max = net.gen.max_q_mvar.to_numpy(dtype=float)

    # Renewable capacity is capped as a fraction of total nominal demand.
    # This avoids routinely creating impossible net-load scenarios.
    total_p_nom = max(float(p_nom.sum()), 1.0)
    p_res_max = rng.uniform(0.0, 1.0, size=n_bus)
    p_res_max *= (0.15 * total_p_nom / max(p_res_max.sum(), 1e-12))
    p_res_max[rng.random(n_bus) < 0.55] = 0.0

    Ybus = build_ybus_manual(net)
    # DC approximation: Bdc * theta = P_injection (per unit).
    Bdc = -np.imag(Ybus)
    slack = int(net.ext_grid.bus.values[0])

    keep = np.arange(n_bus) != slack
    B_red = Bdc[np.ix_(keep, keep)].copy()
    # Small numerical regularizer; does not replace a power-flow solve.
    B_red += 1e-9 * np.eye(B_red.shape[0])

    X_load = np.zeros((n_samples, 2 * n_bus), dtype=np.float64)
    X_res = np.zeros((n_samples, n_bus), dtype=np.float64)
    Y_gen = np.zeros((n_samples, 2 * n_gen), dtype=np.float64)
    Y_bus = np.zeros((n_samples, 2 * n_bus), dtype=np.float64)

    p_weights = p_gen_nom / max(p_gen_nom.sum(), 1e-12)
    q_weights = np.maximum(np.abs(p_gen_nom), 1.0)
    q_weights = q_weights / q_weights.sum()

    for s in range(n_samples):
        alpha = rng.uniform(0.70, 1.30)
        bus_noise = np.clip(rng.normal(0.0, 0.04, n_bus), -0.10, 0.10)

        p_d = np.maximum(0.0, alpha * (1.0 + bus_noise) * p_nom)
        q_d = np.maximum(0.0, alpha * (1.0 + bus_noise) * q_nom)
        p_res = rng.beta(2.0, 5.0, size=n_bus) * p_res_max

        # Analytical active dispatch: meet net demand with a small fixed
        # loss allowance, subject to generator limits.
        net_active_demand = max(float(p_d.sum() - p_res.sum()), 0.0)
        target_pg = 1.005 * net_active_demand
        p_g = _bounded_allocation(
            target_pg, p_weights, p_gen_min, p_gen_max
        )

        # Synthetic reactive support rule. It is intentionally an
        # analytical target rule, not an AC-OPF or AC-PF result.
        target_qg = 0.30 * float(q_d.sum())
        q_g = _bounded_allocation(
            target_qg, q_weights, q_gen_min, q_gen_max
        )

        # Bus-level voltage proxy: local reactive stress lowers voltage;
        # local renewable injection and generator reactive support raise it.
        q_support = np.zeros(n_bus, dtype=float)
        for gi, bus in enumerate(gen_bus):
            q_support[bus] += q_g[gi]

        q_scale = max(float(q_nom.max()), 1.0)
        p_res_scale = max(float(p_res_max.max()), 1.0)
        vm = (
            1.0
            - 0.025 * (q_d - q_support) / q_scale
            + 0.008 * p_res / p_res_scale
        )
        vm = np.clip(vm, 0.95, 1.05)

        # DC-angle approximation. Renewable power is explicitly included.
        p_inj = -p_d + p_res
        for gi, bus in enumerate(gen_bus):
            p_inj[bus] += p_g[gi]

        p_red_pu = p_inj[keep] / baseMVA
        try:
            theta_red = np.linalg.solve(B_red, p_red_pu)
        except np.linalg.LinAlgError:
            theta_red = np.linalg.lstsq(B_red, p_red_pu, rcond=1e-10)[0]

        theta = np.zeros(n_bus, dtype=float)
        theta[keep] = theta_red
        theta = np.clip(theta, -0.6, 0.6)

        X_load[s, :n_bus] = p_d
        X_load[s, n_bus:] = q_d
        X_res[s] = p_res
        Y_gen[s, :n_gen] = p_g
        Y_gen[s, n_gen:] = q_g
        Y_bus[s, :n_bus] = vm
        Y_bus[s, n_bus:] = theta

    X = np.hstack([X_load, X_res])
    Y = np.hstack([Y_gen, Y_bus])

    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise RuntimeError("Synthetic dataset contains NaN or Inf values.")

    print(
        f"   Synthetic samples created: X={X.shape}, Y={Y.shape}; "
        "no OPF or power-flow solver was called."
    )
    print(
        "   Target generation: analytical dispatch + voltage proxy + "
        "linearized DC-angle approximation."
    )
    return X, Y, n_bus, n_gen, gen_bus, slack


# ----------------------------------------------------------------------
# 3.  Partition + area features
# ----------------------------------------------------------------------
def spectral_partition(net, K=4, seed=0):
    Ybus = build_ybus_manual(net)
    W = np.abs(Ybus.imag); np.fill_diagonal(W, 0)
    d = W.sum(axis=1); d[d == 0] = 1.0
    D_inv_sqrt = np.diag(1.0 / np.sqrt(d))
    L_sym = np.eye(len(net.bus)) - D_inv_sqrt @ W @ D_inv_sqrt
    _, eigvecs = np.linalg.eigh(L_sym)
    return KMeans(n_clusters=K, random_state=seed, n_init=10).fit_predict(eigvecs[:, :K])


def build_area_graph(labels, net):
    K = int(labels.max()) + 1
    edges = set()
    for line in net.line.itertuples():
        a1, a2 = labels[line.from_bus], labels[line.to_bus]
        if a1 != a2:
            edges.add((min(a1, a2), max(a1, a2)))
    for trafo in net.trafo.itertuples():
        a1, a2 = labels[trafo.hv_bus], labels[trafo.lv_bus]
        if a1 != a2:
            edges.add((min(a1, a2), max(a1, a2)))
    edges = list(edges)
    adj = [[] for _ in range(K)]
    for i, j in edges:
        adj[i].append(j); adj[j].append(i)
    return adj, edges


def build_area_features(X, labels, n_bus, net):
    K = int(labels.max()) + 1
    n_samples = X.shape[0]
    feats = np.zeros((n_samples, K, 6))
    gen_area = np.array([labels[b] for b in net.gen.bus.values])
    for k in range(K):
        bm = (labels == k)
        feats[:, k, 0] = X[:, :n_bus][:, bm].sum(axis=1)
        feats[:, k, 1] = X[:, n_bus:2*n_bus][:, bm].sum(axis=1)
        feats[:, k, 2] = X[:, 2*n_bus:][:, bm].sum(axis=1)
        gm = (gen_area == k)
        if gm.any():
            feats[:, k, 3] = net.gen.p_mw.values[gm].mean()
            feats[:, k, 4] = net.gen.max_p_mw.values[gm].mean()
        feats[:, k, 5] = bm.sum()
    return feats


# ----------------------------------------------------------------------
# 4.  Models
# ----------------------------------------------------------------------
class GlobalGNN(nn.Module):
    def __init__(self, in_dim, hidden):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, hidden)

    def forward(self, x, adj):
        h = F.relu(self.lin1(x))
        h_new = h.clone()
        for i in range(len(adj)):
            if adj[i]:
                neigh = torch.stack([h[:, j, :] for j in adj[i]], dim=1)
                h_new[:, i, :] = h[:, i, :] + neigh.mean(dim=1)
        return F.relu(self.lin2(h_new))


class LocalMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        return self.net(x)


class HierarchicalModel(nn.Module):
    def __init__(self, n_bus, n_gen, K, area_adj, area_feat_dim,
                 bus_idx_k, gen_idx_k, hidden=32):
        super().__init__()
        self.n_bus, self.n_gen, self.K = n_bus, n_gen, K
        self.area_adj = area_adj
        self.global_net = GlobalGNN(area_feat_dim, hidden)
        for k in range(K):
            self.register_buffer(f"bus_idx_{k}", torch.tensor(bus_idx_k[k], dtype=torch.long))
            self.register_buffer(f"gen_idx_{k}", torch.tensor(gen_idx_k[k], dtype=torch.long))
        self.local_nets = nn.ModuleList()
        for k in range(K):
            nb_k, ng_k = len(bus_idx_k[k]), len(gen_idx_k[k])
            self.local_nets.append(
                LocalMLP(hidden + 3 * nb_k, 2 * nb_k + 2 * ng_k,
                         hidden=CFG["hidden_local"]))

    def forward(self, area_feat, local_list):
        B = area_feat.shape[0]
        emb = self.global_net(area_feat, self.area_adj)
        out = torch.zeros(B, 2 * self.n_gen + 2 * self.n_bus, device=area_feat.device)
        for k in range(self.K):
            inp = torch.cat([emb[:, k, :], local_list[k]], dim=1)
            lo  = self.local_nets[k](inp)
            bi  = getattr(self, f"bus_idx_{k}")
            gi  = getattr(self, f"gen_idx_{k}")
            nb_k, ng_k = len(bi), len(gi)
            if ng_k > 0:
                out = out.index_copy(1, gi,              lo[:, :ng_k])
                out = out.index_copy(1, self.n_gen + gi, lo[:, ng_k:2*ng_k])
            if nb_k > 0:
                out = out.index_copy(1, 2 * self.n_gen + bi,
                                     lo[:, 2*ng_k:2*ng_k+nb_k])
                out = out.index_copy(1, 2 * self.n_gen + self.n_bus + bi,
                                     lo[:, 2*ng_k+nb_k:])
        return out


class MonolithicMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        return self.net(x)


class MonolithicPIGNN(nn.Module):
    def __init__(self, in_dim, n_bus, n_gen, gen_bus, hidden=128):
        super().__init__()
        self.n_bus, self.n_gen = n_bus, n_gen
        self.register_buffer("gen_bus", torch.tensor(gen_bus, dtype=torch.long))
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, hidden)
        self.bus_head = nn.Linear(hidden, 2)
        self.gen_head = nn.Linear(hidden, 2)

    def forward(self, x, adj):
        h = F.relu(self.lin1(x))
        h_new = h.clone()
        for i in range(len(adj)):
            if adj[i]:
                neigh = torch.stack([h[:, j, :] for j in adj[i]], dim=1)
                h_new[:, i, :] = h[:, i, :] + neigh.mean(dim=1)
        h = F.relu(self.lin2(h_new))
        bus_out = self.bus_head(h)
        gen_out = self.gen_head(h[:, self.gen_bus, :])
        return torch.cat([
            gen_out[..., 0], gen_out[..., 1],
            bus_out[..., 0], bus_out[..., 1],
        ], dim=1)


class UncoordinatedDecoupled(nn.Module):
    def __init__(self, n_bus, n_gen, K, bus_idx_k, gen_idx_k):
        super().__init__()
        self.n_bus, self.n_gen, self.K = n_bus, n_gen, K
        for k in range(K):
            self.register_buffer(f"bus_idx_{k}", torch.tensor(bus_idx_k[k], dtype=torch.long))
            self.register_buffer(f"gen_idx_{k}", torch.tensor(gen_idx_k[k], dtype=torch.long))
        self.local_nets = nn.ModuleList()
        for k in range(K):
            nb_k, ng_k = len(bus_idx_k[k]), len(gen_idx_k[k])
            self.local_nets.append(LocalMLP(3 * nb_k, 2 * nb_k + 2 * ng_k,
                                            hidden=CFG["hidden_local"]))

    def forward(self, local_list):
        B = local_list[0].shape[0]
        out = torch.zeros(B, 2 * self.n_gen + 2 * self.n_bus, device=local_list[0].device)
        for k in range(self.K):
            lo = self.local_nets[k](local_list[k])
            bi = getattr(self, f"bus_idx_{k}")
            gi = getattr(self, f"gen_idx_{k}")
            nb_k, ng_k = len(bi), len(gi)
            if ng_k > 0:
                out = out.index_copy(1, gi,              lo[:, :ng_k])
                out = out.index_copy(1, self.n_gen + gi, lo[:, ng_k:2*ng_k])
            if nb_k > 0:
                out = out.index_copy(1, 2 * self.n_gen + bi,
                                     lo[:, 2*ng_k:2*ng_k+nb_k])
                out = out.index_copy(1, 2 * self.n_gen + self.n_bus + bi,
                                     lo[:, 2*ng_k+nb_k:])
        return out


# ----------------------------------------------------------------------
# 5.  Split + training
# ----------------------------------------------------------------------
def split_indices(n, train_ratio=0.8, val_ratio=0.1, seed=123):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(train_ratio * n); n_va = int(val_ratio * n)
    return idx[:n_tr], idx[n_tr:n_tr+n_va], idx[n_tr+n_va:]


def _fit_loop(model, n, get_batch_inputs, forward_batch, train_Y, val_inputs, val_Y,
              epochs, lr, batch, model_name):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=CFG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-6
    )

    best_val = float("inf")
    best_state = None
    wait = 0
    history = []

    device = val_Y.device
    for ep in range(1, epochs + 1):
        model.train()
        permutation = torch.randperm(n, device=device)
        batch_losses = []

        for offset in range(0, n, batch):
            idx = permutation[offset:offset + batch]
            inputs = get_batch_inputs(idx)
            pred = forward_batch(model, inputs)

            if not torch.isfinite(pred).all():
                raise RuntimeError(
                    f"{model_name}: NaN/Inf prediction at epoch {ep}"
                )

            loss = F.mse_loss(pred, train_Y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"{model_name}: NaN/Inf loss at epoch {ep}"
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            val_pred = forward_batch(model, val_inputs)
            val_loss = float(F.mse_loss(val_pred, val_Y).cpu())

        train_loss = float(np.mean(batch_losses))
        scheduler.step(val_loss)
        history.append((ep, val_loss))

        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_state = {
                k: v.detach().clone() for k, v in model.state_dict().items()
            }
            wait = 0
        else:
            wait += 1

        if ep == 1 or ep % CFG["log_every"] == 0:
            print(
                f"   {model_name:22s} epoch {ep:3d} | "
                f"train MSE={train_loss:.6f} | "
                f"val MSE={val_loss:.6f} | best={best_val:.6f}"
            )

        if wait >= CFG["early_stop_patience"]:
            if CFG["verbose"]:
                print(
                    f"   {model_name}: early stop at epoch {ep}; "
                    f"best validation MSE={best_val:.6f}"
                )
            break

    if best_state is None:
        raise RuntimeError(f"{model_name}: no best checkpoint was saved.")
    model.load_state_dict(best_state)
    return model, history


def train_hier_or_uncoord(model, area_feat, local_list, Y,
                          val_area, val_locals, val_Y,
                          is_hier=True, epochs=30, lr=5e-4, batch=64):
    def get_batch(idx):
        return (
            (area_feat[idx], [x[idx] for x in local_list])
            if is_hier else [x[idx] for x in local_list]
        )

    def forward(m, inputs):
        return (
            m(inputs[0], inputs[1])
            if is_hier else m(inputs)
        )

    val_inputs = (
        (val_area, val_locals)
        if is_hier else val_locals
    )

    return _fit_loop(
        model, Y.shape[0], get_batch, forward, Y, val_inputs, val_Y,
        epochs, lr, batch,
        "Hierarchical" if is_hier else "Uncoordinated"
    )


def train_simple(model, X, Y, Xval, Yval, adj=None,
                 epochs=30, lr=5e-4, batch=64):
    def get_batch(idx):
        return X[idx]

    def forward(m, inputs):
        return m(inputs, adj) if adj is not None else m(inputs)

    return _fit_loop(
        model, Y.shape[0], get_batch, forward, Y, Xval, Yval,
        epochs, lr, batch,
        "PI-GNN" if adj is not None else "MLP"
    )


# ----------------------------------------------------------------------
# 6.  Full metric computation  (all 12 tables derive from this)
# ----------------------------------------------------------------------
def compute_all_metrics(pred_Y_norm, true_Y_norm, X_raw, y_scaler, Ybus, branches,
                        net, baseMVA, n_bus, n_gen, gen_bus, slack, labels, K,
                        train_time_s, inference_s, n_params_val, peak_mem_GB, history):
    pred_Y = y_scaler.inverse_transform(pred_Y_norm)
    true_Y = y_scaler.inverse_transform(true_Y_norm)

    Pg_p, Qg_p = pred_Y[:, :n_gen], pred_Y[:, n_gen:2*n_gen]
    Vm_p = pred_Y[:, 2*n_gen:2*n_gen+n_bus]
    th_p = pred_Y[:, 2*n_gen+n_bus:]
    Vc_p = Vm_p * np.exp(1j * th_p)

    Pg_t, Qg_t = true_Y[:, :n_gen], true_Y[:, n_gen:2*n_gen]
    Vm_t = true_Y[:, 2*n_gen:2*n_gen+n_bus]
    th_t = true_Y[:, 2*n_gen+n_bus:]
    Vc_t = Vm_t * np.exp(1j * th_t)

    Pd    = X_raw[:, :n_bus]
    Qd    = X_raw[:, n_bus:2*n_bus]
    Pres  = X_raw[:, 2*n_bus:3*n_bus]
    B = pred_Y.shape[0]

    # --- accuracy (MAE + RMSE) ---
    acc = {}
    for nm, p, t in [("Pg", Pg_p, Pg_t), ("Qg", Qg_p, Qg_t),
                     ("V", Vm_p, Vm_t), ("theta", th_p, th_t)]:
        acc[f"mae_{nm}"]  = float(np.mean(np.abs(p - t)))
        acc[f"rmse_{nm}"] = float(np.sqrt(np.mean((p - t) ** 2)))

    # --- power-flow residual ---
    YV = Vc_p @ Ybus.T
    S_calc = Vc_p * np.conj(YV)
    S_spec = np.zeros_like(S_calc)
    for i, b in enumerate(gen_bus):
        S_spec[:, b] += (Pg_p[:, i] + 1j * Qg_p[:, i]) / baseMVA
    S_spec -= (Pd + 1j * Qd) / baseMVA
    S_spec += Pres / baseMVA
    res_abs = np.abs(S_calc - S_spec)
    eps_pf_sample  = res_abs.mean(1)
    max_res_sample = res_abs.max(1)

    # --- constraint violations ---
    gp_lo, gp_hi = net.gen.min_p_mw.values, net.gen.max_p_mw.values
    gq_lo, gq_hi = net.gen.min_q_mvar.values, net.gen.max_q_mvar.values
    viol_p = ((Pg_p < gp_lo - 1e-3) | (Pg_p > gp_hi + 1e-3)).any(1).mean()
    viol_q = ((Qg_p < gq_lo - 1e-3) | (Qg_p > gq_hi + 1e-3)).any(1).mean()
    viol_v = ((Vm_p < 0.95) | (Vm_p > 1.05)).any(1).mean()
    viol_t = np.zeros(B, dtype=bool)
    for br in branches:
        i, j = br["i"], br["j"]
        y_ff = br["y_ser"] + 1j * br["b_sh"] / 2; y_ft = -br["y_ser"]
        Sf = Vc_p[:, i] * np.conj(y_ff * Vc_p[:, i] + y_ft * Vc_p[:, j])
        viol_t |= (np.abs(Sf) > br["S_rated"] + 1e-3)

    # --- inter-area consistency ---
    gen_area = np.array([labels[b] for b in gen_bus])
    P_G_area = np.zeros((B, K)); P_D_area = np.zeros((B, K))
    for i, a in enumerate(gen_area):
        P_G_area[:, a] += Pg_p[:, i]
    for b in range(n_bus):
        P_D_area[:, labels[b]] += Pd[:, b]

    P_tie_pred = np.zeros((B, K)); P_tie_true = np.zeros((B, K))
    for br in branches:
        i, j = br["i"], br["j"]
        ai, aj = labels[i], labels[j]
        if ai == aj:
            continue
        y_ff = br["y_ser"] + 1j * br["b_sh"] / 2; y_ft = -br["y_ser"]
        Sf_p = Vc_p[:, i] * np.conj(y_ff * Vc_p[:, i] + y_ft * Vc_p[:, j])
        P_tie_pred[:, ai] += Sf_p.real * baseMVA
        P_tie_pred[:, aj] += -Sf_p.real * baseMVA
        Sf_t = Vc_t[:, i] * np.conj(y_ff * Vc_t[:, i] + y_ft * Vc_t[:, j])
        P_tie_true[:, ai] += Sf_t.real * baseMVA
        P_tie_true[:, aj] += -Sf_t.real * baseMVA

    eps_area = float(np.abs(P_G_area - P_D_area - P_tie_pred).mean())
    eps_tie  = float(np.abs(P_tie_pred - P_tie_true).mean())

    # --- economic fidelity ---
    c2, c1, c0 = net.gen.c2.values, net.gen.c1.values, net.gen.c0.values
    C_p = (c2 * Pg_p**2 + c1 * Pg_p + c0).sum(1)
    C_t = (c2 * Pg_t**2 + c1 * Pg_t + c0).sum(1)
    obj_gap = float((C_p - C_t).mean())
    rel_gap = float(100.0 * ((C_p - C_t) / np.maximum(np.abs(C_t), 1e-6)).mean())

    return {
        **acc,
        "eps_pf": float(eps_pf_sample.mean()),
        "eps_pf_med": float(np.median(eps_pf_sample)),
        "max_res": float(max_res_sample.mean()),
        "max_res_med": float(np.median(max_res_sample)),
        "viol_gen_p": float(viol_p),
        "viol_gen_q": float(viol_q),
        "viol_v": float(viol_v),
        "viol_thermal": float(viol_t.mean()),
        "feasibility_rate": float((max_res_sample < 1e-3).mean()),
        "eps_area": eps_area,
        "eps_tie": eps_tie,
        "obj_gap": obj_gap,
        "rel_gap_pct": rel_gap,
        "train_time_s": train_time_s,
        "inference_ms": inference_s * 1000,
        "n_params": n_params_val,
        "peak_mem_GB": peak_mem_GB,
        "eps_pf_sample": eps_pf_sample,
        "max_res_sample": max_res_sample,
        "history": history,
        "Pg_p": Pg_p, "Qg_p": Qg_p, "Vm_p": Vm_p, "th_p": th_p,
        "Pg_t": Pg_t, "Qg_t": Qg_t, "Vm_t": Vm_t, "th_t": th_t,
        "pred_Y": pred_Y,
    }


# ----------------------------------------------------------------------
# 7.  Post-projection AC-PF check
# ----------------------------------------------------------------------
def post_project_pandapower(net, pred_Y_raw, X_raw, n_bus, n_gen, gen_bus):
    B = pred_Y_raw.shape[0]
    feasible = np.zeros(B, dtype=bool)
    vmin = 1.0 - CFG["pp_voltage_tol"]; vmax = 1.0 + CFG["pp_voltage_tol"]
    for s in range(B):
        pg    = pred_Y_raw[s, :n_gen]
        vm    = pred_Y_raw[s, 2*n_gen:2*n_gen+n_bus]
        p_d   = X_raw[s, :n_bus]
        q_d   = X_raw[s, n_bus:2*n_bus]
        p_res = X_raw[s, 2*n_bus:3*n_bus]
        net_s = copy.deepcopy(net)
        for li, b in enumerate(net_s.load.bus.values):
            net_s.load.at[net_s.load.index[li], "p_mw"]   = float(p_d[b])
            net_s.load.at[net_s.load.index[li], "q_mvar"] = float(q_d[b])
        for b in range(n_bus):
            if p_res[b] > 1e-6:
                pp.create_sgen(net_s, b, p_mw=float(p_res[b]), q_mvar=0.0)
        for gi, b in enumerate(gen_bus):
            net_s.gen.at[net_s.gen.index[gi], "p_mw"]  = float(pg[gi])
            net_s.gen.at[net_s.gen.index[gi], "vm_pu"] = float(vm[b])
        try:
            pp.runpp(net_s, init="flat", max_iteration=CFG["pp_pf_max_iter"], verbose=False)
            if net_s.converged:
                vv = net_s.res_bus.vm_pu.values
                if (vv >= vmin).all() and (vv <= vmax).all():
                    feasible[s] = True
        except Exception:
            pass
    return feasible


# ----------------------------------------------------------------------
# 8.  Main
# ----------------------------------------------------------------------
def main():
    seed_everything(CFG["seed_train"])
    t_start = time.time()

    print("Building network ...")
    net = build_network()
    n_bus, n_gen = len(net.bus), len(net.gen)
    baseMVA = net.sn_mva
    print(f"   buses={n_bus}  gens={n_gen}")

    print("Generating synthetic operating conditions ...")
    X, Y, n_bus, n_gen, gen_bus, slack = generate_synthetic_data(
        net, n_samples=CFG["n_samples"], seed=CFG["seed_data"])

    # Split before fitting scalers to prevent train/validation/test leakage.
    tr, va, te = split_indices(len(X), CFG["split"][0], CFG["split"][1],
                               CFG["seed_split"])
    x_scaler = StandardScaler().fit(X[tr])
    y_scaler = StandardScaler().fit(Y[tr])
    Xn = x_scaler.transform(X).astype(np.float32)
    Yn = y_scaler.transform(Y).astype(np.float32)
    print(f"   split: train={len(tr)}  val={len(va)}  test={len(te)}")

    print("Spectral partitioning ...")
    labels = spectral_partition(net, K=CFG["n_areas"], seed=CFG["seed_data"])
    K = int(labels.max()) + 1
    bus_idx_k = [np.where(labels == k)[0] for k in range(K)]
    gen_area  = np.array([labels[b] for b in net.gen.bus.values])
    gen_idx_k = [np.where(gen_area == k)[0] for k in range(K)]
    area_adj, area_edges = build_area_graph(labels, net)
    print(f"   areas: {[len(b) for b in bus_idx_k]}  gens/area: {[len(g) for g in gen_idx_k]}")

    Ybus     = build_ybus_manual(net)
    branches = build_branches(net)
    n_tie    = sum(1 for br in branches if labels[br["i"]] != labels[br["j"]])

    area_raw = build_area_features(X, labels, n_bus, net)
    area_sc = StandardScaler().fit(
        area_raw[tr].reshape(-1, area_raw.shape[-1])
    )
    area_norm = area_sc.transform(
        area_raw.reshape(-1, area_raw.shape[-1])
    ).reshape(area_raw.shape).astype(np.float32)
    area_t    = torch.tensor(area_norm, device=DEVICE)

    def make_local(Xr):
        outs = []
        for k in range(K):
            bi = bus_idx_k[k]
            outs.append(np.hstack([Xr[:, :n_bus][:, bi],
                                   Xr[:, n_bus:2*n_bus][:, bi],
                                   Xr[:, 2*n_bus:][:, bi]]))
        return [torch.tensor(a, device=DEVICE) for a in outs]

    loc_tr = make_local(Xn[tr])
    loc_va = make_local(Xn[va])
    loc_te = make_local(Xn[te])

    Ytr = torch.tensor(Yn[tr], device=DEVICE)
    Yva = torch.tensor(Yn[va], device=DEVICE)
    Yte = torch.tensor(Yn[te], device=DEVICE)
    area_tr, area_va, area_te = area_t[tr], area_t[va], area_t[te]

    Xtr_flat = torch.tensor(Xn[tr], device=DEVICE)
    Xva_flat = torch.tensor(Xn[va], device=DEVICE)
    Xte_flat = torch.tensor(Xn[te], device=DEVICE)
    Xtr_bus  = Xtr_flat.reshape(-1, 3, n_bus).transpose(1, 2)
    Xva_bus  = Xva_flat.reshape(-1, 3, n_bus).transpose(1, 2)
    Xte_bus  = Xte_flat.reshape(-1, 3, n_bus).transpose(1, 2)

    bus_adj = [[] for _ in range(n_bus)]
    for line in net.line.itertuples():
        bus_adj[line.from_bus].append(line.to_bus)
        bus_adj[line.to_bus].append(line.from_bus)
    for trafo in net.trafo.itertuples():
        bus_adj[trafo.hv_bus].append(trafo.lv_bus)
        bus_adj[trafo.lv_bus].append(trafo.hv_bus)

    # =================================================================
    # Train all four methods
    # =================================================================
    model_meta = {}
    preds = {}

    # --- Hierarchical ---
    print("\nTraining Proposed Hierarchical Model ...")
    hier = HierarchicalModel(n_bus, n_gen, K, area_adj, 6,
                             bus_idx_k, gen_idx_k,
                             hidden=CFG["hidden_area"]).to(DEVICE)
    reset_mem(); t0 = time.time()
    hier, hier_hist = train_hier_or_uncoord(
        hier, area_tr, loc_tr, Ytr, area_va, loc_va, Yva,
        is_hier=True, epochs=CFG["epochs"], lr=CFG["lr"], batch=CFG["batch"])
    t_tr = time.time() - t0; mem = peak_mem()
    with torch.no_grad():
        t0 = time.time(); ph = hier(area_te, loc_te).cpu().numpy()
        t_inf = (time.time() - t0) / len(te)
    model_meta["Hierarchical"] = dict(
        t_tr=t_tr, t_inf=t_inf, params=n_params(hier), mem=mem, history=hier_hist,
        params_breakdown={
            "Global GNN": sum(p.numel() for p in hier.global_net.parameters()),
            "Local MLPs": sum(p.numel() for p in hier.local_nets.parameters()),
        })
    preds["Hierarchical"] = ph

    # --- Monolithic MLP ---
    print("\nTraining Monolithic MLP ...")
    mlp = MonolithicMLP(3*n_bus, 2*n_gen+2*n_bus, hidden=CFG["hidden_mlp"]).to(DEVICE)
    reset_mem(); t0 = time.time()
    mlp, mlp_hist = train_simple(mlp, Xtr_flat, Ytr, Xva_flat, Yva, adj=None,
                                  epochs=CFG["epochs"], lr=CFG["lr"], batch=CFG["batch"])
    t_tr = time.time() - t0; mem = peak_mem()
    with torch.no_grad():
        t0 = time.time(); pm = mlp(Xte_flat).cpu().numpy()
        t_inf = (time.time() - t0) / len(te)
    model_meta["MLP"] = dict(t_tr=t_tr, t_inf=t_inf, params=n_params(mlp),
                             mem=mem, history=mlp_hist,
                             params_breakdown={"Monolithic MLP": n_params(mlp)})
    preds["MLP"] = pm

    # --- PI-GNN ---
    print("\nTraining Monolithic PI-GNN ...")
    pignn = MonolithicPIGNN(3, n_bus, n_gen, gen_bus,
                            hidden=CFG["hidden_pignn"]).to(DEVICE)
    reset_mem(); t0 = time.time()
    pignn, pg_hist = train_simple(pignn, Xtr_bus, Ytr, Xva_bus, Yva, adj=bus_adj,
                                   epochs=CFG["epochs"], lr=CFG["lr"], batch=CFG["batch"])
    t_tr = time.time() - t0; mem = peak_mem()
    with torch.no_grad():
        t0 = time.time(); pg_pred = pignn(Xte_bus, bus_adj).cpu().numpy()
        t_inf = (time.time() - t0) / len(te)
    model_meta["PI-GNN"] = dict(t_tr=t_tr, t_inf=t_inf, params=n_params(pignn),
                                mem=mem, history=pg_hist,
                                params_breakdown={"GNN": n_params(pignn)})
    preds["PI-GNN"] = pg_pred

    # --- Uncoordinated ---
    print("\nTraining Uncoordinated Decoupled Model ...")
    unco = UncoordinatedDecoupled(n_bus, n_gen, K,
                                  bus_idx_k, gen_idx_k).to(DEVICE)
    reset_mem(); t0 = time.time()
    unco, unco_hist = train_hier_or_uncoord(
        unco, area_tr, loc_tr, Ytr, area_va, loc_va, Yva,
        is_hier=False, epochs=CFG["epochs"], lr=CFG["lr"], batch=CFG["batch"])
    t_tr = time.time() - t0; mem = peak_mem()
    with torch.no_grad():
        t0 = time.time(); pu = unco(loc_te).cpu().numpy()
        t_inf = (time.time() - t0) / len(te)
    model_meta["Uncoordinated"] = dict(t_tr=t_tr, t_inf=t_inf, params=n_params(unco),
                                       mem=mem, history=unco_hist,
                                       params_breakdown={"Local MLPs": n_params(unco)})
    preds["Uncoordinated"] = pu

    # =================================================================
    # Compute metrics
    # =================================================================
    print("\nComputing metrics on held-out test set ...")
    method_names = {"MLP": "Monolithic MLP", "PI-GNN": "Monolithic PI-GNN",
                    "Uncoordinated": "Uncoordinated Decoupled",
                    "Hierarchical": "Proposed Hierarchical"}
    metrics = {}
    for key, pretty in method_names.items():
        metrics[pretty] = compute_all_metrics(
            preds[key], Yn[te], X[te], y_scaler, Ybus, branches, net, baseMVA,
            n_bus, n_gen, gen_bus, slack, labels, K,
            model_meta[key]["t_tr"], model_meta[key]["t_inf"],
            model_meta[key]["params"], model_meta[key]["mem"],
            model_meta[key]["history"])

    order = ["Monolithic MLP", "Monolithic PI-GNN",
             "Uncoordinated Decoupled", "Proposed Hierarchical"]

    def hdr(t, w=110):
        print("\n" + "=" * w + "\n" + t + "\n" + "=" * w)

    # ------------------------------------------------------------------
    # TABLE 1: Partition statistics
    # ------------------------------------------------------------------
    hdr("TABLE 1: Partition statistics")
    save_df(pd.DataFrame([{
        "Network": CFG["network"], "N_b": n_bus, "K*": K,
        "Avg buses/area": f"{n_bus/K:.1f}",
        "Buses/area": str([len(b) for b in bus_idx_k]),
        "Gens/area": str([len(g) for g in gen_idx_k]),
        "Tie-branches": n_tie, "Area edges": len(area_edges)}]),
        "t01_partition.csv")

    # ------------------------------------------------------------------
    # TABLE 2: Prediction accuracy (MAE + RMSE)
    # ------------------------------------------------------------------
    hdr("TABLE 2: Prediction accuracy (MAE + RMSE)")
    rows = []
    for nm in order:
        m = metrics[nm]
        rows.append({"Method": nm,
                     "MAE Pg": f"{m['mae_Pg']:8.3f}", "MAE Qg": f"{m['mae_Qg']:8.3f}",
                     "MAE |V|": f"{m['mae_V']:.5f}", "MAE θ": f"{m['mae_theta']:.5f}",
                     "RMSE Pg": f"{m['rmse_Pg']:8.3f}", "RMSE Qg": f"{m['rmse_Qg']:8.3f}",
                     "RMSE |V|": f"{m['rmse_V']:.5f}", "RMSE θ": f"{m['rmse_theta']:.5f}"})
    save_df(pd.DataFrame(rows), "t02_accuracy.csv")

    # ------------------------------------------------------------------
    # TABLE 3: Physical feasibility
    # ------------------------------------------------------------------
    hdr("TABLE 3: Physical feasibility")
    rows = []
    for nm in order:
        m = metrics[nm]
        rows.append({"Method": nm,
                     "ε_pf": f"{m['eps_pf']:.2e}",
                     "med ε_pf": f"{m['eps_pf_med']:.2e}",
                     "max res": f"{m['max_res']:.2e}",
                     "Viol Pg %": f"{100*m['viol_gen_p']:6.2f}",
                     "Viol Qg %": f"{100*m['viol_gen_q']:6.2f}",
                     "Viol |V| %": f"{100*m['viol_v']:6.2f}",
                     "Viol flow %": f"{100*m['viol_thermal']:6.2f}",
                     "Feas<1e-3 %": f"{100*m['feasibility_rate']:6.2f}"})
    save_df(pd.DataFrame(rows), "t03_feasibility.csv")

    # ------------------------------------------------------------------
    # TABLE 4: Feasibility margins (% samples with residual < τ)
    # ------------------------------------------------------------------
    hdr("TABLE 4: Feasibility margins — % of samples with residual < τ")
    rows = []
    for nm in order:
        m = metrics[nm]; eps = m["eps_pf_sample"]; mx = m["max_res_sample"]
        row = {"Method": nm}
        for tau in CFG["taus"]:
            row[f"mean<{tau:.0e}"] = f"{100*(eps < tau).mean():6.2f}%"
        for tau in CFG["taus"]:
            row[f"max<{tau:.0e}"] = f"{100*(mx  < tau).mean():6.2f}%"
        rows.append(row)
    save_df(pd.DataFrame(rows), "t04_margins.csv")

    # ------------------------------------------------------------------
    # TABLE 5: Inter-area consistency
    # ------------------------------------------------------------------
    hdr("TABLE 5: Inter-area consistency")
    save_df(pd.DataFrame([{
        "Method": nm,
        "ε_tie (MW)": f"{metrics[nm]['eps_tie']:8.3f}",
        "ε_area (MW)": f"{metrics[nm]['eps_area']:8.3f}"} for nm in order]),
        "t05_inter_area.csv")

    # ------------------------------------------------------------------
    # TABLE 6: Economic fidelity
    # ------------------------------------------------------------------
    hdr("TABLE 6: Synthetic generation-cost deviation (not OPF optimality)")
    save_df(pd.DataFrame([{
        "Method": nm,
        "Cost deviation ($/h)": f"{metrics[nm]['obj_gap']:10.3f}",
        "Cost deviation (%)": f"{metrics[nm]['rel_gap_pct']:8.3f}"} for nm in order]),
        "t06_economics.csv")

    # ------------------------------------------------------------------
    # TABLE 7: Computational cost
    # ------------------------------------------------------------------
    hdr("TABLE 7: Computational cost")
    save_df(pd.DataFrame([{
        "Method": nm,
        "# params": f"{metrics[nm]['n_params']:>10,}",
        "Train (s)": f"{metrics[nm]['train_time_s']:8.2f}",
        "Inf (ms)": f"{metrics[nm]['inference_ms']:8.4f}",
        "Mem (GB)": f"{metrics[nm]['peak_mem_GB']:6.3f}"} for nm in order]),
        "t07_cost.csv")

    # ------------------------------------------------------------------
    # TABLE 8: Combined summary
    # ------------------------------------------------------------------
    hdr("TABLE 8: Combined summary")
    save_df(pd.DataFrame([{
        "Method": nm,
        "MAE Pg": f"{metrics[nm]['mae_Pg']:7.2f}",
        "MAE Qg": f"{metrics[nm]['mae_Qg']:7.2f}",
        "MAE |V|": f"{metrics[nm]['mae_V']:.4f}",
        "MAE θ": f"{metrics[nm]['mae_theta']:.4f}",
        "ε_pf": f"{metrics[nm]['eps_pf']:.1e}",
        "ε_tie": f"{metrics[nm]['eps_tie']:6.2f}",
        "Feas<1e-3 %": f"{100*metrics[nm]['feasibility_rate']:5.1f}",
        "Cost dev.": f"{metrics[nm]['obj_gap']:8.2f}",
        "Params": f"{metrics[nm]['n_params']:>8,}",
        "Inf ms": f"{metrics[nm]['inference_ms']:.3f}"} for nm in order]),
        "t08_summary.csv")

    # ------------------------------------------------------------------
    # TABLE 9 (NEW): Per-area prediction accuracy
    # ------------------------------------------------------------------
    hdr("TABLE 9: Per-area prediction accuracy")
    rows = []
    for nm in order:
        m = metrics[nm]
        for k in range(K):
            bi = bus_idx_k[k]; gi = gen_idx_k[k]
            row = {"Method": nm, "Area": k, "N_bus": len(bi), "N_gen": len(gi)}
            if len(gi) > 0:
                row["MAE Pg"] = f"{np.mean(np.abs(m['Pg_p'][:, gi] - m['Pg_t'][:, gi])):8.3f}"
                row["MAE Qg"] = f"{np.mean(np.abs(m['Qg_p'][:, gi] - m['Qg_t'][:, gi])):8.3f}"
            else:
                row["MAE Pg"] = "  n/a  "
                row["MAE Qg"] = "  n/a  "
            row["MAE |V|"] = f"{np.mean(np.abs(m['Vm_p'][:, bi] - m['Vm_t'][:, bi])):.5f}"
            row["MAE θ"]   = f"{np.mean(np.abs(m['th_p'][:, bi]  - m['th_t'][:, bi])):.5f}"
            rows.append(row)
    save_df(pd.DataFrame(rows), "t09_per_area.csv")

    # ------------------------------------------------------------------
    # TABLE 10 (NEW): Training convergence
    # ------------------------------------------------------------------
    hdr("TABLE 10: Training convergence")
    rows = []
    for key, pretty in method_names.items():
        hist = model_meta[key]["history"]
        if hist:
            best_ep, best_loss = min(hist, key=lambda x: x[1])
            rows.append({"Method": pretty,
                         "Epochs run": len(hist),
                         "Best val MSE": f"{best_loss:.5f}",
                         "Best epoch": best_ep,
                         "Early stopped": "Yes" if len(hist) < CFG["epochs"] else "No"})
    save_df(pd.DataFrame(rows), "t10_convergence.csv")

    # ------------------------------------------------------------------
    # TABLE 11 (NEW): Parameter distribution
    # ------------------------------------------------------------------
    hdr("TABLE 11: Parameter distribution")
    rows = []
    for key, pretty in method_names.items():
        for comp, cnt in model_meta[key]["params_breakdown"].items():
            rows.append({"Method": pretty, "Component": comp,
                         "Parameters": f"{cnt:>10,}"})
    save_df(pd.DataFrame(rows), "t11_params.csv")

    # ------------------------------------------------------------------
    # TABLE 12 (NEW): Post-projection AC-PF feasibility
    # ------------------------------------------------------------------
    if CFG["post_projection"]:
        hdr("TABLE 12: Post-projection AC-PF feasibility")
        rows = []
        for nm in order:
            feas = post_project_pandapower(
                net, metrics[nm]["pred_Y"], X[te], n_bus, n_gen, gen_bus)
            rows.append({"Method": nm,
                         "Feasible %": f"{100*feas.mean():6.2f}",
                         "Infeasible": int((~feas).sum()),
                         "Total": len(feas)})
        save_df(pd.DataFrame(rows), "t12_post_proj.csv")

    total = time.time() - t_start
    print(f"\nTotal wall time: {total:.2f} s")
    print(f"All tables saved to ./{CFG['out_dir']}/")
    print("Done.")


if __name__ == "__main__":
    main()
