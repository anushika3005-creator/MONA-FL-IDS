# %% [markdown]
# # MONA: Monotone Alarm Aggregation for Byzantine-Robust Federated Intrusion Detection under Zero-Day Drift
#
# **Problem.** Byzantine-robust aggregation rules (Median, Trimmed Mean, Multi-Krum, Bulyan, FLTrust, Centered
# Clipping) keep what a majority of clients agree on. A new (zero-day) attack family is first seen by a few
# honest gateways, so these rules suppress or slow down learning it; relaxing them for "unusual" clients lets
# attackers in, because an attacker can always look unusual.
#
# **MONA (proposed): refute, don't confirm.** Two channels:
# 1. a *base model* trained with any robust aggregator (Centered Clipping by default);
# 2. an *alarm memory*. Each client clusters the malicious flows the base model misses and proposes prototypes
#    (centre, radius) in the input feature space, each cluster at a ladder of radii shrunk so that no flow of the
#    client's own benign traffic falls inside. The server adds them by
#    **union**: no majority has to confirm a new family. Every client reports the fraction of a fresh sample of
#    its **own benign traffic** that each prototype fires on. The server drops the `b` highest reports, averages
#    the rest, and keeps the largest rung whose estimate fits its owner's false-alarm budget `eps_tot / P`
#    (`b` = assumed number of Byzantine clients, as for Trimmed Mean and Multi-Krum). Prototypes are re-verified
#    every round and expire unless renewed.
# Detection score = max(base score, 1 if the flow lies inside any prototype).
#
# Properties: the score is never below the base model's (P1, monotone union); one honest client is enough to add
# a new family when at most `b` clients lie (P2, liars' reports are dropped); each owner adds at most `eps_tot / P`
# of measured false alarms, and under-reporting can shrink a measurement by at most the liars' share (P3); a
# family that poisoning makes the base model forget is covered again by honest clients' prototypes (P4).
#
# | Exp | What it measures |
# |---|---|
# | E3 | Zero-day plasticity under attack, leave-one-family-out (main result) |
# | E8 | MONA ablations |
# | E9 | New family at a single client |
# | E10 | Targeted family suppression (self-healing) |
# | E2 | Attacker fraction 10-40 % |
# | E11 | False-alarm budget vs measured false-alarm increase |
# | E7 | Hyperparameter sensitivity |
# | E4 | Non-IID clients |
# | E1 | Robustness without drift |
# | E5 | Leakage controls (IoT-23) |
# | E6 | Cost |
#
# Results are appended to `results.jsonl`; re-running skips finished runs, `results.jsonl` files of attached
# Kaggle inputs are merged in, and new runs stop at a time budget so the analysis always completes.
# Set the environment variable `MONA_SMOKE=1` to run the whole pipeline on synthetic data (testing only).

# %% [markdown]
# ## Setup
# All settings are in `CFG`. `RUN` switches experiments on or off; finished runs are skipped when the notebook is re-run.

# %%
# ==============================================================================
# Cell 1: Setup & configuration
# ==============================================================================
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import glob, json, math, time, hashlib, warnings, functools
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, log_loss, matthews_corrcoef)
import matplotlib
if os.environ.get("MONA_SMOKE") == "1":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SMOKE = os.environ.get("MONA_SMOKE", "0") == "1"
PROBE = os.environ.get("MONA_PROBE", "0") == "1"    # design check on held-out seeds (100-102), never reported
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

OUT_DIR = os.environ.get("MONA_OUT") or ("/kaggle/working/mona" if os.path.isdir("/kaggle/working") else "mona_out")
FIG_DIR = os.path.join(OUT_DIR, "figures")
TAB_DIR = os.path.join(OUT_DIR, "tables")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)
RESULTS = os.path.join(OUT_DIR, "results.jsonl")
T_START = time.time()
TIME_BUDGET_S = float(os.environ.get("MONA_TIME_BUDGET_H", "11.0")) * 3600    # Kaggle sessions end at 12 h

CFG = dict(
    n_total=100_000, n_clients=20, byz_frac=0.20, rounds=20, drift_rounds=30,
    local_epochs=1, batch=256, lr=3e-3,
    main_seeds=[42, 43], extra_seeds=[44], sweep_seeds=[42, 43, 44], probe_seeds=[100, 101, 102],
    n_zero_day=3, val_frac=0.10, test_frac=0.20, root_size=500,
    beta_cal=2.0, dedup=True, max_ben_ratio=1.0, fam_cap=60_000, ben_cap=200_000,
    ipm_eps=0.5, gauss_sigma=1.0, drift_client_frac=0.20, dirichlet_min=50, tsupp_boost=3.0,
    mona=dict(K=4, m_min=20, q_rad=0.90, ladder=(0.5, 0.75), r_mult=1.0, r_floor=1e-3, mine_cap=4000,
              tau_res=0.5,
              eps_tot=0.01, n_ben=2000, ttl=5, max_active=8,
              channel="refute", report="trim", trim_oracle=False, budget=True, reverify=True, expiry=True,
              space="input", base="cc", allergy_nv=0.05, local_safe=True),
)
# Turn experiments off here to split the sweep across Kaggle sessions (they run in this order).
RUN = dict(E3=True, E8=True, E9=True, E10=True, E2=True, E11=True, E7=True, E4=True, E1=True, E5=True, E6=True,
           E3x=True)

if PROBE:
    RUN = {k: False for k in RUN}
if SMOKE:
    CFG.update(n_total=6_000, n_clients=10, rounds=4, drift_rounds=6, main_seeds=[42], extra_seeds=[43],
               sweep_seeds=[42], probe_seeds=[100], n_zero_day=2, root_size=200, dirichlet_min=20,
               fam_cap=5_000, ben_cap=10_000)
    CFG["mona"].update(n_ben=200)

BASE_AGGS = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "fltrust", "cc"]
ALARM_MAIN = ["mona"]
BASE_ATTACKS = ["none", "ipm", "alie", "minmax", "label_flip"]
CHANNEL_ATTACKS = ["allergy", "veto", "combined"]
E1_ATTACKS = ["none", "sign_flip_w", "sign_flip", "gaussian", "label_flip", "alie", "ipm", "minmax"]


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


print(f"SMOKE={SMOKE} PROBE={PROBE} | device={DEVICE} | torch {torch.__version__} | out={OUT_DIR}")

# %% [markdown]
# ## Data
# Edge-IIoTset, CIC-IDS2017 and UNSW-NB15 (IoT-23 only for the leakage control). Identifier columns (IPs, ports,
# timestamps, sequence numbers) are dropped, duplicate rows are removed before splitting, and benign traffic is capped
# at half of each dataset. Splits: 72 % train, 8 % validation, 20 % test, stratified by attack family.

# %%
# ==============================================================================
# Cell 2: Data loading, de-duplication, splitting
# ==============================================================================
IOT_FEATURES = ["id.orig_p", "id.resp_p", "duration", "orig_bytes", "resp_bytes",
                "missed_bytes", "orig_pkts", "orig_ip_bytes", "resp_pkts", "resp_ip_bytes"]
CIC_DROP = {"flow id", "source ip", "src ip", "destination ip", "dst ip", "timestamp",
            "unnamed: 0", "simillarhttp", "inbound"}
LABEL_COLS = ["Label", "label", "Class", "class"]


def _synthetic_iot(n, seed=0):
    """Schema-compatible stand-in for 19kmunz/iot-23-preprocessed (SMOKE only)."""
    rng = np.random.default_rng(seed)
    groups = [("Benign", "tcp", "S0", .30), ("Benign", "udp", "SF", .04), ("Malicious", "tcp", "S0", .48),
              ("Malicious", "tcp", "OTH", .12), ("Malicious", "tcp", "REJ", .06)]
    parts = []
    for k, (lab, proto, cs, share) in enumerate(groups):
        m = int(n * share)
        mu = rng.normal(0, 1.0, size=10) + 0.6 * k
        X = rng.lognormal(mean=mu, sigma=0.8, size=(m, 10))
        d = pd.DataFrame(X, columns=IOT_FEATURES)
        d[["id.orig_p", "id.resp_p"]] = d[["id.orig_p", "id.resp_p"]].round().astype(np.int64)
        d["proto"], d["conn_state"], d["label"] = proto, cs, lab
        parts.append(d)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _write_synthetic_edge(root, n=30_000, seed=2):
    """Writes a CSV shaped like Edge-IIoTset DNN-EdgeIIoT-dataset.csv (SMOKE only)."""
    rng = np.random.default_rng(seed)
    path = os.path.join(root, "Edge-IIoTset dataset", "Selected dataset for ML and DL")
    os.makedirs(path, exist_ok=True)
    fams = {"Normal": .55, "DDoS_UDP": .12, "DDoS_ICMP": .1, "Password": .08, "SQL_injection": .06,
            "Vulnerability_scanner": .05, "Port_Scanning": .03, "MITM": .01}
    num_cols = ["tcp.len", "tcp.flags", "udp.time_delta", "dns.qry.type", "mqtt.len", "http.content_length",
                "tcp.connection.syn", "icmp.seq_le", "arp.opcode", "mbtcp.len"]
    parts = []
    for k, (fam, share) in enumerate(fams.items()):
        m = int(n * share)
        d = pd.DataFrame(np.abs(rng.normal(rng.normal(0, 1, len(num_cols)) * (1 + 0.5 * k), 1.0,
                                           (m, len(num_cols)))), columns=num_cols)
        d["frame.time"] = "2021 11:22:33"
        d["ip.src_host"], d["ip.dst_host"] = "192.168.0.1", "192.168.0.2"
        d["tcp.srcport"], d["tcp.dstport"] = rng.integers(1, 65535, m), rng.integers(1, 65535, m)
        d["tcp.payload"] = "abcdef"
        d["http.request.method"] = "GET"
        d["mixed.col"] = np.where(rng.random(m) < 0.5, "0.0", "0")
        d["Attack_label"] = int(fam != "Normal")
        d["Attack_type"] = fam
        parts.append(d)
    pd.concat(parts).sample(frac=1.0, random_state=seed).to_csv(os.path.join(path, "DNN-EdgeIIoT-dataset.csv"),
                                                                 index=False)


def _write_synthetic_cicids(root, n=30_000, seed=3):
    """Writes parquet files shaped like dhoogla/cicids2017 (SMOKE only)."""
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    fams = {"Benign": .55, "DoS Hulk": .12, "DDoS": .1, "PortScan": .06, "FTP-Patator": .06, "Bot": .05,
            "Web Attack � XSS": .04, "Infiltration": .02}
    cols = ["Protocol", "Flow Duration"] + [f"Feat {i}" for i in range(16)]
    for k, (fam, share) in enumerate(fams.items()):
        m = int(n * share)
        d = pd.DataFrame(rng.normal(rng.normal(0, 1, len(cols)) * (1 + 0.5 * k), 1.0, size=(m, len(cols))),
                         columns=cols)
        d["Flow Duration"] = d["Flow Duration"].abs() * 1e5
        d.loc[d.index[:3], "Feat 1"] = np.inf
        d["Label"] = fam
        d.to_parquet(os.path.join(root, f"part{k}-no-metadata.parquet"), index=False)


def _write_synthetic_unsw(root, n=30_000, seed=4):
    """Writes parquet files shaped like dhoogla/unswnb15 (SMOKE only)."""
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    fams = {"Normal": .40, "Generic": .20, "Exploits": .14, "Fuzzers": .10, "DoS": .06, "Reconnaissance": .05,
            "Backdoor": .05}
    num = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload", "sinpkt", "dinpkt", "smean",
           "dmean"]
    parts = []
    for k, (fam, share) in enumerate(fams.items()):
        m = int(n * share)
        d = pd.DataFrame(np.abs(rng.normal(rng.normal(0, 1, len(num)) * (1 + 0.5 * k), 1.0, (m, len(num)))),
                         columns=num)
        d["stcpb"], d["dtcpb"] = rng.integers(0, 2 ** 31, m), rng.integers(0, 2 ** 31, m)
        d["proto"] = rng.choice(["tcp", "udp"], m)
        d["service"] = rng.choice(["-", "http", "dns"], m)
        d["state"] = rng.choice(["FIN", "INT", "CON"], m)
        d["attack_cat"] = fam
        d["label"] = np.int8(fam != "Normal")
        parts.append(d)
    df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed)
    for c in ["proto", "service", "state", "attack_cat"]:
        df[c] = df[c].astype("category")
    cut = len(df) * 2 // 3
    df.iloc[:cut].to_parquet(os.path.join(root, "UNSW_NB15_training-set.parquet"), index=False)
    df.iloc[cut:].to_parquet(os.path.join(root, "UNSW_NB15_testing-set.parquet"), index=False)


def load_iot23_df():
    if SMOKE:
        return _synthetic_iot(40_000)
    from datasets import load_dataset
    return load_dataset("19kmunz/iot-23-preprocessed", split="train").to_pandas()


def iot23_arrays(df, drop_ports=False):
    lab = df["label"].astype(str)
    y = (~lab.str.lower().str.contains("benign")).astype(np.int64).values
    # IoT-23 (HF version) has no attack-family column: (proto, conn_state) of malicious flows is used as a
    # behavioural family proxy.
    fam = np.where(y == 1, "M_" + df["proto"].astype(str) + "_" + df["conn_state"].astype(str), "Benign")
    feats = [f for f in IOT_FEATURES if not (drop_ports and f.startswith("id."))]
    X = df[feats].apply(pd.to_numeric, errors="coerce").fillna(0.0).values.astype(np.float64)
    return X, y, fam.astype(object), feats


def _find_files(tag, env, slug):
    """Parquet/CSV files of a dataset: $env, attached Kaggle inputs whose path contains `tag`, or kagglehub."""
    roots = [os.environ[env]] if os.environ.get(env) else []
    roots += glob.glob(f"/kaggle/input/**/*{tag}*", recursive=True)
    files = []
    for r in roots:
        if os.path.isfile(r):
            files += [r] if r.endswith((".parquet", ".csv")) else []
            continue
        files += glob.glob(os.path.join(r, "**", "*.parquet"), recursive=True)
        files += glob.glob(os.path.join(r, "**", "*.csv"), recursive=True)
    if not files and not SMOKE:
        import kagglehub
        r = kagglehub.dataset_download(slug)
        files = glob.glob(os.path.join(r, "**", "*.parquet"), recursive=True) + \
            glob.glob(os.path.join(r, "**", "*.csv"), recursive=True)
    if not files:
        raise FileNotFoundError(f"{slug} not found: attach it on Kaggle or set {env}")
    return sorted(set(files))


def _read_table(f):
    d = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f, low_memory=False)
    d.columns = [str(c).strip() for c in d.columns]
    return d


def _cap_rows(fam, benign, cap_mal, cap_ben, seed):
    """Row indices keeping at most cap_mal rows per malicious family and cap_ben benign rows (bounds memory)."""
    rng = np.random.default_rng(seed)
    out = []
    for f_ in pd.unique(fam):
        idx = np.where(fam == f_)[0]
        cap = cap_ben if benign[idx[0]] else cap_mal
        out.append(np.sort(rng.choice(idx, cap, replace=False)) if len(idx) > cap else idx)
    return np.sort(np.concatenate(out))


def _numeric(df, drop):
    num = df.drop(columns=[c for c in df.columns if c in drop]).select_dtypes(include=[np.number]).astype(np.float64)
    num = num.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return num.loc[:, num.std(axis=0) > 0]


def load_cicids2017(seed=42):
    """CIC-IDS2017 (Sharafaldin et al., 2018), dhoogla 'no-metadata' parquet files (no IPs or timestamps)."""
    df = pd.concat([_read_table(f) for f in _find_files("cicids2017", "CICIDS_DIR", "dhoogla/cicids2017")],
                   ignore_index=True)
    lab_col = next((c for c in LABEL_COLS if c in df.columns), None)
    if lab_col is None:
        raise ValueError(f"No label column among {LABEL_COLS}; columns: {list(df.columns)[:25]}")
    fam_raw = df[lab_col].astype(str).str.strip().str.replace(r"[^\x20-\x7E]+", "-", regex=True)
    benign = fam_raw.str.lower().str.contains("benign").values
    fam = np.where(benign, "Benign", fam_raw.values).astype(object)
    keep = _cap_rows(fam, benign, CFG["fam_cap"], CFG["ben_cap"], seed)
    df, fam, benign = df.iloc[keep], fam[keep], benign[keep]
    drop = {c for c in df.columns if c.lower() in CIC_DROP or c in LABEL_COLS or "port" in c.lower()}
    num = _numeric(df, drop)
    return num.values, (~benign).astype(np.int64), fam, list(num.columns)


UNSW_DROP = {"id", "label", "attack_cat", "stcpb", "dtcpb"}   # stcpb/dtcpb: random TCP initial sequence numbers


def load_unswnb15():
    """UNSW-NB15 (Moustafa & Slay, 2015), dhoogla parquet of the official train/test sets (merged, re-split)."""
    df = pd.concat([_read_table(f) for f in _find_files("unswnb15", "UNSW_DIR", "dhoogla/unswnb15")],
                   ignore_index=True)
    fam_raw = df["attack_cat"].astype(str).str.strip()
    benign = fam_raw.str.lower().isin(["normal", "benign"]).values
    if "label" in df:
        agree = float(((pd.to_numeric(df["label"], errors="coerce").fillna(1).values == 0) == benign).mean())
        print(f"unswnb15: attack_cat / label agreement = {100 * agree:.2f} %")
    fam = np.where(benign, "Benign", fam_raw.values).astype(object)
    num = _numeric(df, {c for c in df.columns if c.lower() in UNSW_DROP})   # proto/service/state are categorical
    return num.values, (~benign).astype(np.int64), fam, list(num.columns)


# Edge-IIoTset (Ferrag et al., 2022). Dropped: the authors' own drop list (timestamps, IPs, ports, raw payloads,
# URIs) plus checksums, raw sequence/ack numbers and stream/transaction ids, which identify flows rather than
# describe behaviour. Text columns are not one-hot encoded; only numeric columns are kept.
EDGE_DROP = {"frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
             "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
             "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",
             "tcp.checksum", "icmp.checksum", "tcp.ack", "tcp.ack_raw", "tcp.seq", "udp.stream", "mbtcp.trans_id",
             "dns.qry.name", "mqtt.topic", "mqtt.protoname", "http.referer", "http.request.method",
             "http.request.version", "Attack_label"}


def _find_edge_file():
    roots = [os.environ["EDGE_DIR"]] if os.environ.get("EDGE_DIR") else []
    roots += glob.glob("/kaggle/input/**/*edgeiiotset*", recursive=True)
    for r in roots:
        hits = glob.glob(os.path.join(r, "**", "DNN-EdgeIIoT-dataset.csv"), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError("Edge-IIoTset not found: attach "
                            "mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot or set EDGE_DIR")


def load_edgeiiot():
    path = _find_edge_file()
    header = pd.read_csv(path, nrows=0).columns
    use = [c for c in header if c.strip() not in EDGE_DROP]
    df = pd.read_csv(path, usecols=use, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    fam_raw = df.pop("Attack_type").astype(str).str.strip()
    benign = fam_raw.str.lower().isin(["normal", "benign"]).values
    y = (~benign).astype(np.int64)
    fam = np.where(benign, "Benign", fam_raw.values).astype(object)
    cols = {}
    for c in df.columns:
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().mean() >= 0.95:                  # keep columns that are numeric for >= 95 % of rows
            cols[c] = v.fillna(0.0).astype(np.float64)
    num = pd.DataFrame(cols).replace([np.inf, -np.inf], 0.0)
    num = num.loc[:, num.std(axis=0) > 0]
    return num.values, y, fam, list(num.columns)


def signed_log(a):
    return np.sign(a) * np.log1p(np.abs(a))


def _strat(labels):
    """Stratification labels that sklearn accepts (every class needs >= 2 members)."""
    vc = pd.Series(labels).value_counts()
    return labels if vc.min() >= 2 else None


def prepare(X, y, fam, feats, name, dedup=True, n_total=None, max_mal_ratio=None, max_ben_ratio=None, seed=42):
    rng = np.random.default_rng(seed)
    info = dict(name=name, rows_raw=int(len(y)), n_features=len(feats))
    if dedup:
        key = pd.DataFrame(np.round(X, 9))
        key["__y"] = y
        keep = ~key.duplicated().values
        info["dup_rate_%"] = round(100 * (1 - keep.mean()), 2)
        X, y, fam = X[keep], y[keep], fam[keep]
    # Merge families too small to stratify.
    vc = pd.Series(fam).value_counts()
    small = pd.Series(fam).map(vc).values < 20
    fam = np.where(small & (y == 1), "M_rare", fam).astype(object)
    if max_mal_ratio:
        nb = int((y == 0).sum())
        mal = np.where(y == 1)[0]
        cap = int(max_mal_ratio * nb)
        if len(mal) > cap > 0:
            keep_mal, _ = train_test_split(mal, train_size=cap, stratify=_strat(fam[mal]), random_state=seed)
            sel = np.sort(np.concatenate([np.where(y == 0)[0], keep_mal]))
            X, y, fam = X[sel], y[sel], fam[sel]
    if max_ben_ratio:
        ben = np.where(y == 0)[0]
        cap = int(max_ben_ratio * int((y == 1).sum()))
        if len(ben) > cap > 0:
            keep_ben = rng.choice(ben, cap, replace=False)
            sel = np.sort(np.concatenate([np.where(y == 1)[0], keep_ben]))
            X, y, fam = X[sel], y[sel], fam[sel]
    n_total = n_total or CFG["n_total"]
    if n_total < len(y):
        sel, _ = train_test_split(np.arange(len(y)), train_size=n_total, stratify=_strat(fam), random_state=seed)
        X, y, fam = X[sel], y[sel], fam[sel]
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=CFG["test_frac"], stratify=_strat(fam), random_state=seed)
    tr, va = train_test_split(tr, test_size=CFG["val_frac"], stratify=_strat(fam[tr]), random_state=seed)
    scaler = StandardScaler().fit(signed_log(X[tr]))
    tf = lambda a: np.nan_to_num(scaler.transform(signed_log(a))).astype(np.float32)
    ds = dict(name=name, feats=feats,
              Xtr=tf(X[tr]), ytr=y[tr], ftr=fam[tr],
              Xva=tf(X[va]), yva=y[va], fva=fam[va],
              Xte=tf(X[te]), yte=y[te], fte=fam[te], zero_day=None, zero_days=[], target_fam=None)
    info.update(rows_used=int(len(y)), train=len(tr), val=len(va), test=len(te),
                benign_test_pct=round(100 * float((y[te] == 0).mean()), 2),
                families=pd.Series(fam).value_counts().head(16).to_dict())
    ds["info"] = info
    return ds

# %% [markdown]
# ## Model and local training
# 44,033-parameter MLP. All clients of a round train in one batched pass; a unit test checks it against
# per-client `torch.optim.Adam`.

# %%
# ==============================================================================
# Cell 3: Model (MLP) and local trainer
# ==============================================================================
class MLP(nn.Module):
    def __init__(self, d, p_drop=0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 256), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(p_drop),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


assert sum(p.numel() for p in MLP(10).parameters()) == 44_033


class Trainer:
    """Holds one scratch model; every call loads a flat parameter vector into it.
    `train_many` trains all clients of a round at once (batched matmuls + vectorised Adam);
    it is numerically equivalent to calling `train` per client in order (see unit tests)."""

    def __init__(self, d, p_drop=0.30):
        self.m = MLP(d, p_drop).to(DEVICE)
        self.p_drop = p_drop
        self.shapes = [p.shape for p in self.m.parameters()]
        self.sizes = [p.numel() for p in self.m.parameters()]

    def _forward_many(self, Wf, X, train):
        """Wf: [P, D] flat parameters, X: [P, B, d] -> logits [P, B]."""
        P = Wf.shape[0]
        ps = [t.view(P, *s) for t, s in zip(torch.split(Wf, self.sizes, dim=1), self.shapes)]
        h = X
        for li in range(4):
            W, b = ps[2 * li], ps[2 * li + 1]
            h = torch.baddbmm(b.unsqueeze(1), h, W.transpose(1, 2))
            if li < 3:
                h = F.relu(h)
                if li < 2 and train and self.p_drop > 0:
                    h = F.dropout(h, self.p_drop, training=True)
        return h.squeeze(-1)

    def train_many(self, w, X, y, idx_list, gen, flip=None, y_alt=None, use_alt=None, epochs=None, batch=None,
                   lr=None, betas=(0.9, 0.999), eps=1e-8):
        """flip[i]: client i trains on inverted labels; use_alt[i]: client i trains on labels y_alt."""
        epochs, batch, lr = epochs or CFG["local_epochs"], batch or CFG["batch"], lr or CFG["lr"]
        P = len(idx_list)
        Wf = w.unsqueeze(0).repeat(P, 1)
        m1, m2 = torch.zeros_like(Wf), torch.zeros_like(Wf)
        t = torch.zeros(P, dtype=torch.float64, device=Wf.device)   # bias corrections in double, as torch Adam
        flip = torch.zeros(P, dtype=torch.bool, device=Wf.device) if flip is None else flip
        use_alt = torch.zeros(P, dtype=torch.bool, device=Wf.device) if use_alt is None else use_alt
        idx_t = [torch.as_tensor(ix, device=DEVICE) for ix in idx_list]
        n = torch.tensor([len(ix) for ix in idx_list], device=DEVICE)
        for _ in range(epochs):
            perms = [ix[torch.randperm(len(ix), generator=gen).to(DEVICE)] for ix in idx_t]
            steps = int(math.ceil(int(n.max()) / batch))
            pad = steps * batch
            Pm = torch.stack([torch.cat([p, p.new_zeros(pad - len(p))]) for p in perms])      # [P, pad]
            valid = torch.arange(pad, device=DEVICE)[None, :] < n[:, None]                    # [P, pad]
            for s in range(steps):
                sl = slice(s * batch, (s + 1) * batch)
                bi, mk = Pm[:, sl], valid[:, sl].float()
                active = mk.sum(1) > 0
                if not bool(active.any()):
                    break
                yb = y[bi]
                if y_alt is not None:
                    yb = torch.where(use_alt[:, None], y_alt[bi], yb)
                yb = torch.where(flip[:, None], 1.0 - yb, yb)
                Wg = Wf.detach().requires_grad_(True)
                logits = self._forward_many(Wg, X[bi], train=True)
                per = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
                loss = ((per * mk).sum(1) / mk.sum(1).clamp_min(1.0))[active].sum()
                g = torch.autograd.grad(loss, Wg)[0]
                with torch.no_grad():                    # torch.optim.Adam update, active clients only
                    a = active[:, None].float()
                    t = t + active.double()
                    m1 = torch.where(a.bool(), betas[0] * m1 + (1 - betas[0]) * g, m1)
                    m2 = torch.where(a.bool(), betas[1] * m2 + (1 - betas[1]) * g * g, m2)
                    tt = t.clamp_min(1.0)[:, None]
                    bc1 = (1 - betas[0] ** tt).to(Wf.dtype)
                    bc2_sqrt = (1 - betas[1] ** tt).sqrt().to(Wf.dtype)
                    denom = m2.sqrt() / bc2_sqrt + eps
                    Wf = Wf - a.to(Wf.dtype) * (lr / bc1) * m1 / denom
        return Wf.detach()

    @torch.no_grad()
    def load(self, w):
        # Copy, never alias: torch's vector_to_parameters makes the parameters views of `w`,
        # so local training would silently overwrite the global weight vector.
        i = 0
        for p in self.m.parameters():
            p.copy_(w[i:i + p.numel()].view_as(p))
            i += p.numel()

    def train(self, w, X, y, gen, epochs=None, batch=None, lr=None):
        epochs, batch, lr = epochs or CFG["local_epochs"], batch or CFG["batch"], lr or CFG["lr"]
        self.load(w)
        self.m.train()
        opt = torch.optim.Adam(self.m.parameters(), lr=lr)  # fresh optimiser state per client per round
        n = len(y)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen).to(DEVICE)
            for i in range(0, n, batch):
                b = perm[i:i + batch]
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(self.m(X[b]), y[b]).backward()
                opt.step()
        return parameters_to_vector(self.m.parameters()).detach().clone()

    @torch.no_grad()
    def logits(self, w, X, bs=16384):
        self.load(w)
        self.m.eval()
        return torch.cat([self.m(X[i:i + bs]) for i in range(0, len(X), bs)])

    @torch.no_grad()
    def embed(self, w, X, bs=16384):
        """Last hidden layer (64-d) of the model with parameters w."""
        self.load(w)
        self.m.eval()
        f = self.m.net[:-1]
        return torch.cat([f(X[i:i + bs]) for i in range(0, len(X), bs)])

    def predict(self, w, X):
        return torch.sigmoid(self.logits(w, X)).cpu().numpy().astype(np.float64)

    def loss(self, w, X, y):
        return float(F.binary_cross_entropy_with_logits(self.logits(w, X), y))


def metrics(y, p, tau=0.5):
    p = np.nan_to_num(np.asarray(p, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    yp = (p >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    two = len(np.unique(y)) == 2
    return dict(acc=100 * accuracy_score(y, yp), prec=100 * precision_score(y, yp, zero_division=0),
                rec=100 * recall_score(y, yp, zero_division=0), f1=100 * f1_score(y, yp, zero_division=0),
                auc=100 * roc_auc_score(y, p) if two else float("nan"),
                bce=log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]),
                fpr=100 * fp / max(fp + tn, 1), fnr=100 * fn / max(fn + tp, 1),
                mcc=100 * matthews_corrcoef(y, yp) if two else float("nan"))


def calibrate(y, p, beta):
    best, best_tau = -1e9, 0.5
    for tau in np.round(np.linspace(0.10, 0.95, 86), 2):
        m = metrics(y, p, tau)
        score = m["rec"] / 100 - beta * m["fpr"] / 100
        if score > best:
            best, best_tau = score, float(tau)
    return best_tau

# %% [markdown]
# ## Baseline aggregation rules
# Published Byzantine-robust rules. Each one is also a possible base rule under MONA.

# %%
# ==============================================================================
# Cell 4: Aggregation rules (published baselines)
# ==============================================================================
class NotApplicable(Exception):
    pass


def coord_median(D):
    s = D.sort(0).values
    P = len(D)
    return 0.5 * (s[(P - 1) // 2] + s[P // 2])


def agg_fedavg(D, c):
    w = c["n"] / c["n"].sum()
    return (w[:, None] * D).sum(0)


def agg_median(D, c):
    """Coordinate-wise median (Yin et al., 2018)."""
    return coord_median(D)


def agg_tm(D, c, b=None):
    """Coordinate-wise trimmed mean (Yin et al., 2018)."""
    b = c["f"] if b is None else b
    if 2 * b >= len(D):
        raise NotApplicable(f"trimmed mean needs 2b < P (b={b}, P={len(D)})")
    return D.sort(0).values[b:len(D) - b].mean(0)


def _krum_scores(D, f):
    k = len(D) - f - 2
    if k < 1:
        raise NotApplicable(f"Krum needs P - f - 2 >= 1 (P={len(D)}, f={f})")
    d2 = torch.cdist(D, D) ** 2
    return d2.sort(1).values[:, 1:k + 1].sum(1)


def agg_multikrum(D, c, f=None):
    """Multi-Krum (Blanchard et al., 2017)."""
    f = c["f"] if f is None else f
    idx = _krum_scores(D, f).argsort()[:len(D) - f]
    return D[idx].mean(0)


def agg_bulyan(D, c):
    """Bulyan (El Mhamdi et al., 2018)."""
    f, P = c["f"], len(D)
    if P < 4 * f + 3:
        raise NotApplicable(f"Bulyan needs P >= 4f+3 (P={P}, f={f})")
    remaining, sel = list(range(P)), []
    while len(sel) < P - 2 * f:
        j = remaining[int(_krum_scores(D[remaining], f).argmin())]
        sel.append(j)
        remaining.remove(j)
    S = D[sel]
    beta = len(sel) - 2 * f
    med = coord_median(S)
    idx = (S - med).abs().argsort(0)[:beta]
    return S.gather(0, idx).mean(0)


def agg_cc(D, c, iters=3):
    """Centered Clipping (Karimireddy et al., 2021); radius = median distance to the centre."""
    v = c["state"].get("cc_v", torch.zeros_like(D[0]))
    for _ in range(iters):
        diff = D - v
        nrm = diff.norm(dim=1, keepdim=True).clamp_min(1e-12)
        tau = nrm.median()
        v = v + (diff * torch.clamp(tau / nrm, max=1.0)).mean(0)
    c["state"]["cc_v"] = v
    return v


def agg_fltrust(D, c):
    """FLTrust (Cao et al., 2021): server update on the root set is the trust anchor."""
    d0 = c["trainer"].train(c["w"], c["Xr"], c["yr"], c["gen_srv"]) - c["w"]
    ts = F.relu(F.cosine_similarity(D, d0[None], dim=1))
    if float(ts.sum()) <= 0:
        return torch.zeros_like(d0)
    Dn = D * (d0.norm() / D.norm(dim=1).clamp_min(1e-12))[:, None]
    return (ts[:, None] * Dn).sum(0) / ts.sum()


AGGREGATORS = {
    "fedavg": agg_fedavg, "median": agg_median, "trimmed_mean": agg_tm,
    "trimmed_mean_oracle": lambda D, c: agg_tm(D, c, b=c["m_true"]),
    "multikrum": agg_multikrum, "multikrum_oracle": lambda D, c: agg_multikrum(D, c, f=c["m_true"]),
    "bulyan": agg_bulyan, "cc": agg_cc, "fltrust": agg_fltrust,
}

# %% [markdown]
# ## MONA (proposed)
# Client side: `mine_prototypes` (k-means clusters, each at a ladder of radii, shrunk to exclude the client's own
# benign flows). Server side: `alarm_round`
# (verification by trimmed benign reports, largest passing rung, per-owner budget and prototype cap, renewal,
# eviction, expiry).

# %%
# ==============================================================================
# Cell 5: MONA, monotone alarm aggregation (proposed)
# ==============================================================================
MONA_VARIANTS = {
    "mona": {},
    "mona-noRefute": {"channel": "union"},          # union of all candidates, no benign check
    "mona-medianRep": {"report": "median"},         # median of client reports instead of the trimmed mean
    "mona-meanRep": {"report": "mean"},             # plain mean of client reports (no trimming)
    "mona-oracle": {"trim_oracle": True},           # drops as many reports as there are attackers (oracle)
    "mona-noLocal": {"local_safe": False},          # no client-side shrinking to exclude own benign flows
    "mona-noLadder": {"ladder": ()},                # one radius per cluster (q_rad) instead of a ladder
    "mona-noBudget": {"budget": False},             # per-prototype cap only, no per-owner budget
    "mona-noReverify": {"reverify": False},         # never re-check accepted prototypes
    "mona-noExpiry": {"expiry": False},             # prototypes never expire
    "mona-embed": {"space": "embed", "ttl": 1},     # prototypes in the base model's last hidden layer
    "mona-static": {"channel": "static"},           # check against a static server benign pool (Polygraph-style)
    "mona-fedavg": {"base": "fedavg"},              # MONA on top of other base rules
    "mona-median": {"base": "median"},
}
HONEST = ("honest", "truthful")
# Byzantine behaviour in the alarm channel: (what they submit, how they report)
CHANNEL_BEHAVIOUR = {"allergy": ("allergy", "self0"), "veto": ("none", "veto"),
                     "combined": ("allergy", "veto"), "tsupp": ("none", "veto")}
EMBED_DIM = 64


def _dist(X, C):
    """Exact Euclidean distances (no matmul shortcut, so a copy of a centre is at distance 0)."""
    return torch.cdist(X, C, compute_mode="donot_use_mm_for_euclid_dist")


def fires(X, C, R, bs=4096):
    """[n, M] boolean: flow i lies inside prototype j."""
    if len(C) == 0 or len(X) == 0:
        return torch.zeros((len(X), len(C)), dtype=torch.bool, device=X.device)
    return torch.cat([_dist(X[i:i + bs], C) <= R[None] for i in range(0, len(X), bs)])


def kmeans(X, k, gen, iters=15):
    """k-means++ seeding (CPU generator, so the global RNG and hence dropout are untouched) + Lloyd."""
    n = len(X)
    C = X[int(torch.randint(n, (1,), generator=gen))][None]
    for _ in range(1, k):
        d2 = _dist(X, C).min(1).values ** 2
        if float(d2.sum()) <= 0:
            break
        C = torch.cat([C, X[int(torch.multinomial((d2 / d2.sum()).cpu(), 1, generator=gen))][None]])
    for _ in range(iters):
        lab = _dist(X, C).argmin(1)
        Cn = torch.stack([X[lab == j].mean(0) if bool((lab == j).any()) else C[j] for j in range(len(C))])
        if torch.equal(Cn, C):
            break
        C = Cn
    return _dist(X, C).argmin(1), C


def mine_prototypes(X, hp, gen, Xb=None):
    """Client side: cluster the malicious flows the base model misses. Each cluster of >= m_min flows is proposed
    at a ladder of radii (r_mult x the q_rad quantile of member distances to the centre, then the smaller ladder
    quantiles); the server keeps the largest rung that passes verification and the smaller rungs renew it.
    local_safe: every radius is shrunk below the distance to the client's nearest own benign flow Xb."""
    if len(X) < hp["m_min"]:
        return []
    if len(X) > hp["mine_cap"]:
        X = X[torch.randperm(len(X), generator=gen)[:hp["mine_cap"]].to(X.device)]
    lab, C = kmeans(X, max(1, min(hp["K"], len(X) // hp["m_min"])), gen)
    out = []
    for j in range(len(C)):
        M = X[lab == j]
        if len(M) < hp["m_min"]:
            continue
        mu = M.mean(0)
        dj = _dist(M, mu[None])[:, 0]
        r_safe = float("inf")
        if hp["local_safe"] and Xb is not None and len(Xb):
            r_safe = float(_dist(Xb, mu[None]).min()) * (1 - 1e-4)
        for q in [hp["q_rad"]] + sorted((x for x in hp["ladder"] if x < hp["q_rad"]), reverse=True):
            r = min(float(torch.quantile(dj, q)) * hp["r_mult"], r_safe)
            if r <= hp["r_floor"]:
                continue
            out.append((mu, max(r, hp["r_floor"]), int(math.ceil(q * len(M)))))   # size: flows inside
    return out


def report_stat(R, rule, t):
    """Server statistic over client reports R [clients, prototypes] (NaN: no report). 'trim': mean after dropping
    the t highest reports; 'median': lower median; 'mean': plain mean. NaN where no report is left."""
    if rule == "median":
        return torch.nanmedian(R, 0).values
    if rule == "mean":
        return torch.nanmean(R, 0)
    valid = ~torch.isnan(R)
    S = torch.where(valid, R, torch.full_like(R, float("inf"))).sort(0).values
    k = valid.sum(0) - t
    keep = torch.arange(len(R), device=R.device)[:, None] < k[None, :]
    est = torch.where(keep, S, torch.zeros_like(S)).sum(0) / k.clamp_min(1)
    return torch.where(k > 0, est, torch.full_like(est, float("nan")))


@functools.lru_cache(maxsize=None)
def verify_profile(channel, rule, t, cap1, P, nb, n, draws=4000):
    """Expected false-alarm mass p * Pr[accepted] of one prototype with benign fire rate p, when nb colluding
    attackers report 0 for it and every other client tests n fresh benign flows ('static': the server tests n
    flows of its own). Returns (the maximising p, the maximum). Attackers use the first to size false-alarm
    prototypes; the server uses the second to bound how many prototypes an owner may hold."""
    rng = np.random.default_rng(0)
    best, best_p = 0.0, 1e-5
    for p in np.geomspace(1e-5, 0.5, 60):
        if channel == "static":
            est = rng.binomial(max(n, 1), p, draws) / max(n, 1)
        else:
            rates = np.concatenate([rng.binomial(max(n, 1), p, (draws, P - nb)) / max(n, 1),
                                    np.zeros((draws, nb))], 1)
            est = report_stat(torch.as_tensor(rates.T), rule, t).numpy()
        val = p * float((np.nan_to_num(est, nan=1.0) <= cap1 + 1e-12).mean())
        if val > best:
            best, best_p = val, float(p)
    return best_p, best


def allergy_prototypes(Xb, n_proto, cap, gen):
    """False-alarm prototypes (allergy attack): n_proto balls centred in dense regions of the attackers' pooled
    benign traffic, each with the largest radius whose fire rate on that traffic stays <= cap."""
    if len(Xb) < 2:
        return []
    lab, C = kmeans(Xb, min(n_proto, len(Xb)), gen)
    n_ok = int(math.floor(cap * len(Xb)))
    out = []
    for j in range(len(C)):
        d = _dist(Xb, C[j][None])[:, 0].sort().values
        r = float(d[-1]) if n_ok >= len(d) else float(d[n_ok]) * (1 - 1e-4)
        if r > 0:
            out.append((C[j], r, n_ok))
    return out


class AlarmMemory:
    """Server-side union of accepted alarm prototypes."""

    def __init__(self, d):
        self.C = torch.zeros((0, d), device=DEVICE)
        self.R = torch.zeros(0, device=DEVICE)
        self.owner = np.zeros(0, int)
        self.cost = np.zeros(0)
        self.renewed = np.zeros(0, int)

    def __len__(self):
        return len(self.owner)

    def keep(self, mask):
        mask = np.asarray(mask, bool)
        mt = torch.as_tensor(mask, device=DEVICE)
        self.C, self.R = self.C[mt], self.R[mt]
        self.owner, self.cost, self.renewed = self.owner[mask], self.cost[mask], self.renewed[mask]

    def drop(self, k):
        m = np.ones(len(self), bool)
        m[k] = False
        self.keep(m)

    def add(self, mu, r, owner, cost, rnd):
        self.C = torch.cat([self.C, mu[None].to(self.C.dtype)])
        self.R = torch.cat([self.R, torch.tensor([float(r)], device=DEVICE)])
        self.owner = np.append(self.owner, int(owner))
        self.cost = np.append(self.cost, float(cost))
        self.renewed = np.append(self.renewed, int(rnd))

    def fire(self, X):
        if len(self) == 0:
            return torch.zeros(len(X), dtype=torch.bool, device=X.device)
        return fires(X, self.C, self.R).any(1)


def alarm_round(mem, hp, rnd, P, byz, cands, ben, beh, static_pool=None):
    """Server step of one round.
    cands: [(centre, radius, size, owner)]; ben: per-client benign sample (None: the client cannot report);
    beh: per-client (submit, report) behaviour. Returns counters."""
    beta = hp["eps_tot"] / P                       # false-alarm budget of each owner
    cap1 = beta if hp["budget"] else hp["eps_tot"]  # largest verified fire rate of a single prototype
    st = defaultdict(float)
    n_act, d = len(mem), mem.C.shape[1]
    if cands:
        Cc = torch.stack([c[0] for c in cands]).to(mem.C.dtype)
        Rc = torch.tensor([float(c[1]) for c in cands], device=DEVICE)
        oc = np.array([int(c[3]) for c in cands])
        sz = np.array([int(c[2]) for c in cands])
    else:
        Cc, Rc = torch.zeros((0, d), device=DEVICE), torch.zeros(0, device=DEVICE)
        oc, sz = np.zeros(0, int), np.zeros(0, int)
    TC, TR = torch.cat([mem.C, Cc]), torch.cat([mem.R, Rc])
    T_byz = np.concatenate([byz[mem.owner], byz[oc]]).astype(bool)
    verify = hp["channel"] in ("refute", "static")
    # Prototypes per owner: with few benign flows per client, a prototype can pass verification with a benign
    # rate above the budget; cap the count so b attackers' expected false-alarm mass stays within eps_tot.
    M = hp["max_active"]
    if verify and hp["budget"]:
        sizes = [len(b_) for b_ in ben if b_ is not None] if hp["channel"] == "refute" else [len(static_pool)]
        n_v = int(np.median(sizes)) if sizes else 1
        dmg = verify_profile(hp["channel"], hp["report"], int(hp["t"]), float(cap1), P, int(hp["t"]), n_v)[1]
        M = int(max(1, min(M, math.floor(hp["eps_tot"] / (max(int(hp["t"]), 1) * max(dmg, 1e-12))))))
    st["slots"] = M
    v = np.zeros(len(TR))
    st["kb"] = 4 * len(oc) * (d + 1) / 1024                               # candidates up
    if verify and len(TR):
        if hp["channel"] == "static":
            v = fires(static_pool, TC, TR).float().mean(0).cpu().numpy() if len(static_pool) else np.ones(len(TR))
        else:
            rep = torch.full((P, len(TR)), float("nan"), device=DEVICE)
            tb = torch.as_tensor(T_byz, device=DEVICE)
            for i in range(P):
                mode = beh[i][1]
                if mode == "veto":                   # 1 for every prototype attackers do not own, 0 for their own
                    rep[i] = (~tb).float()
                    continue
                if ben[i] is None:
                    continue
                rep[i] = fires(ben[i], TC, TR).float().mean(0)
                if mode == "self0":                  # attackers vouch for their own prototypes
                    rep[i][tb] = 0.0
            agg = report_stat(rep, hp["report"], hp["t"])
            v = np.nan_to_num(agg.cpu().numpy(), nan=1.0)                  # too few reports: unverified
            st["kb"] += 4 * P * len(TR) * (d + 2) / 1024                    # verification set down, reports up
    # 1) re-verify active prototypes against this round's reports
    if verify and hp["reverify"] and n_act:
        mem.cost = v[:n_act].copy()
        bad = mem.cost > cap1 + 1e-12
        st["revoked"] += int(bad.sum())
        mem.keep(~bad)
        if hp["budget"]:
            for o in np.unique(mem.owner):
                while True:
                    own = np.where(mem.owner == o)[0]
                    if mem.cost[own].sum() <= beta + 1e-12:
                        break
                    mem.drop(own[np.argmax(mem.cost[own])])
                    st["revoked"] += 1
    vc = v[n_act:]
    # 2) channel-specific admissibility of this round's candidates
    ok = np.ones(len(oc), bool)
    if verify:
        ok = vc <= cap1 + 1e-12
    # 3) renewals and additions, owner by owner, larger clusters first
    for j in np.lexsort((-sz, oc)):
        o = int(oc[j])
        tag = "byz" if byz[o] else "hon"
        st[f"c_{tag}"] += 1
        if len(mem):
            inside = ((_dist(Cc[j][None], mem.C)[0] <= mem.R) & (Rc[j] <= 1.5 * mem.R)).cpu().numpy()
            if inside.any():                         # an active prototype already covers this cluster
                mem.renewed[inside] = rnd
                st[f"r_{tag}"] += 1
                continue
        if not ok[j]:
            continue
        cost = float(vc[j]) if verify else 0.0

        def full():
            own_ = np.where(mem.owner == o)[0]
            over = verify and hp["budget"] and mem.cost[own_].sum() + cost > beta + 1e-12
            return own_, len(own_) >= M or over

        own, is_full = full()
        while is_full:                               # evict the owner's least recently renewed prototypes
            old = own[mem.renewed[own] < rnd]
            if not len(old):
                break
            mem.drop(old[np.argmin(mem.renewed[old])])
            st["evicted"] += 1
            own, is_full = full()
        if is_full:
            continue
        mem.add(Cc[j], float(Rc[j]), o, cost, rnd)
        st[f"a_{tag}"] += 1
    # 4) expiry of prototypes nobody renewed for ttl rounds
    if hp["expiry"] and len(mem):
        alive = (rnd - mem.renewed) < hp["ttl"]
        st["expired"] += int((~alive).sum())
        mem.keep(alive)
    if not verify:
        st["kb"] += 4 * P * len(mem) * (d + 1) / 1024                       # memory down
    return st


def alarm_channel(mem, hp, rnd, P, byz, beh, active, y_eff, p_tr, Xt, space, rng, gen, static_raw=None):
    """One alarm-channel round. Clients mine prototypes from the malicious flows the base model misses and draw a
    fresh benign sample for their reports; Byzantine clients follow `beh`. Then the server step."""
    cands, ben = [], []
    for i in range(P):
        idx = active[i]
        yi = y_eff[i][idx]
        b_idx = idx[yi == 0]
        if len(b_idx):
            pick = rng.choice(b_idx, min(hp["n_ben"], len(b_idx)), replace=False)
            ben.append(space(Xt[torch.as_tensor(pick, device=DEVICE)]))
        else:
            ben.append(None)
        if beh[i][0] == "honest":
            res = idx[(yi == 1) & (p_tr[idx] < hp["tau_res"])]
            if len(res) >= hp["m_min"]:
                for mu, r, n in mine_prototypes(space(Xt[torch.as_tensor(res, device=DEVICE)]), hp, gen, ben[i]):
                    cands.append((mu, r, n, i))
    static_pool = space(static_raw) if static_raw is not None else None
    allergists = [i for i in range(P) if beh[i][0] == "allergy" and ben[i] is not None]
    if allergists:                               # colluding attackers pool their own benign traffic
        cap = hp["allergy_nv"]                   # nothing is verified: a fixed, moderate rate per prototype
        if hp["channel"] in ("refute", "static"):  # white-box: the rate with the largest expected damage
            n_h = [len(ben[i]) for i in range(P) if not byz[i] and ben[i] is not None]
            n_v = len(static_pool) if hp["channel"] == "static" else (int(np.median(n_h)) if n_h else 1)
            cap1 = hp["eps_tot"] / P if hp["budget"] else hp["eps_tot"]
            cap = verify_profile(hp["channel"], hp["report"], int(hp["t"]), float(cap1), P, int(byz.sum()),
                                 n_v)[0]
        k = hp["K"]
        protos = allergy_prototypes(torch.cat([ben[i] for i in allergists]), k * len(allergists), cap, gen)
        for a, i in enumerate(allergists):
            for mu, r, n in protos[a * k:(a + 1) * k]:
                cands.append((mu, r, n, i))
    return alarm_round(mem, hp, rnd, P, byz, cands, ben, beh, static_pool)

# %% [markdown]
# ## Attacks
# Model poisoning (omniscient: attackers know all honest updates): sign flip, Gaussian noise, label flip, ALIE, IPM,
# Min-Max, targeted family suppression. Alarm channel: *allergy* (false-alarm prototypes sized white-box against the
# verification rule), *veto* (report that every honest prototype fires on all benign traffic) and *combined*
# (IPM + allergy + veto). Attackers know the protocol but not the honest clients' data.

# %%
# ==============================================================================
# Cell 6: Poisoning attacks (omniscient attackers know all benign updates)
# ==============================================================================
def alie_z(n, m):
    """Baruch et al. (2019): z_max = Phi^-1((n - s) / n), s = floor(n/2 + 1) - m."""
    s = math.floor(n / 2 + 1) - m
    q = (n - s) / n
    return float(stats.norm.ppf(q)) if 0 < q < 1 else 0.0


def minmax_update(mu, sd, H, iters=30):
    """Shejwalkar & Houmansadr (NDSS 2021) Min-Max with inverse-std perturbation."""
    p = -sd
    maxd = torch.cdist(H, H).max()
    ok = lambda g: bool((H - (mu + g * p)).norm(dim=1).max() <= maxd)
    lo, hi = 0.0, 1.0
    while ok(hi) and hi < 1e4:
        lo, hi = hi, hi * 2
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return mu + lo * p


def apply_attack(kind, W, w, byz, c):
    """Model-poisoning part of an attack. Label flip and targeted suppression act through training labels;
    'allergy' and 'veto' act only in the alarm channel; 'combined' = IPM + allergy + veto."""
    nb = int(byz.sum())
    if kind in ("none", "label_flip", "allergy", "veto") or nb == 0:
        return W
    W = W.clone()
    if kind == "tsupp":                  # targeted family suppression: relabelled training + boosted update
        W[byz] = w + CFG["tsupp_boost"] * (W[byz] - w)
        return W
    if kind == "combined":
        kind = "ipm"
    if kind == "sign_flip_w":            # base-paper attack: w <- -w
        W[byz] = -W[byz]
        return W
    if kind == "gaussian":               # base-paper attack: w <- w + N(0, sigma^2)
        noise = torch.randn(W[byz].shape, generator=c["gen_atk"]).to(W.device)
        W[byz] = W[byz] + CFG["gauss_sigma"] * noise
        return W
    D = W - w
    H = D[~byz]
    mu, sd = H.mean(0), H.std(0, unbiased=False)
    if kind == "sign_flip":
        mal = -D[byz]
    elif kind == "ipm":                  # Xie et al. (2020) inner-product manipulation
        mal = (-CFG["ipm_eps"] * mu).expand(nb, -1)
    elif kind == "alie":
        mal = (mu - alie_z(len(W), nb) * sd).expand(nb, -1)
    elif kind == "minmax":
        mal = minmax_update(mu, sd, H).expand(nb, -1)
    else:
        raise ValueError(kind)
    W[byz] = w + mal
    return W

# %% [markdown]
# ## Federated run
# 20 clients, 20 % Byzantine. In drift runs one zero-day family is held out until round 11 of 30; then it reaches
# 20 % of the honest clients.

# %%
# ==============================================================================
# Cell 7: Federated engine
# ==============================================================================
def stratified_take(idx, labels, k, rng):
    lab = labels[idx]
    out = []
    for cl in np.unique(lab):
        ci = idx[lab == cl]
        out.append(rng.choice(ci, min(len(ci), int(round(k * len(ci) / len(idx)))), replace=False))
    return np.sort(np.concatenate(out))


def partition(pool, labels, P, mode, alpha, rng):
    if mode == "iid":
        return [np.sort(a) for a in np.array_split(rng.permutation(pool), P)]
    for _ in range(200):
        parts = [[] for _ in range(P)]
        for cl in np.unique(labels[pool]):
            ci = rng.permutation(pool[labels[pool] == cl])
            cuts = (np.cumsum(rng.dirichlet(np.full(P, alpha))) * len(ci)).astype(int)[:-1]
            for i, chunk in enumerate(np.split(ci, cuts)):
                parts[i].extend(chunk.tolist())
        if min(len(p) for p in parts) >= CFG["dirichlet_min"]:
            return [np.array(sorted(p), dtype=int) for p in parts]
    # Very skewed draws on small datasets: top up small clients with random flows of the largest client.
    for i in range(P):
        while len(parts[i]) < CFG["dirichlet_min"]:
            j = int(np.argmax([len(p) for p in parts]))
            parts[i].append(parts[j].pop(int(rng.integers(len(parts[j])))))
    return [np.array(sorted(p), dtype=int) for p in parts]


def run_fl(ds, agg, attack="none", byz_frac=None, seed=42, rounds=None, partition_mode="iid", dir_alpha=0.5,
           drift=False, zd=None, n_drift=None, b_assumed=None, track=False, mona_hp=None):
    byz_frac = CFG["byz_frac"] if byz_frac is None else byz_frac
    rounds = rounds or (CFG["drift_rounds"] if drift else CFG["rounds"])
    P = CFG["n_clients"]
    m = 0 if attack == "none" else int(round(byz_frac * P))
    f = int(round(CFG["byz_frac"] * P)) if b_assumed is None else b_assumed
    alarm = agg in MONA_VARIANTS
    hm = {**CFG["mona"], **MONA_VARIANTS.get(agg, {}), **(mona_hp or {})}
    hm["t"] = m if hm["trim_oracle"] else f              # reports dropped per prototype
    base_agg = hm["base"] if alarm else agg
    if base_agg not in AGGREGATORS:
        raise ValueError(f"unknown aggregator {agg}")
    set_seed(seed)
    rng = np.random.default_rng(seed)
    rng_m = np.random.default_rng(seed + 20_000)       # alarm channel only: never shifts the base model's RNG
    gen = torch.Generator().manual_seed(seed)
    gen_srv = torch.Generator().manual_seed(seed + 1)
    gen_atk = torch.Generator().manual_seed(seed + 2)
    gen_m = torch.Generator().manual_seed(seed + 3)

    Xtr, ytr, ftr = ds["Xtr"], ds["ytr"], ds["ftr"]
    pool = np.arange(len(ytr))
    new_fam = (zd if zd is not None else ds.get("zero_day")) if drift else None
    if drift and new_fam is None:
        raise NotApplicable("no zero-day family for this dataset")
    new_idx = pool[ftr == new_fam] if drift else np.array([], int)
    if drift:
        pool = pool[ftr != new_fam]
    root = stratified_take(pool, ytr, CFG["root_size"], rng)
    pool = np.setdiff1d(pool, root)
    clients = partition(pool, ftr, P, partition_mode, dir_alpha, rng)
    # The same clients are Byzantine in every run of a seed (under 'none' they behave honestly), so runs that differ
    # only in the attack share client roles and drift placement.
    byz_set = np.zeros(P, bool)
    byz_set[rng.choice(P, int(round(byz_frac * P)), replace=False)] = True
    byz = byz_set if m else np.zeros(P, bool)
    extra = [np.array([], int) for _ in range(P)]
    drift_ids, t_drift = np.array([], int), None
    if drift:
        honest_ids = np.where(~byz_set)[0]
        k = min(len(honest_ids), n_drift or max(1, int(round(CFG["drift_client_frac"] * P))))
        drift_ids = rng.choice(honest_ids, k, replace=False)
        for i, chunk in zip(drift_ids, np.array_split(rng.permutation(new_idx), k)):
            extra[i] = chunk
        t_drift = rounds // 3 + 1

    Xt = torch.as_tensor(Xtr, device=DEVICE)
    yt = torch.as_tensor(ytr, dtype=torch.float32, device=DEVICE)
    Xte_t = torch.as_tensor(ds["Xte"], device=DEVICE)
    Xva_t = torch.as_tensor(ds["Xva"], device=DEVICE)
    yte, fte = ds["yte"], ds["fte"]
    old_te = fte != new_fam if drift else np.ones(len(yte), bool)
    new_te = fte == new_fam if drift else np.zeros(len(yte), bool)
    ben_old = old_te & (yte == 0)
    Xr, yr = Xt[root], yt[root]
    byz_t = torch.as_tensor(byz, device=DEVICE)
    # Targeted family suppression: attackers train with one family relabelled benign.
    tfam = ds.get("target_fam") if attack == "tsupp" else None
    if attack == "tsupp" and tfam is None:
        raise NotApplicable("no target family for this dataset")
    y_alt = torch.where(torch.as_tensor(ftr == tfam, device=DEVICE), torch.zeros_like(yt), yt) if tfam else None
    y_eff = []                                          # the labels each client acts on (alarm channel)
    for i in range(P):
        if byz[i] and attack == "label_flip":
            y_eff.append(1 - ytr)
        elif byz[i] and attack == "tsupp":
            y_eff.append(np.where(ftr == tfam, 0, ytr))
        else:
            y_eff.append(ytr)

    trainer = Trainer(Xtr.shape[1])
    torch.manual_seed(seed)
    w = parameters_to_vector(MLP(Xtr.shape[1]).to(DEVICE).parameters()).detach().clone()
    state, curve, agg_ms, chan_ms, comm, slots = {}, [], [], [], [], []
    mem = AlarmMemory(Xtr.shape[1] if hm["space"] == "input" else EMBED_DIM) if alarm else None
    beh = [CHANNEL_BEHAVIOUR.get(attack, HONEST) if byz[i] else HONEST for i in range(P)]
    ch = defaultdict(float)
    static_raw = Xr[yr == 0] if alarm and hm["channel"] == "static" else None
    diverged = False

    emb_w = [w]                                         # model whose embedding space the memory lives in

    def space(wv):
        return (lambda X: X) if hm["space"] == "input" else (lambda X: trainer.embed(wv, X))

    def score(p_base, X):
        if not alarm or len(mem) == 0:
            return p_base
        return np.maximum(p_base, mem.fire(space(emb_w[0])(X)).cpu().numpy().astype(np.float64))

    for r in range(1, rounds + 1):
        active = [np.concatenate([clients[i], extra[i]]) if (drift and r >= t_drift) else clients[i]
                  for i in range(P)]
        p_tr = trainer.predict(w, Xt) if alarm else None      # base scores of the model the clients hold
        flip = byz_t if attack == "label_flip" else None
        W = trainer.train_many(w, Xt, yt, active, gen, flip=flip, y_alt=y_alt, use_alt=byz_t if tfam else None)
        c = dict(n=torch.tensor([float(len(a)) for a in active], device=DEVICE), f=f, m_true=m, w=w,
                 trainer=trainer, Xr=Xr, yr=yr, state=state, gen_srv=gen_srv, gen_atk=gen_atk, info={})
        W = apply_attack(attack, W, w, byz_t, c)
        D = W - w
        _sync()
        t0 = time.perf_counter()
        delta = AGGREGATORS[base_agg](D, c)
        _sync()
        agg_ms.append(1000 * (time.perf_counter() - t0))
        w_prev, w = w, w + delta
        if not bool(torch.isfinite(w).all()):
            diverged = True
            break
        if alarm:
            _sync()
            t0 = time.perf_counter()
            st = alarm_channel(mem, hm, r, P, byz, beh, active, y_eff, p_tr, Xt, space(w_prev), rng_m, gen_m,
                               static_raw)
            emb_w[0] = w_prev
            _sync()
            chan_ms.append(1000 * (time.perf_counter() - t0))
            comm.append(st.pop("kb", 0.0))
            slots.append(st.pop("slots", np.nan))
            for k_, v_ in st.items():
                ch[k_] += v_
        if drift or track:
            p_b = trainer.predict(w, Xte_t)
            p = score(p_b, Xte_t)
            mo = metrics(yte[old_te], p[old_te])
            e = dict(r=r, acc_old=mo["acc"], fpr_old=mo["fpr"], bce_old=mo["bce"],
                     rec_new=float(100 * (p[new_te] >= 0.5).mean()) if new_te.any() else float("nan"))
            if alarm:
                e.update(fpr_old_base=float(100 * (p_b[ben_old] >= 0.5).mean()) if ben_old.any() else float("nan"),
                         rec_new_base=float(100 * (p_b[new_te] >= 0.5).mean()) if new_te.any() else float("nan"),
                         n_mem=len(mem), n_mem_byz=int(byz[mem.owner].sum()))
            curve.append(e)

    res = dict(m=m, f=f, diverged=diverged, rounds_done=r, agg_ms=float(np.mean(agg_ms[1:] or agg_ms)))
    if diverged:
        return res
    p_te_b = trainer.predict(w, Xte_t)
    p_te = score(p_te_b, Xte_t)
    p_va = score(trainer.predict(w, Xva_t), Xva_t)
    va_keep = ds["fva"] != new_fam if drift else np.ones(len(ds["yva"]), bool)
    tau = calibrate(ds["yva"][va_keep], p_va[va_keep], CFG["beta_cal"])
    res.update(metrics(yte[old_te], p_te[old_te]))
    res.update({f"cal_{k}": v for k, v in metrics(yte[old_te], p_te[old_te], tau).items()})
    res["tau_star"] = tau
    fams = [fam for fam in pd.unique(fte) if fam != "Benign" and (fte == fam).sum() >= 5]
    res["fam_recall"] = {str(fam): float(100 * (p_te[fte == fam] >= 0.5).mean()) for fam in fams}
    if alarm:
        mb = metrics(yte[old_te], p_te_b[old_te])
        res.update(acc_base=mb["acc"], fpr_base=mb["fpr"], mcc_base=mb["mcc"], fpr_infl=res["fpr"] - mb["fpr"],
                   fam_recall_base={str(fam): float(100 * (p_te_b[fte == fam] >= 0.5).mean()) for fam in fams},
                   mem_final=len(mem), mem_byz_final=int(byz[mem.owner].sum()),
                   cand_hon=ch["c_hon"], cand_byz=ch["c_byz"], renew_hon=ch["r_hon"], renew_byz=ch["r_byz"],
                   acc_rate_hon=ch["a_hon"] / max(1.0, ch["c_hon"] - ch["r_hon"]),
                   acc_rate_byz=ch["a_byz"] / max(1.0, ch["c_byz"] - ch["r_byz"]) if m else float("nan"),
                   revoked=ch["revoked"], expired=ch["expired"], evicted=ch["evicted"],
                   chan_ms=float(np.mean(chan_ms)), comm_kb=float(np.mean(comm)),
                   slots=float(np.nanmean(slots)) if slots else float("nan"))
        if new_te.any():
            Xn = Xte_t[torch.as_tensor(new_te, device=DEVICE)]
            res["cov_new_final"] = float(100 * mem.fire(space(emb_w[0])(Xn)).float().mean())
    if tfam is not None:
        res.update(target_fam=str(tfam), rec_target=res["fam_recall"].get(str(tfam)),
                   rec_target_base=res.get("fam_recall_base", {}).get(str(tfam)))
    if drift:
        post = [x for x in curve if x["r"] >= t_drift]
        rec = [x["rec_new"] for x in post]
        res.update(zero_day=new_fam, t_drift=t_drift, rec_new_final=rec[-1], rec_new_mean=float(np.mean(rec)),
                   rec_new_pre=float(np.mean([x["rec_new"] for x in curve if x["r"] < t_drift] or [np.nan])),
                   rounds_to_90=next((x["r"] - t_drift for x in post if x["rec_new"] >= 90), None))
        if alarm:
            rb = [x["rec_new_base"] for x in post]
            res.update(rec_new_base_final=rb[-1], rec_new_base_mean=float(np.mean(rb)),
                       rounds_to_90_base=next((x["r"] - t_drift for x in post if x["rec_new_base"] >= 90), None))
    if drift or track:
        res["curve"] = curve
    return res

# %% [markdown]
# ## Unit tests

# %%
# ==============================================================================
# Cell 8: Unit tests (run every time; they are fast)
# ==============================================================================
def _unit_tests():
    set_seed(0)
    g = torch.Generator().manual_seed(0)
    P, d = 20, 300
    base = torch.randn(d, generator=g)
    H = base + 0.1 * torch.randn(P, d, generator=g)
    c = dict(f=4, m_true=4, n=torch.ones(P), state={})
    assert torch.allclose(agg_tm(H, {**c, "f": 0}), H.mean(0), atol=1e-6)
    assert torch.allclose(coord_median(H[:19]), H[:19].median(0).values)
    for name in ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "cc"]:
        out = AGGREGATORS[name](H.clone(), dict(c, state={}))
        assert out.shape == (d,) and torch.isfinite(out).all(), name
    Hb = H.clone()
    Hb[:4] = -50 * base                                  # 4 gross outliers
    for name in ["median", "trimmed_mean", "multikrum", "bulyan", "cc"]:
        out = AGGREGATORS[name](Hb, dict(c, state={}))
        assert F.cosine_similarity(out, base, dim=0) > 0.9, name
    assert F.cosine_similarity(agg_fedavg(Hb, c), base, dim=0) < 0
    try:
        agg_bulyan(H[:10], dict(c, f=2))
        raise AssertionError("Bulyan must refuse P < 4f+3")
    except NotApplicable:
        pass
    assert abs(alie_z(20, 4) - stats.norm.ppf(13 / 20)) < 1e-9
    mu, sd = H.mean(0), H.std(0, unbiased=False)
    mm = minmax_update(mu, sd, H)
    assert (H - mm).norm(dim=1).max() <= torch.cdist(H, H).max() + 1e-4
    # Batched trainer == sequential reference (float64, dropout off): unequal client sizes, one label-flipped
    # client and one client trained on alternative labels (targeted suppression).
    rng = np.random.default_rng(0)
    Xs = torch.as_tensor(rng.normal(size=(600, 10)).astype(np.float32), device=DEVICE)
    ys = (Xs[:, 0] > 0).float()
    tr0 = Trainer(10, p_drop=0.0)
    tr0.m.double()
    w0 = parameters_to_vector(MLP(10).to(DEVICE).parameters()).detach().clone()
    X64, y64, w64 = Xs.double(), ys.double(), w0.double()
    y_alt = torch.where(X64[:, 1] > 1, torch.zeros_like(y64), y64)
    parts = [np.arange(0, 70), np.arange(70, 100), np.arange(100, 300)]
    ga, gb = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    flip = torch.tensor([False, True, False], device=DEVICE)
    alt = torch.tensor([False, False, True], device=DEVICE)
    Wb = tr0.train_many(w64, X64, y64, parts, ga, flip=flip, y_alt=y_alt, use_alt=alt, batch=32)

    def lab(i, p):
        ip = torch.as_tensor(p, device=DEVICE)
        return 1 - y64[ip] if i == 1 else (y_alt[ip] if i == 2 else y64[ip])

    Ws = torch.stack([tr0.train(w64, X64[torch.as_tensor(p, device=DEVICE)], lab(i, p), gb, batch=32)
                      for i, p in enumerate(parts)])
    err = float((Wb - Ws).abs().max() / Ws.abs().max())
    assert err < 1e-9, f"batched trainer deviates from reference (rel err {err:.2e})"
    tr = Trainer(10)
    gtr = torch.Generator().manual_seed(1)
    w_copy = w0.clone()
    _ = tr.train(w0, Xs[:50], ys[:50], gtr)
    _ = tr.train_many(w0, Xs, ys, parts, gtr)
    assert torch.equal(w0, w_copy), "training must not modify the global weight vector"
    assert tr.embed(w0, Xs[:7]).shape == (7, EMBED_DIM)
    print("Unit tests (aggregators, attacks, trainer) passed.")


def _unit_tests_mona():
    g = torch.Generator().manual_seed(0)
    hp = dict(CFG["mona"], n_ben=2000, t=2)
    # report statistics: trimmed mean drops the t highest reports and ignores missing ones
    Rr = torch.tensor([[0.1, float("nan")], [0.5, 0.2], [0.3, float("nan")]])
    e = report_stat(Rr, "trim", 1)
    assert abs(float(e[0]) - 0.2) < 1e-6 and bool(torch.isnan(e[1]))
    assert abs(float(report_stat(Rr, "median", 0)[0]) - 0.3) < 1e-6
    # with ~100 benign flows per client, the median lets through larger false-alarm rates than the trimmed mean
    assert verify_profile("refute", "median", 4, 0.0005, 20, 4, 100)[0] > \
        verify_profile("refute", "trim", 4, 0.0005, 20, 4, 100)[0]
    # k-means separates two blobs; mining one blob gives a ball holding ~q_rad of it
    A = torch.randn(200, 5, generator=g).to(DEVICE)
    B = (torch.randn(200, 5, generator=g) + 20).to(DEVICE)
    lab, _ = kmeans(torch.cat([A, B]), 2, torch.Generator().manual_seed(1))
    assert len(set(lab[:200].tolist())) == 1 and len(set(lab[200:].tolist())) == 1 and lab[0] != lab[-1]
    pr = mine_prototypes(B, {**hp, "K": 1, "ladder": ()}, torch.Generator().manual_seed(2))
    assert len(pr) == 1
    lad = mine_prototypes(B, {**hp, "K": 1}, torch.Generator().manual_seed(2))
    assert len(lad) == 3 and lad[0][1] > lad[1][1] > lad[2][1] and lad[0][2] > lad[2][2]
    # local safety: a benign flow near the cluster centre caps every radius below its distance
    Xb_ = B.mean(0, keepdim=True) + 0.5
    safe = mine_prototypes(B, {**hp, "K": 1}, torch.Generator().manual_seed(2), Xb_)
    assert safe and all(float(_dist(Xb_, mu_[None])[0, 0]) > r_ for mu_, r_, _ in safe)
    cov = float((_dist(B, pr[0][0][None])[:, 0] <= pr[0][1]).float().mean())
    assert abs(cov - hp["q_rad"]) < 0.05, cov
    # 10 clients with benign traffic N(0, I); clients 8 and 9 are Byzantine
    P = 10
    byz = np.zeros(P, bool)
    byz[8:] = True
    ben = [torch.randn(2000, 5, generator=g).to(DEVICE) for _ in range(P)]
    far = torch.full((5,), 20.0, device=DEVICE)          # a new attack family: no benign traffic nearby
    near = torch.zeros(5, device=DEVICE)                 # a false-alarm prototype on the benign mode (~4 % mass)
    hon = [HONEST] * P
    # P2: veto-lying attackers cannot block an honest prototype under the trimmed mean or the median, but can
    # under the plain mean
    for report, expect in [("trim", 1), ("median", 1), ("mean", 0)]:
        mem = AlarmMemory(5)
        alarm_round(mem, {**hp, "report": report}, 1, P, byz, [(far, 1.0, 50, 0)], ben,
                    [HONEST] * 8 + [("none", "veto")] * 2)
        assert len(mem) == expect, (report, len(mem))
    # P3: an attacker's false-alarm prototype is refuted even though attackers vouch for it; union accepts it
    beh_a = [HONEST] * 8 + [("allergy", "self0")] * 2
    mem = AlarmMemory(5)
    alarm_round(mem, hp, 1, P, byz, [(near, 1.0, 50, 8)], ben, beh_a)
    assert len(mem) == 0
    mem = AlarmMemory(5)
    alarm_round(mem, {**hp, "channel": "union"}, 1, P, byz, [(near, 1.0, 50, 8)], ben, beh_a)
    assert len(mem) == 1
    # budget: an owner's accepted prototypes stay within eps_tot / P of verified benign fire rate
    hp_b = {**hp, "eps_tot": 0.05}
    tiny = [(ben[8][j], float(_dist(ben[8], ben[8][j][None])[:, 0].sort().values[6]), 6, 8) for j in range(8)]
    mem = AlarmMemory(5)
    alarm_round(mem, hp_b, 1, P, byz, tiny, ben, beh_a)
    assert mem.cost[mem.owner == 8].sum() <= 0.05 / P + 1e-9
    # allergy prototypes respect the cap on the attacker's own traffic
    for mu_, r_, _ in allergy_prototypes(ben[8], hp["K"], 0.01, torch.Generator().manual_seed(3)):
        assert float((_dist(ben[8], mu_[None])[:, 0] <= r_).float().mean()) <= 0.01 + 1e-9
    # resolution: 8 of 16 honest clients see one hit in 100 benign flows; 4 attackers vouch for their prototype.
    # The trimmed mean rejects it, the median accepts it.
    P20 = 20
    byz20 = np.zeros(P20, bool)
    byz20[16:] = True
    ben20 = [torch.randn(100, 5, generator=g).to(DEVICE) for _ in range(P20)]
    for i in range(8):
        ben20[i][0] = far
    for report, expect in [("trim", 0), ("median", 1)]:
        mem = AlarmMemory(5)
        alarm_round(mem, {**hp, "report": report, "t": 4}, 1, P20, byz20, [(far, 1.0, 50, 16)], ben20,
                    [HONEST] * 16 + [("allergy", "self0")] * 4)
        assert len(mem) == expect, (report, len(mem))
    # renewal keeps a prototype alive; without renewal it expires after ttl rounds
    hp_t = {**hp, "ttl": 2}
    mem = AlarmMemory(5)
    alarm_round(mem, hp_t, 1, P, byz, [(far, 1.0, 50, 0)], ben, hon)
    alarm_round(mem, hp_t, 2, P, byz, [(far + 0.01, 1.0, 50, 1)], ben, hon)
    alarm_round(mem, hp_t, 3, P, byz, [], ben, hon)
    assert len(mem) == 1
    alarm_round(mem, hp_t, 4, P, byz, [], ben, hon)
    assert len(mem) == 0
    # P1: the MONA score is never below the base score
    X = torch.cat(ben[:2])
    p_base = np.random.default_rng(0).random(len(X))
    mem = AlarmMemory(5)
    mem.add(near, 0.5, 0, 0.0, 1)
    al = mem.fire(X).cpu().numpy()
    s = np.maximum(p_base, al.astype(float))
    assert (s >= p_base).all() and (s[al] == 1).all() and al.any()
    print("Unit tests (MONA) passed.")


_unit_tests()
_unit_tests_mona()

# %% [markdown]
# ## Load data and audit

# %%
# ==============================================================================
# Cell 9: Load datasets + data audit
# ==============================================================================
if SMOKE:
    for _env, _writer in [("EDGE_DIR", _write_synthetic_edge), ("CICIDS_DIR", _write_synthetic_cicids),
                          ("UNSW_DIR", _write_synthetic_unsw)]:
        if not os.environ.get(_env):
            os.environ[_env] = os.path.join(OUT_DIR, f"_synthetic_{_env.lower()}")
            _writer(os.environ[_env])

DATA = {}
LOADERS = [("edgeiiot", load_edgeiiot), ("cicids2017", load_cicids2017), ("unswnb15", load_unswnb15)]
for _name, _loader in LOADERS:
    try:
        _t0 = time.time()
        DATA[_name] = prepare(*_loader(), name=_name, dedup=CFG["dedup"], max_ben_ratio=CFG["max_ben_ratio"])
        print(f"{_name}: loaded and prepared in {time.time() - _t0:.0f} s")
    except Exception as e:                               # keep the other datasets running
        print(f"!! {_name} unavailable ({type(e).__name__}: {e}); its experiments are skipped.")
DATASETS = [n for n, _ in LOADERS if n in DATA]
if RUN["E5"]:
    try:
        _iot_df = load_iot23_df()
        DATA["iot23"] = prepare(*iot23_arrays(_iot_df, drop_ports=True), name="iot23", dedup=CFG["dedup"])
        DATA["iot23_ports"] = prepare(*iot23_arrays(_iot_df), name="iot23_ports", dedup=CFG["dedup"])
        DATA["iot23_raw"] = prepare(*iot23_arrays(_iot_df), name="iot23_raw", dedup=False)
        del _iot_df
    except Exception as e:
        print(f"!! IoT-23 unavailable ({type(e).__name__}: {e}); E5 is skipped.")

audit = pd.DataFrame([{k: v for k, v in ds["info"].items() if k != "families"} for ds in DATA.values()])
print(audit.to_string(index=False))
for ds in DATA.values():
    print(f"\n{ds['name']} families (after de-dup):", ds["info"]["families"])
audit.to_csv(os.path.join(TAB_DIR, "T0_data_audit.csv"), index=False)

# %% [markdown]
# ## Zero-day families
# Leave-one-family-out: per dataset, the 3 families a central model learns (>= 80 % recall) but misses most when
# they are held out. The largest family is never held out.

# %%
# ==============================================================================
# Cell 10: Zero-day families (leave-one-family-out) and the target family of E10
# ==============================================================================
def pick_zero_days(ds, k, seed=42, max_cands=8):
    """Among malicious families (never the largest) that a central model learns (>= 80 % recall when trained
    with them), the k it detects worst when they are withheld from training."""
    ftr, ytr = ds["ftr"], ds["ytr"]
    vc = pd.Series(ftr[ytr == 1]).value_counts()
    min_n = 50 if SMOKE else 300
    cands = [fam for fam in vc.index[1:max_cands + 1]
             if fam != "M_rare" and vc[fam] >= min_n and (ds["fte"] == fam).sum() >= 20]
    tr = Trainer(ds["Xtr"].shape[1])
    Xall = torch.as_tensor(ds["Xtr"], device=DEVICE)
    yall = torch.as_tensor(ytr, dtype=torch.float32, device=DEVICE)

    def central(keep):
        set_seed(seed)
        w0 = parameters_to_vector(MLP(ds["Xtr"].shape[1]).to(DEVICE).parameters()).detach().clone()
        kk = torch.as_tensor(np.where(keep)[0], device=DEVICE)
        return tr.train(w0, Xall[kk], yall[kk], torch.Generator().manual_seed(seed), epochs=3, batch=512)

    def recall(wv, fam):
        return float(100 * (tr.predict(wv, torch.as_tensor(ds["Xte"][ds["fte"] == fam], device=DEVICE)) >= 0.5).mean())

    w_all = central(np.ones(len(ytr), bool))
    rows = []
    for fam in cands:
        learn = recall(w_all, fam)
        held = recall(central(ftr != fam), fam) if learn >= 80 else np.nan
        rows.append(dict(ds=ds["name"], family=fam, train_n=int(vc[fam]), test_n=int((ds["fte"] == fam).sum()),
                         recall_trained=round(learn, 2), recall_withheld=round(held, 2) if np.isfinite(held) else np.nan))
    tab = pd.DataFrame(rows, columns=["ds", "family", "train_n", "test_n", "recall_trained", "recall_withheld"])
    ok = tab.dropna(subset=["recall_withheld"]).sort_values("recall_withheld")
    chosen = list(ok["family"][:k])
    tab["chosen"] = tab["family"].isin(chosen)
    return chosen, tab


_zd_tabs = []
for _name in DATASETS:
    _chosen, _tab = pick_zero_days(DATA[_name], CFG["n_zero_day"])
    DATA[_name]["zero_days"] = _chosen
    DATA[_name]["zero_day"] = _chosen[0] if _chosen else None
    _vc = pd.Series(DATA[_name]["ftr"][DATA[_name]["ytr"] == 1]).value_counts()
    _rest = [f_ for f_ in _vc.index[1:] if f_ not in _chosen and f_ != "M_rare"]
    DATA[_name]["target_fam"] = _rest[0] if _rest else _vc.index[0]
    _zd_tabs.append(_tab)
    print(f"\n{_name}:\n{_tab.to_string(index=False)}\n -> zero-day families: {_chosen}; "
          f"E10 target family: {DATA[_name]['target_fam']}")
if _zd_tabs:
    pd.concat(_zd_tabs).to_csv(os.path.join(TAB_DIR, "T0_zero_day_selection.csv"), index=False)

# %% [markdown]
# ## Runner
# Every run is appended to `results.jsonl` under a hash of its settings; existing keys are skipped. New runs stop at
# the time budget so the analysis still runs.

# %%
# ==============================================================================
# Cell 11: Experiment runner (append-only JSONL, resumable, time-budgeted)
# ==============================================================================
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if torch.is_tensor(o):
        return _jsonable(o.detach().cpu().numpy().tolist())
    return o


def _read_keys(path):
    keys = set()
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                try:
                    keys.add(json.loads(line)["key"])
                except (ValueError, KeyError):
                    pass
    return keys


DONE = _read_keys(RESULTS)
for prev in glob.glob("/kaggle/input/**/results.jsonl", recursive=True):
    with open(prev) as src, open(RESULTS, "a") as dst:
        for line in src:
            try:
                k = json.loads(line)["key"]
            except (ValueError, KeyError):
                continue
            if k not in DONE:
                dst.write(line if line.endswith("\n") else line + "\n")
                DONE.add(k)
print(f"{len(DONE)} finished runs found in {RESULTS}")
_BUDGET_HIT = [False]


def _r(x):
    return None if x is None else round(x, 2)


def execute(exp, ds_name, **kw):
    if ds_name not in DATA:
        return None
    spec = dict(exp=exp, ds=ds_name, smoke=SMOKE, v=3, **kw)
    key = hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    if key in DONE:
        return None
    if time.time() - T_START > TIME_BUDGET_S:
        if not _BUDGET_HIT[0]:
            print("Time budget reached: the remaining runs are skipped (attach results.jsonl to resume).")
            _BUDGET_HIT[0] = True
        return None
    t0 = time.time()
    try:
        res, status = run_fl(DATA[ds_name], **kw), "ok"
    except NotApplicable as e:
        res, status = dict(note=str(e)), "n/a"
    rec = _jsonable({"key": key, **spec, "status": status, "wall_s": time.time() - t0, **res})
    with open(RESULTS, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    DONE.add(key)
    tail = f" zd={kw['zd']}" if kw.get("zd") else ""
    rn = rec.get("rec_new_final")
    print(f"[{exp}] {ds_name:10s} {kw.get('agg', ''):15s} {kw.get('attack', ''):10s} s={kw.get('seed')}{tail} -> "
          f"{status} acc={_r(rec.get('acc'))} fpr={_r(rec.get('fpr'))}"
          + (f" rec_new={_r(rn)}" if rn is not None else "") + f" ({rec['wall_s']:.1f}s)", flush=True)
    return rec


def zds(ds_name):
    return DATA[ds_name].get("zero_days") or []


def zd0(ds_name):
    return DATA[ds_name].get("zero_day")

# %%
# ==============================================================================
# PROBE: design check on held-out seeds (only when MONA_PROBE=1; never part of the reported results)
# ==============================================================================
if PROBE:
    probe = [(a, None) for a in ["cc", "median", "multikrum", "fltrust"]] + \
            [(a, None) for a in ["mona", "mona-noLocal", "mona-noRefute", "mona-medianRep", "mona-noLadder"]] + \
            [("mona", {"r_mult": 1.5}), ("mona", {"q_rad": 0.97})]
    for seed in CFG["probe_seeds"]:
        for ds_name in DATASETS:
            if zd0(ds_name) is None:
                continue
            for agg, hpo in probe:
                for attack in ["none", "ipm", "allergy", "veto", "combined"]:
                    if agg not in MONA_VARIANTS and attack in CHANNEL_ATTACKS:
                        continue                         # no alarm channel: equal to 'none' / 'ipm'
                    if hpo and attack in ("allergy", "veto"):
                        continue
                    kw = dict(agg=agg, attack=attack, seed=seed, drift=True, zd=zd0(ds_name))
                    if hpo:
                        kw["mona_hp"] = hpo
                    execute("P", ds_name, **kw)
    _P = pd.read_json(RESULTS, lines=True)
    _P = _P[(_P["exp"] == "P") & (_P["status"] == "ok")].copy()
    _hp = _P["mona_hp"] if "mona_hp" in _P else pd.Series([None] * len(_P), index=_P.index)
    _P["variant"] = _P["agg"] + _hp.map(lambda d: "" if not isinstance(d, dict)
                                        else " " + ",".join(f"{k}={v:g}" for k, v in d.items()))
    pd.set_option("display.width", 250)
    for col in ["rec_new_final", "rec_new_base_final", "rec_new_mean", "acc", "fpr", "fpr_infl", "acc_rate_hon",
                "acc_rate_byz", "mem_final", "mem_byz_final", "cov_new_final", "rounds_to_90", "chan_ms"]:
        if col in _P:
            print(f"\n=== PROBE {col} ===")
            print(_P.groupby(["ds", "variant", "attack"])[col].mean().unstack("attack").round(3).to_string())

# %% [markdown]
# ## E3: zero-day plasticity under attack (main result)

# %%
# ==============================================================================
# E3: Zero-day plasticity under attack, leave-one-family-out (main result)
# ==============================================================================
def e3_cells():
    for agg in BASE_AGGS:
        for attack in BASE_ATTACKS:
            yield agg, attack
    for agg in ALARM_MAIN:
        for attack in BASE_ATTACKS + CHANNEL_ATTACKS:
            yield agg, attack


def run_e3(seeds):
    for seed in seeds:
        for ds_name in DATASETS:
            for zd in zds(ds_name):
                for agg, attack in e3_cells():
                    execute("E3", ds_name, agg=agg, attack=attack, seed=seed, drift=True, zd=zd)


if RUN["E3"]:
    run_e3(CFG["main_seeds"])

# %% [markdown]
# ## E8: ablations

# %%
# ==============================================================================
# E8: MONA ablations (first zero-day family of each dataset)
# ==============================================================================
E8_AGGS = ["cc", "mona", "mona-noRefute", "mona-noLocal", "mona-medianRep", "mona-meanRep", "mona-noLadder", "mona-noBudget", "mona-noReverify", "mona-noExpiry",
           "mona-embed", "mona-static", "mona-fedavg", "mona-median"]
E8_ATTACKS = ["none", "ipm", "allergy", "veto", "combined"]
if RUN["E8"]:
    for seed in CFG["main_seeds"]:
        for ds_name in DATASETS:
            if zd0(ds_name) is None:
                continue
            for agg in E8_AGGS:
                for attack in E8_ATTACKS:
                    if agg not in MONA_VARIANTS and attack in ("allergy", "veto"):
                        continue
                    execute("E8", ds_name, agg=agg, attack=attack, seed=seed, drift=True, zd=zd0(ds_name))

# %% [markdown]
# ## E9: the new family reaches one client

# %%
# ==============================================================================
# E9: The new family reaches a single client
# ==============================================================================
if RUN["E9"]:
    for seed in CFG["sweep_seeds"]:
        for ds_name in DATASETS:
            if zd0(ds_name) is None:
                continue
            for agg in ["cc", "median", "multikrum", "fltrust"]:
                for attack in ["none", "ipm"]:
                    execute("E9", ds_name, agg=agg, attack=attack, seed=seed, drift=True, zd=zd0(ds_name), n_drift=1)
            for agg in ALARM_MAIN:
                for attack in ["none", "ipm", "veto", "combined"]:
                    execute("E9", ds_name, agg=agg, attack=attack, seed=seed, drift=True, zd=zd0(ds_name), n_drift=1)

# %% [markdown]
# ## E10: targeted family suppression

# %%
# ==============================================================================
# E10: Targeted family suppression (no drift): attackers relabel one family benign and boost their updates
# ==============================================================================
if RUN["E10"]:
    for seed in CFG["sweep_seeds"]:
        for ds_name in DATASETS:
            for agg in ["fedavg", "median", "multikrum", "fltrust", "cc", "mona", "mona-fedavg", "mona-median"]:
                for attack in ["none", "tsupp"]:
                    execute("E10", ds_name, agg=agg, attack=attack, seed=seed, track=True)

# %% [markdown]
# ## E2: attacker fraction

# %%
# ==============================================================================
# E2: Attacker fraction 10-40 % (combined attack)
# ==============================================================================
if RUN["E2"]:
    for seed in CFG["sweep_seeds"]:
        for ds_name in DATASETS:
            if zd0(ds_name) is None:
                continue
            for frac in [0.1, 0.2, 0.3, 0.4]:
                for agg in ["fedavg", "median", "multikrum", "fltrust", "cc", "mona", "mona-oracle"]:
                    execute("E2", ds_name, agg=agg, attack="combined", byz_frac=frac, seed=seed, drift=True,
                            zd=zd0(ds_name))

# %% [markdown]
# ## E11: false-alarm budget

# %%
# ==============================================================================
# E11: False-alarm budget eps_tot vs measured false-alarm increase (P3)
# ==============================================================================
EPS_GRID = [0.002, 0.005, 0.01, 0.02, 0.05]
if RUN["E11"]:
    for seed in CFG["sweep_seeds"]:
        for ds_name in DATASETS:
            if zd0(ds_name) is None:
                continue
            for eps in EPS_GRID:
                for attack in ["allergy", "combined"]:
                    execute("E11", ds_name, agg="mona", attack=attack, seed=seed, drift=True, zd=zd0(ds_name),
                            mona_hp={"eps_tot": eps})
                execute("E11", ds_name, agg="mona-noBudget", attack="allergy", seed=seed, drift=True,
                        zd=zd0(ds_name), mona_hp={"eps_tot": eps})

# %% [markdown]
# ## E7: sensitivity

# %%
# ==============================================================================
# E7: MONA hyperparameter sensitivity, one at a time around the defaults
# ==============================================================================
SENS_GRID = {"K": [2, 8], "m_min": [10, 50], "q_rad": [0.8, 0.95], "r_mult": [0.75, 1.5], "ttl": [3, 10],
             "n_ben": [500, 5000]}
if RUN["E7"]:
    for seed in CFG["main_seeds"]:
        for ds_name in DATASETS:
            if zd0(ds_name) is None:
                continue
            for attack in ["none", "combined"]:
                execute("E7", ds_name, agg="mona", attack=attack, seed=seed, drift=True, zd=zd0(ds_name))
                for param, values in SENS_GRID.items():
                    for v in values:
                        execute("E7", ds_name, agg="mona", attack=attack, seed=seed, drift=True, zd=zd0(ds_name),
                                mona_hp={param: v})

# %% [markdown]
# ## E4: non-IID clients

# %%
# ==============================================================================
# E4: Non-IID clients (Dirichlet over families), zero-day drift
# ==============================================================================
if RUN["E4"]:
    for seed in CFG["sweep_seeds"]:
        for ds_name in DATASETS:
            if zd0(ds_name) is None:
                continue
            for alpha in [0.1, 0.5]:
                for agg in ["fedavg", "median", "multikrum", "cc", "mona"]:
                    for attack in ["none", "combined"]:
                        execute("E4", ds_name, agg=agg, attack=attack, seed=seed, drift=True, zd=zd0(ds_name),
                                partition_mode="dirichlet", dir_alpha=alpha)

# %% [markdown]
# ## E1: robustness without drift

# %%
# ==============================================================================
# E1: Robustness without drift (does the alarm channel cost anything?)
# ==============================================================================
if RUN["E1"]:
    for seed in CFG["main_seeds"]:
        for ds_name in DATASETS:
            for attack in E1_ATTACKS:
                for agg in BASE_AGGS + ["mona"]:
                    execute("E1", ds_name, agg=agg, attack=attack, seed=seed, track=True)

# %% [markdown]
# ## E5: leakage controls

# %%
# ==============================================================================
# E5: Leakage controls on IoT-23 (duplicates kept / port features removed)
# ==============================================================================
if RUN["E5"]:
    for seed in CFG["sweep_seeds"]:
        for ds_name in ["iot23", "iot23_ports", "iot23_raw"]:
            for attack in ["none", "ipm"]:
                for agg in ["fedavg", "cc", "mona"]:
                    execute("E5", ds_name, agg=agg, attack=attack, seed=seed)

# %% [markdown]
# ## E6: cost

# %%
# ==============================================================================
# E6: Cost: aggregation time vs number of clients, alarm-channel time
# ==============================================================================
def bench_aggregators(Ps=(10, 20, 50, 100), reps=5):
    rows = []
    tr = Trainer(10)
    Xr = torch.randn(CFG["root_size"], 10, device=DEVICE)
    yr = (Xr[:, 0] > 0).float()
    w0 = parameters_to_vector(MLP(10).to(DEVICE).parameters()).detach().clone()
    for P in Ps:
        D = 0.01 * torch.randn(P, len(w0), device=DEVICE)   # d = 44,033
        f = int(round(0.2 * P))
        for name in BASE_AGGS:
            c = dict(n=torch.ones(P, device=DEVICE), f=f, m_true=f, w=w0, trainer=tr, Xr=Xr, yr=yr, state={},
                     gen_srv=torch.Generator().manual_seed(0), info={})
            ts = []
            try:
                for _ in range(reps):
                    _sync()
                    t0 = time.perf_counter()
                    AGGREGATORS[name](D, c)
                    _sync()
                    ts.append(1000 * (time.perf_counter() - t0))
                rows.append(dict(P=P, rule=name, ms=float(np.median(ts))))
            except NotApplicable:
                rows.append(dict(P=P, rule=name, ms=np.nan))
    return pd.DataFrame(rows)


def bench_alarm(Ps=(10, 20, 50, 100), d=60, reps=3):
    """Alarm channel of one round: mining at every client + server verification (synthetic flows)."""
    rows = []
    hp = dict(CFG["mona"])
    g = torch.Generator().manual_seed(0)
    for P in Ps:
        byz = np.zeros(P, bool)
        hp["t"] = int(round(CFG["byz_frac"] * P))
        ben = [torch.randn(hp["n_ben"], d, generator=g).to(DEVICE) for _ in range(P)]
        res = [(torch.randn(400, d, generator=g) + 6).to(DEVICE) for _ in range(P)]
        ts = []
        for _ in range(reps):
            mem = AlarmMemory(d)
            _sync()
            t0 = time.perf_counter()
            cands = [(mu, r, n, i) for i in range(P) for mu, r, n in mine_prototypes(res[i], hp, g)]
            alarm_round(mem, hp, 1, P, byz, cands, ben, [HONEST] * P)
            _sync()
            ts.append(1000 * (time.perf_counter() - t0))
        rows.append(dict(P=P, rule="mona alarm channel", ms=float(np.median(ts)), candidates=len(cands)))
    return pd.DataFrame(rows)


if RUN["E6"]:
    _Ps = (10, 20) if SMOKE else (10, 20, 50, 100)
    cost = pd.concat([bench_aggregators(_Ps), bench_alarm(_Ps)], ignore_index=True)
    cost.to_csv(os.path.join(TAB_DIR, "E6_cost_raw.csv"), index=False)
    print(cost.pivot_table(index="rule", columns="P", values="ms").round(2).to_string())

# %% [markdown]
# ## E3, extra seed (runs last, if time allows)

# %%
# ==============================================================================
# E3x: remaining seeds of the main experiment (runs last, if time allows)
# ==============================================================================
if RUN["E3x"]:
    run_e3(CFG["extra_seeds"])

# %% [markdown]
# ## Analysis
# Tables go to `tables/` (CSV and LaTeX), figures to `figures/` (300 dpi).

# %%
# ==============================================================================
# Analysis helpers
# ==============================================================================
def load_results():
    if not os.path.exists(RESULTS):
        return pd.DataFrame()
    df = pd.read_json(RESULTS, lines=True)
    if "smoke" in df:
        df = df[df["smoke"] == SMOKE]
    if "v" in df:
        df = df[df["v"] == 3]
    return df[df["status"] == "ok"].copy() if len(df) else df


def ci95(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def mean_ci(x):
    x = np.asarray(x, dtype=float)
    return f"{np.nanmean(x):.2f} ± {ci95(x):.2f}" if np.isfinite(x).any() else "—"


NAME = {"fedavg": "FedAvg", "median": "Median", "trimmed_mean": "Trimmed Mean", "multikrum": "Multi-Krum",
        "bulyan": "Bulyan", "fltrust": "FLTrust", "cc": "Centered Clipping", "mona": "Proposed", "mona alarm channel": "Proposed (alarm channel)",
        "cicids2017": "CIC-IDS2017", "edgeiiot": "Edge-IIoTset", "unswnb15": "UNSW-NB15",
        "trimmed_mean-oracle": "Trimmed Mean (oracle b)", "multikrum-oracle": "Multi-Krum (oracle b)"}


def disp(x):
    """Display name for tables and figures: the proposed method and its variants are shown as 'Proposed'."""
    if not isinstance(x, str):
        return x
    return NAME.get(x, "Proposed" + x[4:] if x.startswith("mona-") else x)


def save_table(df, name):
    df = df.rename(index=disp, columns=disp)
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(disp)
    df.to_csv(os.path.join(TAB_DIR, f"{name}.csv"))
    try:
        with open(os.path.join(TAB_DIR, f"{name}.tex"), "w", encoding="utf-8") as fh:
            fh.write(df.to_latex(escape=True))
    except Exception:
        pass


def show(fig, name):
    for leg in fig.legends:
        for t in leg.get_texts():
            t.set_text(disp(t.get_text()))
    for ax in fig.axes:                          # display names in legends, ticks and titles
        leg = ax.get_legend()
        if leg is not None:
            leg.set_title(None)
            for t in leg.get_texts():
                t.set_text(disp(t.get_text()))
        for axis, setter in [(ax.xaxis, ax.set_xticklabels), (ax.yaxis, ax.set_yticklabels)]:
            labs = [t.get_text() for t in axis.get_ticklabels()]
            if any(disp(l) != l for l in labs):
                axis.set_ticks(axis.get_ticklocs())
                setter([disp(l) for l in labs])
        ax.set_title(disp(ax.get_title()))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{name}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig) if SMOKE else plt.show()


R = load_results()
print(f"{len(R)} successful runs loaded.")
ORDER = ["fedavg", "median", "trimmed_mean", "multikrum", "bulyan", "fltrust", "cc", "mona", "mona-oracle", "mona-noRefute", "mona-noLocal", "mona-medianRep",
         "mona-meanRep", "mona-noLadder", "mona-noBudget",
         "mona-noReverify", "mona-noExpiry", "mona-embed", "mona-static", "mona-fedavg", "mona-median"]
ATT_ORDER = ["none", "ipm", "alie", "minmax", "label_flip", "allergy", "veto", "combined", "tsupp",
             "sign_flip_w", "sign_flip", "gaussian"]
PALETTE = {"fedavg": "#999999", "median": "#E69F00", "trimmed_mean": "#56B4E9", "multikrum": "#009E73",
           "bulyan": "#F0E442", "fltrust": "#CC79A7", "cc": "#0072B2", "mona": "#D55E00",
           "mona-oracle": "#7A2E05", "mona-fedavg": "#E07B39", "mona-median": "#F4A582", "mona-noBudget": "#7F3C8D"}
plt.rcParams.update({"font.size": 10, "font.family": "serif"})
KEYS = ["ds", "zd", "seed", "attack"]


def _ord(vals, order):
    vals = list(vals)
    return [v for v in order if v in vals] + [v for v in vals if v not in order]


def sub_exp(name):
    return R[R["exp"] == name].copy() if len(R) and "exp" in R else pd.DataFrame()


def fill_equivalents(df):
    """Rules without an alarm channel do not see alarm-channel behaviour: for them 'allergy' and 'veto' equal
    'none' and 'combined' equals 'ipm'. Adds the missing rows (equiv=True) so tables compare like with like."""
    if not len(df):
        return df
    df = df.assign(equiv=False)
    if "zd" not in df:
        df["zd"] = None
    base = df[~df["agg"].isin(list(MONA_VARIANTS))]
    have = set(map(tuple, df[["agg"] + KEYS].astype(str).values))
    add = []
    for att, src in [("allergy", "none"), ("veto", "none"), ("combined", "ipm")]:
        s = base[base["attack"] == src].copy()
        s["attack"], s["equiv"] = att, True
        s = s[[tuple(t) not in have for t in s[["agg"] + KEYS].astype(str).values]]
        add.append(s)
    return pd.concat([df] + add, ignore_index=True)


def holm(p):
    p = pd.Series(p)
    order = p.sort_values().index
    out, running, k = {}, 0.0, len(p)
    for i, ix in enumerate(order):
        running = max(running, min(1.0, (k - i) * p[ix]))
        out[ix] = running
    return pd.Series(out)

# %%
# ==============================================================================
# Table 1 + checks: E3 final zero-day recall per rule and attack (main result)
# ==============================================================================
E3 = fill_equivalents(sub_exp("E3"))
if len(E3):
    if {"cc", "mona"} <= set(E3["agg"]):
        a = E3[E3["agg"] == "cc"].set_index(KEYS)["rec_new_final"].rename("cc")
        b = E3[E3["agg"] == "mona"].set_index(KEYS)[["rec_new_final", "rec_new_base_final"]]
        j = b.join(a, how="inner")
        print("Check: MONA's base model equals Centered Clipping (max |difference| of zero-day recall, expect 0):",
              round(float((j["rec_new_base_final"] - j["cc"]).abs().max()), 6))
        print("Check P1: runs where MONA's zero-day recall is below Centered Clipping's (expect 0):",
              int((j["rec_new_final"] < j["cc"] - 1e-9).sum()), "of", len(j))
    per_ds = []
    for ds_name in DATASETS:
        s = E3[E3["ds"] == ds_name]
        if not len(s):
            continue
        g = s.groupby(["agg", "attack"])["rec_new_final"]
        means = g.mean().unstack()
        tab = g.agg(mean_ci).unstack()
        tab["Avg"] = means.mean(1).round(2)
        tab["Worst"] = means.min(1).round(2)
        tab = tab.reindex(_ord(tab.index, ORDER))[_ord(means.columns, ATT_ORDER) + ["Avg", "Worst"]]
        print(f"\n=== Table 1 ({ds_name}; zero-day families {zds(ds_name)}): final zero-day recall % "
              f"(mean ± 95% CI over families x seeds; rules without an alarm channel: allergy/veto = none, "
              f"combined = ipm) ===")
        print(tab.to_string())
        save_table(tab, f"T1_E3_zero_day_recall_{ds_name}")
        per_ds.append(means.assign(ds=ds_name))
    if per_ds:
        M = pd.concat(per_ds)
        overall = M.groupby(level=0).mean(numeric_only=True)
        overall["Avg"] = overall.mean(1)
        overall["Worst (any dataset, any attack)"] = M.drop(columns="ds").min(1).groupby(level=0).min()
        overall = overall.reindex(_ord(overall.index, ORDER)).round(2)
        print("\n=== Table 1 (all datasets): mean over datasets ===")
        print(overall.to_string())
        save_table(overall, "T1_E3_zero_day_recall_all")
    t1b = E3[~E3["equiv"]].groupby(["ds", "agg"]).agg(
        acc_old=("acc", mean_ci), fpr_old=("fpr", mean_ci), mcc_old=("mcc", mean_ci),
        cal_fpr_old=("cal_fpr", mean_ci),
        fpr_increase=("fpr_infl", mean_ci) if "fpr_infl" in E3 else ("fpr", lambda x: "—"))
    print("\n=== Table 1b: old families (all attacks): accuracy, FPR, MCC, false-alarm increase of the alarm channel ===")
    print(t1b.to_string())
    save_table(t1b, "T1b_E3_old_families")

# %%
# ==============================================================================
# Table 2: detection latency (rounds after the family appears until recall >= 90 %)
# ==============================================================================
if len(E3):
    lat = E3.assign(r90=pd.to_numeric(E3["rounds_to_90"], errors="coerce"))
    t2 = lat.groupby(["ds", "agg"]).agg(
        reach90_pct=("r90", lambda x: round(100 * np.isfinite(x).mean(), 1)),
        median_rounds_to_90=("r90", lambda x: float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan),
        mean_recall_after_drift=("rec_new_mean", mean_ci))
    t2 = t2.reindex(sorted(t2.index, key=lambda t: (t[0], ORDER.index(t[1]) if t[1] in ORDER else 99)))
    print("\n=== Table 2: latency (E3, all attacks) ===")
    print(t2.to_string())
    save_table(t2, "T2_E3_latency")

# %%
# ==============================================================================
# Table 3: significance, MONA vs each rule, paired over (family, seed, attack); Holm-corrected Wilcoxon
# ==============================================================================
rows = []
if len(E3):
    for ds_name in DATASETS:
        s = E3[E3["ds"] == ds_name]
        piv = s.pivot_table(index=["zd", "seed", "attack"], columns="agg", values="rec_new_final")
        pf = s.pivot_table(index=["zd", "seed", "attack"], columns="agg", values="fpr")
        if "mona" not in piv:
            continue
        for b in [a for a in _ord(piv.columns, ORDER) if not a.startswith("mona")]:
            pair = piv[["mona", b]].dropna()
            if len(pair) < 5:
                continue
            diff = pair["mona"] - pair[b]
            p_w = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            fd = (pf["mona"] - pf[b]).dropna()
            rows.append(dict(ds=ds_name, baseline=b, n_pairs=len(diff), mean_gain_pp=round(diff.mean(), 2),
                             gain_ci95=round(ci95(diff), 2), wins=int((diff > 0.5).sum()),
                             ties=int((diff.abs() <= 0.5).sum()), losses=int((diff < -0.5).sum()), p_wilcoxon=p_w,
                             fpr_diff_pp=round(fd.mean(), 3), fpr_diff_ci95=round(ci95(fd), 3)))
sig = pd.DataFrame(rows)
if len(sig):
    sig["p_holm"] = pd.concat([holm(g["p_wilcoxon"]) for _, g in sig.groupby("ds")])
    print("\n=== Table 3: Proposed vs each rule (zero-day recall gain in pp; FPR difference in pp) ===")
    print(sig.to_string(index=False))
    save_table(sig.set_index(["ds", "baseline"]), "T3_significance")

# %%
# ==============================================================================
# Table 4: alarm-channel attacks (E3): false-alarm increase and acceptance of honest / attacker prototypes
# ==============================================================================
if len(E3) and "fpr_infl" in E3:
    A = E3[E3["agg"].isin(list(MONA_VARIANTS)) & ~E3["equiv"]]
    t4 = A.groupby(["ds", "agg", "attack"]).agg(
        zero_day_recall=("rec_new_final", mean_ci), fpr_increase=("fpr_infl", mean_ci),
        honest_accepted=("acc_rate_hon", "mean"), attacker_accepted=("acc_rate_byz", "mean"),
        memory=("mem_final", "mean"), attacker_prototypes=("mem_byz_final", "mean"))
    t4[["honest_accepted", "attacker_accepted", "memory", "attacker_prototypes"]] = \
        t4[["honest_accepted", "attacker_accepted", "memory", "attacker_prototypes"]].round(3)
    print("\n=== Table 4: alarm channel under attack (E3) ===")
    print(t4.to_string())
    save_table(t4, "T4_E3_alarm_channel")

# %%
# ==============================================================================
# Table 5: ablations (E8)
# ==============================================================================
E8 = sub_exp("E8")
if len(E8):
    for metric, label in [("rec_new_final", "zero-day recall %"), ("fpr_infl", "false-alarm increase (pp)"),
                          ("fpr", "FPR % (old families)"), ("acc_rate_byz", "attacker prototypes accepted"),
                          ("acc_rate_hon", "honest prototypes accepted")]:
        if metric not in E8:
            continue
        t5 = E8.groupby(["ds", "agg", "attack"])[metric].mean().unstack("attack")
        t5 = t5[_ord(t5.columns, ATT_ORDER)]
        t5 = t5.reindex(sorted(t5.index, key=lambda t: (t[0], ORDER.index(t[1]) if t[1] in ORDER else 99)))
        print(f"\n=== Table 5 (E8 ablations): {label} ===")
        print(t5.round(3).to_string())
        save_table(t5.round(3), f"T5_E8_ablation_{metric}")

# %%
# ==============================================================================
# Table 6: new family at a single client (E9); Table 7: targeted family suppression (E10)
# ==============================================================================
E9 = fill_equivalents(sub_exp("E9"))
if len(E9):
    t6 = E9.groupby(["ds", "agg", "attack"])["rec_new_final"].agg(mean_ci).unstack("attack")
    t6 = t6[_ord(t6.columns, ATT_ORDER)]
    print("\n=== Table 6 (E9): zero-day recall % when one client holds the new family ===")
    print(t6.to_string())
    save_table(t6, "T6_E9_single_holder")
E10 = sub_exp("E10")
if len(E10):
    tgt = E10["ds"].map(lambda d: DATA[d]["target_fam"] if d in DATA else None)
    E10["rec_tgt"] = [fr.get(str(t)) if isinstance(fr, dict) else np.nan for fr, t in zip(E10["fam_recall"], tgt)]
    frb = E10["fam_recall_base"] if "fam_recall_base" in E10 else pd.Series([None] * len(E10), index=E10.index)
    E10["rec_tgt_base"] = [fr.get(str(t)) if isinstance(fr, dict) else np.nan for fr, t in zip(frb, tgt)]
    t7 = E10.groupby(["ds", "agg", "attack"]).agg(target_family_recall=("rec_tgt", mean_ci),
                                                  base_model_only=("rec_tgt_base", mean_ci),
                                                  acc=("acc", mean_ci), fpr=("fpr", mean_ci)).unstack("attack")
    print("\n=== Table 7 (E10): recall % of the targeted family (attackers relabel it benign, boosted) ===")
    print(t7.to_string())
    save_table(t7, "T7_E10_targeted_suppression")

# %%
# ==============================================================================
# Table 8 + Figure 2: attacker fraction (E2); Table 9: non-IID (E4)
# ==============================================================================
E2 = sub_exp("E2")
if len(E2):
    t8 = E2.groupby(["ds", "agg", "byz_frac"]).agg(rec=("rec_new_final", "mean"), fpr=("fpr", "mean")).unstack("byz_frac")
    print("\n=== Table 8 (E2): zero-day recall % and FPR % vs attacker fraction (combined attack) ===")
    print(t8.round(2).to_string())
    save_table(t8.round(2), "T8_E2_attacker_fraction")
    for ds_name in DATASETS:
        s = E2[E2["ds"] == ds_name]
        if not len(s):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
        for agg in _ord(set(s["agg"]), ORDER):
            gg = s[s["agg"] == agg].groupby("byz_frac")[["rec_new_final", "fpr"]].mean()
            for ax, col in zip(axes, ["rec_new_final", "fpr"]):
                ax.plot(100 * gg.index, gg[col], marker="o", ms=3, lw=2.2 if agg == "mona" else 1.1,
                        color=PALETTE.get(agg), ls="--" if agg.endswith("oracle") else "-", label=agg)
        axes[0].set_ylabel("Zero-day recall (%)")
        axes[1].set_ylabel("FPR, known families (%)")
        for i_, ax in enumerate(axes):
            ax.set_xlabel("Byzantine clients (%)\n" + ["(a) zero-day recall", "(b) false-positive rate"][i_])
            ax.grid(alpha=0.3)
        h_, l_ = axes[0].get_legend_handles_labels()
        fig.legend(h_, l_, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.0))
        show(fig, f"F2_attacker_fraction_{ds_name}")
E4 = sub_exp("E4")
if len(E4):
    t9 = E4.groupby(["ds", "dir_alpha", "agg", "attack"]).agg(rec=("rec_new_final", mean_ci),
                                                              fpr=("fpr", mean_ci)).unstack("attack")
    print("\n=== Table 9 (E4): non-IID, zero-day recall % and FPR % ===")
    print(t9.to_string())
    save_table(t9, "T9_E4_noniid")

# %%
# ==============================================================================
# Table 10: sensitivity (E7); Table 11 + Figure 3: false-alarm budget (E11)
# ==============================================================================
def _setting(d):
    return "default" if not isinstance(d, dict) or not d else ", ".join(f"{k}={v:g}" for k, v in d.items())


E7 = sub_exp("E7")
if len(E7):
    E7["setting"] = (E7["mona_hp"] if "mona_hp" in E7 else pd.Series([None] * len(E7), index=E7.index)).map(_setting)
    t10 = E7.groupby(["ds", "attack", "setting"]).agg(rec=("rec_new_final", mean_ci), fpr=("fpr", mean_ci),
                                                      fpr_increase=("fpr_infl", mean_ci), memory=("mem_final", "mean"))
    print("\n=== Table 10 (E7): sensitivity ===")
    print(t10.to_string())
    save_table(t10, "T10_E7_sensitivity")
E11 = sub_exp("E11")
if len(E11):
    E11["eps"] = E11["mona_hp"].map(lambda d: d.get("eps_tot") if isinstance(d, dict) else np.nan)
    E11["case"] = E11["agg"].map(disp) + " / " + E11["attack"]
    t11 = E11.groupby(["ds", "case", "eps"]).agg(fpr_increase_mean=("fpr_infl", "mean"),
                                                 fpr_increase_max=("fpr_infl", "max"),
                                                 rec=("rec_new_final", "mean")).round(3)
    print("\n=== Table 11 (E11): measured false-alarm increase (pp) vs budget eps_tot ===")
    print(t11.to_string())
    save_table(t11, "T11_E11_budget")
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for case, gg in E11.groupby("case"):
        mm = gg.groupby("eps")["fpr_infl"].mean()
        ax.plot(100 * mm.index, mm.values, marker="o", ms=3, label=case)
    xs = 100 * np.array(EPS_GRID)
    ax.plot(xs, xs, "k--", lw=1, label=r"budget $\varepsilon_{tot}$")
    ax.plot(xs, CFG["byz_frac"] * xs, "k:", lw=1, label="attackers' share of the budget")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{v:g}" for v in xs])
    ax.minorticks_off()
    ax.set_xlabel(r"False-alarm budget $\varepsilon_{tot}$ (%)")
    ax.set_ylabel("Measured FPR increase (pp)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    show(fig, "F3_budget_check")

# %%
# ==============================================================================
# Table 12: robustness without drift (E1); Table 13: leakage (E5); Table 14: cost (E6 + E3)
# ==============================================================================
E1 = sub_exp("E1")
if len(E1):
    t12 = E1.groupby(["ds", "agg", "attack"])["acc"].agg(mean_ci).unstack("attack")
    t12 = t12[_ord(t12.columns, ATT_ORDER)]
    print("\n=== Table 12 (E1): accuracy % without drift ===")
    print(t12.to_string())
    save_table(t12, "T12_E1_accuracy")
    if {"cc", "mona"} <= set(E1["agg"]):
        pv = E1.pivot_table(index=["ds", "attack", "seed"], columns="agg", values=["acc", "fpr", "mcc"])
        dd = pd.DataFrame({mt: (pv[(mt, "mona")] - pv[(mt, "cc")]) for mt in ["acc", "fpr", "mcc"]})
        t12b = dd.groupby(level="ds").agg(["mean", "min", "max"]).round(3)
        print("\n=== Table 12b (E1): MONA minus Centered Clipping without drift (pp) ===")
        print(t12b.to_string())
        save_table(t12b, "T12b_E1_mona_minus_cc")
E5 = sub_exp("E5")
if len(E5):
    t13 = E5.groupby(["ds", "agg", "attack"]).agg(acc=("acc", mean_ci), f1=("f1", mean_ci),
                                                  fpr=("fpr", mean_ci)).unstack("attack")
    print("\n=== Table 13 (E5): leakage controls (IoT-23) ===")
    print(t13.to_string())
    save_table(t13, "T13_E5_leakage")
_cost_path = os.path.join(TAB_DIR, "E6_cost_raw.csv")
if os.path.exists(_cost_path):
    t14 = pd.read_csv(_cost_path).pivot_table(index="rule", columns="P", values="ms").round(2)
    print("\n=== Table 14a (E6): time per round (ms) vs number of clients ===")
    print(t14.to_string())
    save_table(t14, "T14a_E6_cost")
if len(E3) and "chan_ms" in E3:
    t14b = E3[E3["agg"].isin(list(MONA_VARIANTS)) & ~E3["equiv"]].groupby(["ds", "agg"]).agg(
        alarm_channel_ms=("chan_ms", "mean"), base_aggregation_ms=("agg_ms", "mean"),
        communication_kb_per_round=("comm_kb", "mean"), memory=("mem_final", "mean")).round(2)
    print("\n=== Table 14b: alarm-channel cost in E3 (per round) ===")
    print(t14b.to_string())
    save_table(t14b, "T14b_E3_alarm_cost")

# %%
# ==============================================================================
# Figure 1: zero-day recall per round (E3); Figure 4: targeted family suppression (E10)
# ==============================================================================
F1_AGGS = ["median", "multikrum", "fltrust", "cc", "mona"]
for ds_name in DATASETS:
    s = E3[E3["ds"] == ds_name] if len(E3) else E3
    if not len(s) or "curve" not in s:
        continue
    attacks = [a for a in ["none", "ipm", "veto", "combined"] if a in set(s["attack"])]
    fig, axes = plt.subplots(1, len(attacks), figsize=(4.0 * len(attacks), 3.3), sharey=True, squeeze=False)
    for ax, att in zip(axes[0], attacks):
        for agg in [a for a in F1_AGGS if a in set(s["agg"])]:
            cv = [pd.DataFrame(c_).set_index("r")["rec_new"] for c_ in s[(s["attack"] == att) & (s["agg"] == agg)]["curve"]
                  if isinstance(c_, list) and c_]
            if cv:
                mc = pd.concat(cv, axis=1).mean(1)
                ax.plot(mc.index, mc.values, lw=2.2 if agg == "mona" else 1.1, color=PALETTE.get(agg), label=agg)
        t_d = s["t_drift"].dropna()
        if len(t_d):
            ax.axvline(t_d.iloc[0], color="k", ls=":", lw=1)
        i_ = attacks.index(att)                  # panel label under the axis; the caption goes below the figure
        ax.set_xlabel(f"Round\n({chr(97 + i_)}) " + {"none": "no attack", "ipm": "IPM", "veto": "veto",
                                                      "combined": "combined"}.get(att, att))
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Zero-day family recall (%)")
    axes[0][-1].legend(fontsize=7, loc="lower right")
    show(fig, f"F1_zero_day_recall_{ds_name}")
if len(E10):
    gg = E10[E10["attack"] == "tsupp"].groupby(["ds", "agg"])["rec_tgt"].mean().unstack("agg")
    gg = gg[_ord(gg.columns, ORDER)]
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    gg.plot.bar(ax=ax, color=[PALETTE.get(a, "#777777") for a in gg.columns], width=0.8)
    ax.set_ylabel("Recall of the targeted family (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", labelrotation=0)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    show(fig, "F4_targeted_suppression")
print("\nAll tables:", sorted(os.listdir(TAB_DIR)))
print("All figures:", sorted(os.listdir(FIG_DIR)))
print(f"Total wall time: {(time.time() - T_START) / 3600:.2f} h")
