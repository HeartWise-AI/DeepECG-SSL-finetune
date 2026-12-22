"""Occlusion look-alikes from MHI angiograms: LBBB, paced, myocarditis, pericarditis, Takotsubo. Test patients are never used.

ECG: last one in the 24 h before the angiogram (all of them in 24 h for urgent LBBB/paced without occlusion).
Without a label in acs_v6, "no occlusion" needs: angiogram fields present, no thrombus, no PCI, no occlusion, all stenoses < 70%.
Diagnoses written as possible, to rule out, or past are left out. Patients get a fold (0-2) for held-out scoring.
Usage: build_lookalikes.py WORK_DIR OUT_DIR   (WORK_DIR: linked tables; contains patient identifiers)
"""

import re
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CATH = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2025_STUDY_LEVEL.parquet"
HOSP = "/media/data1/datasets/Hospitalizations_PDF/processed_dataset_2026/merged_df_2019to2026_processed_v3.parquet"
ACS = "/media/data1/datasets/DeepECG/acs_v6_final_labels.csv"
DX = dict(
    takotsubo=r"ta[kc]o[ -]?tsubo|stress cardiomyopath|cardiomyopathie (?:de|du) stress|cmp de stress",
    myocarditis=r"myo[ -]?p[ée]ricardit|p[ée]ri[ -]?myocardit|myocardit",
    pericarditis=r"(?<!myo)(?<!myo-)(?<!myo )p[ée]ricardit",
)
DOUBT = r"\?|possib|\bvs\b|versus|[ée]liminer|exclu|exclude|suspect|soup[çc]on|sugg[ée]r[ée]e|consid[ée]r|diff[ée]rentiel|\bddx\b"
DOUBT += r"|r/o|rule out|\bpas (?:d|classique)|\bsans\b|\bno \b|ant[ée]c[ée]dent|\batcd\b|history|ancien|r[ée]cent|s[ée]quelle|biopsie|selon|peut "


def key(s):
    return s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip().str.lstrip("0")


def stated(text, rx):
    """True when the diagnosis is named at least once with no doubt or past-history word around it."""
    return any(
        not re.search(DOUBT, text[max(0, g.start() - 45) : g.end() + 30], re.I) for g in re.finditer(rx, text, re.I)
    )


def main(work, out):
    n = pq.ParquetFile(CATH).schema.names
    seg = {k: [c for c in n if c.endswith("_" + k)] for k in ("stenosis", "thrombus", "pcidone", "cto")}
    a = pd.read_parquet(CATH, columns=["EXAMEN_ID"] + sum(seg.values(), []))
    num = a.drop(columns="EXAMEN_ID").apply(pd.to_numeric, errors="coerce")
    clean = num[seg["stenosis"]].notna().any(axis=1) & ~(num[seg["stenosis"]] >= 70).any(axis=1)
    for k in ("thrombus", "pcidone", "cto"):
        clean &= ~(num[seg[k]] > 0).any(axis=1)
    clean = pd.Series(clean.to_numpy(), key(a.EXAMEN_ID))
    c = pd.read_parquet(work + "/cath_flags.parquet", columns=["ex", "mrn", "StudyDate", "Urgency", "txt", "is_test"])
    c["t"] = pd.to_datetime(c.StudyDate, errors="coerce")
    c = c[c.t.notna() & (c.t.dt.strftime("%H%M%S") != "000000")]
    when = c[["ex", "t"]]
    c = c[~c.is_test].copy()
    h = pd.read_parquet(
        HOSP,
        columns=["medical_record_number", "admission_date", "discharge_date", "admission_diagnosis", "other_diagnoses"],
    )
    h["mrn"], h["a"], h["d"] = (
        key(h.medical_record_number),
        pd.to_datetime(h.admission_date, errors="coerce"),
        pd.to_datetime(h.discharge_date, errors="coerce"),
    )
    h["dx"] = h.admission_diagnosis.fillna("").astype(str) + " ; " + h.other_diagnoses.fillna("").astype(str)
    q = c[["ex", "mrn", "t"]].merge(h[["mrn", "a", "d", "dx"]], on="mrn")
    day = pd.Timedelta(days=1)
    q = q[(q.t >= q.a - day) & (q.t <= q.d + day)].drop_duplicates("ex").set_index("ex").dx
    c["dx"] = c.ex.map(q).fillna("")
    j = pd.read_parquet(work + "/acs_linked.parquet").merge(when, on="ex", how="left")
    j["h"] = (j.t - j.t_ecg).dt.total_seconds() / 3600
    j["last"] = j.h == j[j.h > 0].groupby("ex").h.transform("min").reindex(j.index)
    m = pd.read_parquet(work + "/muse_linked.parquet", columns=["mrn", "t_ecg", "base", "npy_path"])
    lab = j.drop_duplicates("ex").set_index("ex")
    test = set(j.mrn[j.Split == "test"])
    R, taken = [], set()
    for g, rx in DX.items():
        for src in ("txt", "dx"):
            c[src + "_s"] = [stated(x, rx) for x in c[src]]
        e = c[(c.txt_s | c.dx_s) & ~c.ex.isin(taken) & ~c.mrn.isin(test)].copy()
        known = e.ex.isin(lab.index)
        ok = np.where(
            known, (e.ex.map(lab.ACS) == 0) & (e.ex.map(lab.excluded_any).fillna(0) == 0), e.ex.map(clean).fillna(False)
        )
        print(
            f"{g}: stated {len(e)}, in acs_v6 {int(known.sum())}; no occlusion {int(ok.sum())} (of them outside acs_v6 {int((ok.astype(bool) & ~known).sum())})"
        )
        e = e[ok.astype(bool)]
        taken |= set(e.ex)
        w = e[["ex", "mrn", "t", "Urgency", "txt_s", "dx_s"]].merge(m, on="mrn")
        w["h"] = (w.t - w.t_ecg).dt.total_seconds() / 3600
        w = w[(w.h > 0) & (w.h <= 24)].sort_values("h").drop_duplicates("ex")
        R.append(
            w.assign(
                grp=g, ACS=0.0, source=np.where(w.txt_s & w.dx_s, "both", np.where(w.txt_s, "angiogram", "discharge"))
            )
        )
    for g, f in (("lbbb", "excl_lbbb"), ("paced", "excl_vent_paced")):
        x = j[
            (j[f] == 1)
            & (j.excl_cabg == 0)
            & (j.excl_graft_only_pci == 0)
            & (j.excl_noncoronary == 0)
            & (j.Split != "test")
            & (j.h > 0)
            & (j.h <= 24)
        ]
        x = x[x["last"] | ((x.ACS == 0) & (x.Urgency == "Urgent"))]
        x = x.merge(m[["base", "npy_path"]], on="base")
        R.append(x.assign(grp=g, source="acs_v6"))
    r = pd.concat(R).drop_duplicates("base").reset_index(drop=True)
    r = r[~r.mrn.isin(test)].reset_index(drop=True)
    A = j[j.in_database_A == 1]
    r["in_A"] = r.base.isin(A.base)
    A = A[A.Split != "test"]
    val = set(j.mrn[j.Split == "val"])
    p = np.array(sorted(set(r.mrn)))
    fold = dict(zip(np.random.default_rng(0).permutation(p), np.arange(len(p)) % 3))
    r["Split"] = np.where(r.mrn.isin(val), "val", "train")
    r["fold"] = r.mrn.map(fold)
    for k in ("ACCO", "LAD", "RCA", "LCX", "Left_Main", "anyvessel"):
        r[k] = r[k].fillna(0) if k in r else 0
    r = r[
        [
            "base",
            "npy_path",
            "ex",
            "mrn",
            "grp",
            "source",
            "Urgency",
            "h",
            "Split",
            "fold",
            "in_A",
            "ACS",
            "ACCO",
            "LAD",
            "RCA",
            "LCX",
            "Left_Main",
            "anyvessel",
        ]
    ]
    r.to_parquet(out + "/lookalikes.parquet")
    A = A.assign(keep=(A.ACS == 0) | (A["last"] & (A.h <= 24)), fold=A.mrn.map(fold).fillna(-1).astype(int))
    A[["base", "Split", "ACS", "h", "last", "keep", "fold"]].to_parquet(out + "/database_A_timing.parquet")
    print(r.groupby(["grp", "Urgency", "ACS"]).size().unstack(fill_value=0).to_string())
    print(
        r.groupby(["grp", "Split"])
        .agg(ecg=("base", "size"), patients=("mrn", "nunique"), already_in_A=("in_A", "sum"))
        .to_string()
    )
    print("Database A occlusion ECGs kept", A[A.ACS == 1].groupby("Split").keep.agg(["sum", "size"]).to_dict("index"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
