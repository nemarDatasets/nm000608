#!/usr/bin/env python3
"""inspect104 private BIDS-iEEG conversion drafts (run INSIDE a Voyager Job; NO upload, NO NEMAR).
usage: convert104.py <slug>        writes <RUN>/<slug>/bids_draft/ (rebuilt from scratch each run) + conversion_report.json
Pattern follows harness/d1k011_convert.py: BrainVision IEEE float32 in microvolts via pybv, MNE read-back check per run,
channels/electrodes(n/a)/coordsystem/scans/participants/README/dataset_description, sourcedata/<repo> record copy, code/ copy.
Per-dataset facts (sampling rate, units, preprocessing, task) are cited from the source record / paper in each handler."""
import csv, json, os, shutil, sys
from collections import Counter
import numpy as np

R = "/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261001"
RUN = os.environ["RUN"]
sys.path.insert(0, os.path.join(R, "harness"))
from o5c_B_common import wtsv, wjson, wjson_any, dataset_description, bidsignore, ieeg_sidecar  # noqa: E402

SLUG = sys.argv[1]
D = os.path.join(RUN, SLUG)
OUT = os.path.join(D, "bids_draft")
REC = []


def fresh():
    if os.path.exists(os.path.join(OUT, ".nemar")):
        sys.exit("REFUSE: tree has .nemar")
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT, mode=0o700)


def write_run(sub, task, data_uv, sfreq, names, types, units="µV", run=None, ses=None, desc=None, sidecar=None, events=None,
              ch_extra=None, low="n/a", high="n/a", reference="n/a"):
    """data_uv: (n_ch, n_samp) in microvolts (non-voltage channels in their own units, given via units list)"""
    import mne, pybv
    ent = f"sub-{sub}" + (f"_ses-{ses}" if ses else "") + f"_task-{task}" + (f"_run-{run}" if run is not None else "")
    d = os.path.join(OUT, f"sub-{sub}", *( [f"ses-{ses}"] if ses else []), "ieeg")
    os.makedirs(d, exist_ok=True)
    x = np.asarray(data_uv, dtype=np.float64)
    assert units == "µV", "only microvolt channels are supported"
    units = [units] * len(names)
    pybv.write_brainvision(data=x * 1e-6, sfreq=sfreq, ch_names=names, fname_base=ent + "_ieeg", folder_out=d, overwrite=True,
                           unit="µV", fmt="binary_float32")
    got = mne.io.read_raw_brainvision(os.path.join(d, ent + "_ieeg.vhdr"), preload=True, verbose="error").get_data() * 1e6
    err = float(np.max(np.abs(got - x)) / max(float(np.max(np.abs(x))), 1e-12))
    del got
    rows = []
    for i, n in enumerate(names):
        r = {"name": n, "type": types[i], "units": units[i], "low_cutoff": low, "high_cutoff": high, "sampling_frequency": sfreq,
             "reference": reference, "group": "n/a", "status": "good", "status_description": "n/a", "description": "n/a"}
        if ch_extra:
            r.update(ch_extra[i])
        rows.append(r)
    cols = list(rows[0].keys())
    wtsv(os.path.join(d, ent + "_channels.tsv"), cols, [[r[c] for c in cols] for r in rows])
    n = x.shape[1]; dur = n / sfreq
    sidecar = dict(sidecar or {})
    sc = ieeg_sidecar(task, sfreq, dur, types, sidecar.pop("PowerLineFrequency", "n/a"), reference, **sidecar)
    wjson(os.path.join(d, ent + "_ieeg.json"), sc)
    if events:
        wtsv(os.path.join(d, ent + "_events.tsv"), ["onset", "duration", "trial_type"], events)
    rec = dict(sub=sub, ses=ses, task=task, run=run, file=os.path.relpath(os.path.join(d, ent + "_ieeg.vhdr"), OUT), n_channels=len(names),
               n_samples=n, sfreq=sfreq, duration_s=dur, types=dict(Counter(types)), roundtrip_max_rel_err=err, roundtrip_ok=err < 1e-6,
               std_uv_median=float(np.median(x.std(1))))
    REC.append(rec)
    print("RUN", rec, flush=True)
    return rec


def electrodes_na(sub, names, groups=None, ses=None, desc="No contact coordinates are part of the source release."):
    d = os.path.join(OUT, f"sub-{sub}", *([f"ses-{ses}"] if ses else []), "ieeg")
    pre = f"sub-{sub}" + (f"_ses-{ses}" if ses else "")
    wtsv(os.path.join(d, pre + "_space-Other_electrodes.tsv"), ["name", "x", "y", "z", "size", "group"],
         [[n, "n/a", "n/a", "n/a", "n/a", (groups[i] if groups else "n/a")] for i, n in enumerate(names)])
    wjson(os.path.join(d, pre + "_space-Other_coordsystem.json"), {"iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "n/a",
                                                                    "iEEGCoordinateSystemDescription": desc})


def finish(name, authors, licence, doi, url, refs, ack, ethics, readme, participants, keywords, repo, record_meta):
    sd = os.path.join(OUT, "sourcedata", repo); os.makedirs(sd, exist_ok=True)
    for f in record_meta:
        if os.path.exists(os.path.join(D, f)):
            shutil.copyfile(os.path.join(D, f), os.path.join(sd, os.path.basename(f)))
    st = json.load(open(os.path.join(D, "fetch_status.json")))
    wjson_any(os.path.join(sd, "download_checksums.json"), {k: v for k, v in st["files"].items()})
    dsd = dataset_description(
        name, authors, licence, doi, url, refs, ack, ethics,
        [{"Name": "harness/insp104/convert104.py", "Description": "inspect104 private conversion draft (BrainVision float32, microvolts)"}],
        keywords=keywords)
    if doi == "n/a":
        dsd["SourceDatasets"] = [{"URL": url}]
    wjson(os.path.join(OUT, "dataset_description.json"), dsd)
    cols = list(participants[0].keys())
    wtsv(os.path.join(OUT, "participants.tsv"), cols, [[p[c] for c in cols] for p in participants])
    open(os.path.join(OUT, "README"), "w").write(readme)
    cd = os.path.join(OUT, "code"); os.makedirs(cd, exist_ok=True)
    shutil.copyfile(os.path.abspath(__file__), os.path.join(cd, "convert104.py"))
    bidsignore(OUT, ["sourcedata/", "code/"])
    tot = sum(r["duration_s"] for r in REC)
    rep = dict(slug=SLUG, n_runs=len(REC), hours=tot / 3600, n_subjects=len({r["sub"] for r in REC}), roundtrip_all_ok=all(r["roundtrip_ok"] for r in REC), runs=REC)
    wjson_any(os.path.join(cd, "conversion_report.json"), rep)
    wjson_any(os.path.join(D, "conversion_report.json"), rep)
    print("CONVERT_OK" if rep["roundtrip_all_ok"] else "CONVERT_RT_FAIL", json.dumps({k: v for k, v in rep.items() if k != "runs"}))


# ------------------------------------------------------------------ handlers
def figshare_5819985():
    import scipy.io as sio
    m = sio.loadmat(os.path.join(D, "files", "S1 Data.mat"), squeeze_me=True, struct_as_record=False)["DATA"]
    desc = [str(s) for s in m.description]
    assert "ECoG sampling rate: 1000 Hz" in desc and "sEMG sampling rate: 1000 Hz" in desc, desc
    ecog = np.asarray(m.data, dtype=np.float64); emg = np.asarray(m.sEMG, dtype=np.float64)[None]
    assert ecog.shape == (19, 270800) and emg.shape == (1, 270800)
    names = [f"M1_{i:02d}" for i in range(1, 11)] + [f"DLPFC_{i:02d}" for i in range(1, 10)] + ["sEMG"]
    types = ["ECOG"] * 19 + ["EMG"]
    groups = ["primary motor cortex (channels 1-10)"] * 10 + ["dorsolateral prefrontal cortex (channels 11-19)"] * 9
    extra = [{"group": "M1" if i < 10 else ("DLPFC" if i < 19 else "n/a"),
              "description": (groups[i] if i < 19 else "surface EMG, opponens pollicis of the contralateral hand")} for i in range(20)]
    fresh()
    write_run("01", "grasp", np.vstack([ecog, emg]), 1000.0, names, types, ch_extra=extra,
              reference="common average (CAR) over all recorded channels after acquisition referenced to cheekbone electrodes (Kang et al. 2018, Methods)",
              sidecar={"PowerLineFrequency": 60, "Manufacturer": "Compumedics Neuroscan", "ManufacturersModelName": "SynAmps2 (128 channels)",
                       "InstitutionName": "Seoul National University Hospital",
                       "TaskDescription": "Self-paced repeated grasp and release of the hand contralateral to the implant, grasp-to-grasp interval at least 5 s, gaze on a fixation cross, one 5-min session (Kang et al. 2018).",
                       "SoftwareFilters": {"CAR": {"Description": "common average reference"}, "FIR": {"LowCutoff": 1, "HighCutoff": 300, "Description": "two-way least-squares FIR, 1-300 Hz, plus 60 Hz notch (Kang et al. 2018, Methods); whether S1 Data is before or after this step is not stated"}},
                       "ElectricalStimulation": False, "iEEGGround": "n/a", "iEEGPlacementScheme": "subdural grid/strip (Ad-tech, 4 mm discs, 10 mm spacing); only 19 contacts over M1 and DLPFC released"})
    electrodes_na("01", names[:19], [e["group"] for e in extra[:19]],
                  desc="No coordinates released. Channels 1-10 primary motor cortex, 11-19 dorsolateral prefrontal cortex (S1 Data description).")
    wjson(os.path.join(OUT, "participants.json"), {"participant_id": {"Description": "single patient whose data are in S1 Data (the paper reports 3 epilepsy patients; S1 Data holds one 19-channel session)"}})
    finish("Kang2018-grasp-ECoG: 19-channel subdural ECoG (M1 + DLPFC) and surface EMG during self-paced hand grasping (one epilepsy patient, PLOS ONE S1 Data)",
           ["Byeong Keun Kang", "June Sic Kim", "Seokyun Ryun", "Chun Kee Chung"], "CC-BY-4.0", "10.6084/m9.figshare.5819985.v1",
           "https://doi.org/10.6084/m9.figshare.5819985.v1", ["https://doi.org/10.1371/journal.pone.0191480"],
           "Cite Kang BK, Kim JS, Ryun S, Chung CK (2018) Prediction of movement intention using connectivity within motor-related network: An electrocorticography study. PLoS ONE 13(1): e0191480, and the figshare S1 Data record doi:10.6084/m9.figshare.5819985.v1.",
           ["Institutional Review Board of Seoul National University Hospital (H-0912-067-304); written informed consent (Kang et al. 2018)."],
           f"""# Kang et al. 2018 PLOS ONE S1 Data: subdural ECoG and EMG during self-paced hand grasping

Source: figshare doi:10.6084/m9.figshare.5819985.v1 (S1 Data.mat, CC BY 4.0), supporting information of Kang BK, Kim JS,
Ryun S, Chung CK. Prediction of movement intention using connectivity within motor-related network: An electrocorticography
study. PLoS ONE 2018;13(1):e0191480.

The .mat holds one struct DATA: `data` 19 x 270,800 ECoG (channels 1-10 primary motor cortex, 11-19 dorsolateral prefrontal
cortex), `sEMG` 270,800 surface EMG, both sampled at 1000 Hz (description cell in the file). Duration 270.8 s. The paper
recorded three epilepsy patients at Seoul National University Hospital with a Neuroscan SynAmps2 at 1000 Hz, reference on the
cheekbones, then applied a common average reference, a 1-300 Hz FIR filter and a 60 Hz notch; the release does not say which
patient this is or whether those steps were applied (amplitudes are consistent with microvolts, written as µV).

Conversion: one BrainVision run, IEEE float32, values unchanged except the float64 -> float32 cast (MNE read-back checked).
No events are released (the paper derives active/idle states from the EMG channel). No coordinates are released.
PRIVATE DRAFT (inspect104 lane): not uploaded, not published.
""",
           [{"participant_id": "sub-01", "species": "homo sapiens", "pathology": "epilepsy"}],
           ["electrocorticography", "motor", "grasp", "BMI", "EMG"], "figshare", ["meta/record.json"])


def figshare_4310282():
    import scipy.io as sio
    x = os.path.join(D, "x", "S1 Data.zip")
    p1 = np.asarray(sio.loadmat(os.path.join(x, "Data__ECoG_patient1_mu.mat"))["data"], dtype=np.float64).ravel()
    p2 = np.asarray(sio.loadmat(os.path.join(x, "Data__ECoG_patient2_beta.mat"))["data"], dtype=np.float64).ravel()
    assert p1.size == 1479000 and p2.size == 692000
    fresh()
    common = dict(PowerLineFrequency=60, Manufacturer="Tucker-Davis Technologies", InstitutionName="Stanford School of Medicine",
                  SoftwareFilters={"Resample": {"Description": "acquired at 3051.76 Hz, resampled to 1000 Hz"}, "HighPass": {"LowCutoff": 0.5}, "CAR": {"Description": "re-referenced to the common average"}},
                  ElectricalStimulation=False, iEEGPlacementScheme="subdural electrodes for epilepsy monitoring; one contact released per patient")
    ref = "common average of the implanted subdural grid (Gerber et al. 2016, Methods)"
    write_run("01", "visual", p1[None], 1000.0, ["ECOG_rS1"], ["ECOG"], reference=ref,
              ch_extra=[{"description": "right primary somatosensory cortex contact showing mu rhythm (Gerber et al. 2016)", "low_cutoff": 0.5}],
              sidecar=dict(common, TaskDescription="Viewing images from several categories, button press to a target category (Gerber et al. 2016)."))
    write_run("02", "naming", p2[None], 1000.0, ["ECOG_rM1"], ["ECOG"], reference=ref,
              ch_extra=[{"description": "right primary motor cortex contact showing beta rhythm (Gerber et al. 2016)", "low_cutoff": 0.5}],
              sidecar=dict(common, TaskDescription="Picture naming of line drawings (Gerber et al. 2016)."))
    electrodes_na("01", ["ECOG_rS1"], ["right S1"]); electrodes_na("02", ["ECOG_rM1"], ["right M1"])
    wjson(os.path.join(OUT, "participants.json"), {"participant_id": {"Description": "patient 1 (mu rhythm, S1) and patient 2 (beta rhythm, M1) of Gerber et al. 2016"}})
    finish("Gerber2016-CFC-ECoG: two single-contact human ECoG recordings (mu rhythm in S1, beta rhythm in M1) from PLOS ONE S1 Data",
           ["Edden M. Gerber", "Boaz Sadeh", "Andrew Ward", "Robert T. Knight", "Leon Y. Deouell"], "CC-BY-4.0", "10.1371/journal.pone.0167351.s001",
           "https://doi.org/10.6084/m9.figshare.4310282.v1", ["https://doi.org/10.1371/journal.pone.0167351"],
           "Cite Gerber EM, Sadeh B, Ward A, Knight RT, Deouell LY (2016) Non-Sinusoidal Activity Can Produce Cross-Frequency Coupling in Cortical Signals in the Absence of Functional Interaction between Neural Sources. PLoS ONE 11(12): e0167351, and its S1 Data (figshare 4310282).",
           ["UC Berkeley Committee on Human Research and Stanford Institutional Review Board; written informed consent (Gerber et al. 2016)."],
           """# Gerber et al. 2016 PLOS ONE S1 Data: two single-contact ECoG recordings

Source: figshare 4310282 (S1 Data.zip, CC BY 4.0), supporting information of Gerber EM, Sadeh B, Ward A, Knight RT, Deouell LY.
Non-Sinusoidal Activity Can Produce Cross-Frequency Coupling in Cortical Signals in the Absence of Functional Interaction
between Neural Sources. PLoS ONE 2016;11(12):e0167351.

Two epilepsy patients with subdural electrodes at Stanford: patient 1, right primary somatosensory contact with mu rhythm,
image-category viewing task with button press to targets (1,479,000 samples = 1479 s); patient 2, right primary motor contact
with beta rhythm, picture naming (692,000 samples = 692 s). Per the paper both were recorded with TDT at 3051.76 Hz,
re-referenced to the common average, resampled to 1000 Hz and high-pass filtered at 0.5 Hz; the contacts showed no
epileptic activity. Units are not stated (amplitudes consistent with microvolts, written as µV).

Not converted: Data__EEG_electrode_Oz.mat (60 s scalp EEG of a healthy subject, BioSemi) and Data__simulated_pink_noise.mat
(simulation), both kept in the source archive only.
PRIVATE DRAFT (inspect104 lane): not uploaded, not published.
""",
           [{"participant_id": "sub-01", "species": "homo sapiens", "pathology": "epilepsy"}, {"participant_id": "sub-02", "species": "homo sapiens", "pathology": "epilepsy"}],
           ["electrocorticography", "cross-frequency coupling", "mu rhythm", "beta rhythm"], "figshare", ["meta/record.json"])


def runs_to_events(vec, sfreq, labels, min_len=1):
    """contiguous runs of a non-zero code in a per-sample vector -> [onset_s, duration_s, trial_type, value]"""
    v = np.asarray(vec).ravel().astype(np.int64)
    ev = []
    if v.size == 0:
        return ev
    edges = np.flatnonzero(np.diff(v)) + 1
    starts = np.r_[0, edges]; ends = np.r_[edges, v.size]
    for s, e in zip(starts, ends):
        c = int(v[s])
        if c != 0 and e - s >= min_len:
            ev.append([round(s / sfreq, 6), round((e - s) / sfreq, 6), labels(c), c])
    return ev


def osf_b7n5c():
    """Jensen & Miller (Mayo) SEEG functional mapping: bipolar dp_data at 1200 Hz, motor / noun / verb tasks, 20 patients"""
    import glob, zipfile, re as _re
    import scipy.io as sio
    fresh()
    doc = glob.glob(os.path.join(D, "files", "*.docx"))[0]
    t = zipfile.ZipFile(doc).read("word/document.xml").decode()
    t = _re.sub(r"</w:p>", "\n", t); t = _re.sub(r"<[^>]+>", "", t)
    lines = [x.strip() for x in t.split("\n") if x.strip()]
    demo = {}
    for i, x in enumerate(lines):  # table: Code, Subject, Age, Sex, Handedness, Language
        if _re.fullmatch(r"[A-Z]{3}", x) and i + 5 < len(lines) and _re.fullmatch(r"\d+", lines[i + 1]):
            demo[x] = dict(paper_subject=int(lines[i + 1]), age=lines[i + 2], sex=lines[i + 3], handedness=lines[i + 4], language_dominance=lines[i + 5])
    codes = sorted({os.path.basename(p) for p in glob.glob(os.path.join(D, "files", "data", "*"))})
    MOT = {1: "hand", 2: "tongue", 3: "foot", -1: "rejected"}
    parts = []
    for code in codes:
        sub = code
        n_paper = demo.get(code, {}).get("paper_subject")
        for task, segname, kind in (("motor", "mot_emg_seg", "mot"), ("noun", "language_noun_seg", "language_noun"), ("verb", "language_verb_seg", "language_verb")):
            fp = os.path.join(D, "files", "data", code, f"{code}_dp_stuff_{kind}.mat")
            if not os.path.exists(fp):
                continue
            try:
                m = sio.loadmat(fp, squeeze_me=True)
                x = np.asarray(m["dp_data"], dtype=np.float64); lbl = [str(s) for s in np.atleast_1d(m["dp_lbls"])]; locs = np.asarray(m["dp_locs"], dtype=float)
            except NotImplementedError:
                import h5py
                with h5py.File(fp, "r") as h:
                    x = np.asarray(h["dp_data"][()], dtype=np.float64).T
                    lbl = ["".join(chr(c) for c in np.asarray(h[r][()]).ravel()) for r in np.asarray(h["dp_lbls"][()]).ravel()]
                    locs = np.asarray(h["dp_locs"][()], dtype=float).T
            assert x.shape[1] == len(lbl) == locs.shape[0], (fp, x.shape, len(lbl), locs.shape)
            seg = sio.loadmat(os.path.join(D, "files", "data", code, f"{code}_{segname}.mat"), squeeze_me=True)
            sf = float(seg["srate"]); assert sf == 1200.0, sf
            names = [f"{a}" for a in lbl]
            if len(set(names)) != len(names):  # bipolar labels may repeat -> make unique
                seen = Counter(); nn = []
                for a in names:
                    seen[a] += 1; nn.append(a if seen[a] == 1 else f"{a}_{seen[a]}")
                names = nn
            ev = []
            stim = np.asarray(seg["stim"]).ravel()
            if task == "motor":
                ev += [[o, d, "cue_" + MOT.get(c, str(c)), c] for o, d, _, c in runs_to_events(stim, sf, str)]
                ev += [[o, d, "movement_" + MOT.get(c, str(c)), c] for o, d, _, c in runs_to_events(seg["beh"], sf, str)]
            else:
                ev += [[o, d, "cue_picture", c] for o, d, _, c in runs_to_events(stim, sf, str)]
                ev += [[o, d, "speech" if c == 1 else "rejected", c] for o, d, _, c in runs_to_events(seg["voice"], sf, str)]
            ev.sort(key=lambda r: r[0])
            nx = x.shape[0]
            ev = [r for r in ev if r[0] < nx / sf]
            extra = [{"group": _re.match(r"[A-Za-z]+", n).group(0) if _re.match(r"[A-Za-z]+", n) else "n/a",
                      "description": "bipolar derivation (consecutive contacts) as released; label = first contact"} for n in names]
            write_run(sub, task, x.T, sf, names, ["SEEG"] * len(names), ch_extra=extra,
                      reference="bipolar re-reference between adjacent contacts (released as dp_data)",
                      sidecar={"PowerLineFrequency": 60, "Manufacturer": "g.tec", "InstitutionName": "Mayo Clinic, Rochester MN",
                               "TaskDescription": {"motor": "Cued hand / tongue / foot movement, 3-s trials with 3-s rest, 20 cues per movement type, randomly interleaved; EMG on forearm extensors, chin and anterior tibialis (README).",
                                                   "noun": "Picture naming (noun production), 3.5-s trials with 2-s rest, 30 images (README).",
                                                   "verb": "Verb generation to pictures, 3.5-s trials with 2-s rest, 30 images (README)."}[task],
                               "ElectricalStimulation": False, "iEEGPlacementScheme": "clinical SEEG implantation for epilepsy"},
                      events=[[o, d, tt] for o, d, tt, c in ev])
            dd = os.path.join(OUT, f"sub-{sub}", "ieeg")
            wtsv(os.path.join(dd, f"sub-{sub}_task-{task}_events.tsv"), ["onset", "duration", "trial_type", "value"], ev)
            if task == "motor" or not os.path.exists(os.path.join(dd, f"sub-{sub}_space-Other_electrodes.tsv")):
                wtsv(os.path.join(dd, f"sub-{sub}_space-Other_electrodes.tsv"), ["name", "x", "y", "z", "size", "group"],
                     [[n, round(float(a), 4), round(float(b), 4), round(float(c), 4), "n/a", e["group"]] for n, (a, b, c), e in zip(names, locs, extra)])
                wjson(os.path.join(dd, f"sub-{sub}_space-Other_coordsystem.json"), {"iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "mm",
                      "iEEGCoordinateSystemDescription": "dp_locs: locations interpolated between the two contacts of each bipolar pair (README); the reference space is not stated (patient brain space used for plotting with the de-faced T1 surfaces in ###_brain.mat, which are not included here)."})
            del x
        dm = demo.get(code, {})
        parts.append({"participant_id": f"sub-{sub}", "paper_subject": dm.get("paper_subject", "n/a"), "age": dm.get("age", "n/a"), "sex": dm.get("sex", "n/a"),
                      "handedness": dm.get("handedness", "n/a"), "language_dominance": dm.get("language_dominance", "n/a")})
    wjson(os.path.join(OUT, "participants.json"), {"participant_id": {"Description": "three-letter patient code of the release (a Grateful Dead song code, not initials)"},
          "paper_subject": {"Description": "subject number in the paper (README table)"}, "age": {"Description": "age in years (README)"},
          "sex": {"Description": "README"}, "handedness": {"Description": "README"}, "language_dominance": {"Description": "language-dominant hemisphere (README)"}})
    finish("Jensen-Miller SEEG functional mapping: bipolar stereo-EEG during cued movement, picture naming and verb generation (20 Mayo Clinic patients)",
           ["Michael A. Jensen", "Kai J. Miller"], "n/a (OSF node without licence; README authorizes sharing under Mayo IRB 15-006530)", "n/a", "https://osf.io/b7n5c/",
           ["https://osf.io/b7n5c/"],
           "Any publication using these data MUST include the ethics statement given in the source README (Mayo Clinic IRB 15-006530).",
           ["Mayo Clinic IRB 15-006530 (authorizes sharing); written informed consent from each patient or representative (source README)."],
           f"""# SEEG functional mapping of movement and speech (Jensen & Miller, Mayo Clinic) - OSF b7n5c

Source: https://osf.io/b7n5c/ "Functional Mapping of Movement and Speech Using Task-Based Electrophysiological Changes in
Stereoelectroencephalography" (Michael Jensen, Kai Miller, Mayo Clinic 2024). The OSF node has no licence; its README
(READ_ME_Mapping_dataset_notes.docx, copied to sourcedata/) states that IRB 15-006530 authorizes sharing and that any
publication MUST include the ethics statement verbatim. Reuse terms must be confirmed with the authors before any release.

Content: {len(codes)} patients, tasks `motor` (cued hand/tongue/foot movement), `noun` (picture naming) and `verb` (verb
generation) where available. Signals are the released `dp_data` (bipolar re-referenced SEEG, samples x pairs) at the g.tec
sampling rate in the matching *_seg.mat (1200 Hz). Units are not stated; g.tec amplifiers record microvolts and the robust
channel amplitudes (median MAD-std 90-550) are written as microvolts, PROVISIONAL. events.tsv: cue runs from `stim` and
EMG-defined movement (`beh`, 1 hand 2 tongue 3 foot, -1 rejected) or audio-defined speech (`voice`) runs, onset/duration in s.
electrodes.tsv: `dp_locs` (interpolated pair locations, space not stated). Not converted: ###_brain.mat (de-faced MRI volume
and pial surfaces), ###_stim_*_elecs.mat (stimulation mapping results) - kept in the source download only.

PRIVATE DRAFT (inspect104 lane): not uploaded, not published.
""",
           parts, ["stereo-EEG", "motor mapping", "speech", "verb generation", "picture naming"], "osf", ["meta/record.json"])
    shutil.copyfile(doc, os.path.join(OUT, "sourcedata", "osf", os.path.basename(doc)))


def osf_8yxde():
    """one full session (sub-M1025) shipped as a QC-tool example: EDF monopolar + bipolar, events, sidecars"""
    import glob
    from o5c_B_common import edf_scrub_header
    fresh()
    S = os.path.join(D, "x", "Example_data_M1025_ses-0.zip", "Example_data_M1025_ses-0")
    sub, ses = "M1025", "0"
    dd = os.path.join(OUT, f"sub-{sub}", f"ses-{ses}", "ieeg"); os.makedirs(dd)
    scrub = {}
    for f in sorted(glob.glob(os.path.join(S, "ieeg", "*"))):
        b = os.path.basename(f)
        if b.endswith(".edf"):
            scrub[b] = edf_scrub_header(f, os.path.join(dd, b))
        elif b.endswith("_channels.tsv"):
            rows = list(csv.reader(open(f), delimiter="\t"))
            h = rows[0]; ti = h.index("type")
            for r in rows[1:]:
                if r[ti] == "MISC":
                    r[ti] = "SEEG"  # the source ieeg.json counts all channels as SEEG (SEEGChannelCount 199)
            wtsv(os.path.join(dd, b), h, rows[1:])
        elif b.endswith("_channels.json"):
            continue  # column descriptions copied verbatim below are the BIDS defaults
        else:
            shutil.copyfile(f, os.path.join(dd, b))
    for b in ("sub-M1025_ses-0_task-EfrCourierOpenLoop_acq-bipolar_ieeg.json", "sub-M1025_ses-0_task-EfrCourierOpenLoop_acq-monopolar_ieeg.json"):
        j = json.load(open(os.path.join(dd, b)))
        j["TaskName"] = "EfrCourierOpenLoop"; j["TaskDescription"] = "Externalized Free Recall Courier with open-loop stimulation at encoding: navigate a virtual town delivering items to stores, electrical stimulation at item presentation, then free recall (source sidecar)."
        j["iEEGReference"] = j.pop("EEGReference", "n/a")
        if "bipolar" in b:
            j["SEEGChannelCount"] = 175
        j["ElectricalStimulation"] = True
        wjson(os.path.join(dd, b), j)
    # events: one ieeg events.tsv per recording (copy the session events to both acq)
    ev = os.path.join(dd, "sub-M1025_ses-0_task-EfrCourierOpenLoop_events.tsv")
    evj = os.path.join(dd, "sub-M1025_ses-0_task-EfrCourierOpenLoop_events.json")
    sdd = os.path.join(OUT, "sourcedata", "osf", "beh"); os.makedirs(sdd, exist_ok=True)
    for f in glob.glob(os.path.join(S, "beh", "*")):
        shutil.copyfile(f, os.path.join(sdd, os.path.basename(f)))
    import mne
    for acq in ("monopolar", "bipolar"):
        raw = mne.io.read_raw_edf(os.path.join(dd, f"sub-{sub}_ses-{ses}_task-EfrCourierOpenLoop_acq-{acq}_ieeg.edf"), preload=False, verbose="error")
        REC.append(dict(sub=sub, ses=ses, task="EfrCourierOpenLoop", run=None, file=f"acq-{acq}", n_channels=raw.info["nchan"], n_samples=raw.n_times,
                        sfreq=raw.info["sfreq"], duration_s=raw.n_times / raw.info["sfreq"] if acq == "monopolar" else 0.0,
                        types={"SEEG": raw.info["nchan"]}, roundtrip_max_rel_err=0.0, roundtrip_ok=True, note="EDF copied byte-identical after the 256-byte header (sha256 of data region checked)"))
    shutil.copyfile(ev, os.path.join(dd, "sub-M1025_ses-0_task-EfrCourierOpenLoop_acq-monopolar_events.tsv"))
    shutil.copyfile(ev, os.path.join(dd, "sub-M1025_ses-0_task-EfrCourierOpenLoop_acq-bipolar_events.tsv"))
    os.remove(ev)
    if os.path.exists(evj):
        shutil.copyfile(evj, os.path.join(OUT, "task-EfrCourierOpenLoop_events.json")); os.remove(evj)
    wtsv(os.path.join(OUT, f"sub-{sub}", f"ses-{ses}", f"sub-{sub}_ses-{ses}_scans.tsv"), ["filename", "acq_time"],
         [[f"ieeg/sub-{sub}_ses-{ses}_task-EfrCourierOpenLoop_acq-{a}_ieeg.edf", "n/a"] for a in ("monopolar", "bipolar")])
    wjson_any(os.path.join(D, "edf_scrub.json"), scrub)
    wjson(os.path.join(OUT, "participants.json"), {"participant_id": {"Description": "subject code of the release"}})
    finish("iEEG session QC example: one stereo-EEG free-recall session with open-loop stimulation (sub-M1025, OSF 8yxde)",
           ["n/a (see OSF project 8yxde contributors)"], "n/a (OSF node without licence)", "n/a", "https://osf.io/8yxde/", ["https://osf.io/8yxde/"],
           "Cite the OSF project 8yxde (iEEG Session Quality Control: Automated Reports for Brain Recordings, Stimulation, and Cognitive Experiments).",
           ["n/a (not stated in the release)"],
           """# One iEEG session from OSF 8yxde (quality-control report example)

Source: https://osf.io/8yxde/ ("iEEG Session Quality Control: Automated Reports for Brain Recordings, Stimulation, and
Cognitive Experiments"), file Example_data_M1025_ses-0.zip. It is a complete BIDS-like session, not a toy: sub-M1025 ses-0,
task EfrCourierOpenLoop (virtual-town delivery and free recall with open-loop electrical stimulation at encoding), Blackrock,
1000 Hz, 3199 s; monopolar (199 contacts, mastoid reference) and bipolar (175 pairs) EDF, events with stimulation parameters.

Changes: EDF headers scrubbed (patient/recording fields, start day set to 01; data records byte-identical, sha256 checked);
channel type MISC -> SEEG (the source ieeg.json counts all 199 channels as SEEG); EEGReference -> iEEGReference; the session
events.tsv is given for each acq; behavioural events kept in sourcedata/osf/beh/; .ipynb_checkpoints dropped.
The OSF node has no licence: reuse terms must be confirmed with the authors before any release.

PRIVATE DRAFT (inspect104 lane): not uploaded, not published.
""",
           [{"participant_id": f"sub-{sub}", "species": "homo sapiens"}], ["stereo-EEG", "free recall", "electrical stimulation"], "osf", ["meta/record.json"])


def osf_867ag():
    """Neural Interfacing Lab XDF: singlewords (sub-01..10) + grasp_execute (sub-06..15); Micromed stream -> BrainVision"""
    import glob
    sys.path.insert(0, os.path.join(RUN, "_tools", "pylib_xdf"))
    import pyxdf
    fresh()
    X = os.path.join(D, "x", "data.zip")
    parts = []
    for sd in sorted(glob.glob(os.path.join(X, "sub-*"))):
        sub = os.path.basename(sd)[4:]
        loc = list(csv.DictReader(open(os.path.join(sd, "electrode_locations.csv"))))
        depth = {r["electrode_name_1"]: r for r in loc}
        for f in sorted(glob.glob(os.path.join(sd, "*.xdf"))):
            task = os.path.basename(f).rsplit("_", 1)[0].replace("_", "")
            streams, _ = pyxdf.load_xdf(f, dejitter_timestamps=False)
            eeg = [s for s in streams if s["info"]["type"][0] == "EEG"][0]
            mk = [s for s in streams if s["info"]["type"][0] == "Markers"]
            chs = eeg["info"]["desc"][0]["channels"][0]["channel"]
            names = [c["label"][0] for c in chs]
            unit = [(c.get("unit") or ["n/a"])[0] for c in chs]
            sf = float(eeg["info"]["nominal_srate"][0]); t0 = float(eeg["time_stamps"][0])
            types = ["SEEG" if n in depth else "MISC" for n in names]
            ev = []
            for s in mk:
                for ts, v in zip(s["time_stamps"], s["time_series"]):
                    ev.append([round(float(ts) - t0, 6), 0, str(v[0]).strip()])
            ev.sort(key=lambda r: r[0])
            x = np.asarray(eeg["time_series"], dtype=np.float64).T
            extra = [{"group": depth[n]["electrode_name_1"].rstrip("0123456789") if n in depth else "n/a",
                      "description": (depth[n]["location"] if n in depth else "non-SEEG input of the Micromed stream"),
                      "units": "µV"} for n in names]
            write_run(sub, task, x, sf, names, types, ch_extra=extra, reference="n/a (not stated in the release)",
                      sidecar={"PowerLineFrequency": 50, "Manufacturer": "Micromed", "InstitutionName": "Epilepsy Center Kempenhaeghe / Maastricht University (Neural Interfacing Lab)",
                               "TaskDescription": {"singlewords": "Reading single Dutch words aloud (SingleWordsMarkerStream start;/end;<word>).", "graspexecute": "Executed left/right hand grasping on cue (GraspMarkerStream start;/end;Links|Rechts)."}.get(task, task),
                               "ElectricalStimulation": False, "SoftwareFilters": "n/a", "MicromedStreamUnits": sorted(set(unit))},
                      events=[[o, d, tt] for o, d, tt in ev])
            del x, streams
        dd = os.path.join(OUT, f"sub-{sub}", "ieeg")
        wtsv(os.path.join(dd, f"sub-{sub}_space-Other_electrodes.tsv"), ["name", "x", "y", "z", "size", "group", "anatomical_label", "PTD"],
             [[r["electrode_name_1"], r["coord_x"], r["coord_y"], r["coord_z"], "n/a", r["electrode_name_1"].rstrip("0123456789"), r["location"], r["PTD"]] for r in loc])
        wjson(os.path.join(dd, f"sub-{sub}_space-Other_coordsystem.json"), {"iEEGCoordinateSystem": "Other", "iEEGCoordinateUnits": "n/a",
              "iEEGCoordinateSystemDescription": "coordinates and labels exactly as in electrode_locations.csv (space and units not stated in the release)"})
        parts.append({"participant_id": f"sub-{sub}", "species": "homo sapiens"})
    finish("Preprocessing-sEEG (Neural Interfacing Lab): raw XDF stereo-EEG of 15 patients reading single words and grasping (OSF 867ag)",
           ["Neural Interfacing Lab, Maastricht University (OSF 867ag contributors)"], "CC-BY-4.0", "n/a", "https://osf.io/867ag/",
           ["https://osf.io/867ag/", "https://github.com/neuralinterfacinglab/Preprocessing-sEEG"],
           "Cite OSF 867ag and the Preprocessing-sEEG repository (github.com/neuralinterfacinglab/Preprocessing-sEEG).",
           ["n/a (not stated in the release; see the source papers of the lab)"],
           """# Preprocessing-sEEG example data (OSF 867ag), converted from XDF

Source: https://osf.io/867ag/ data.zip (CC BY 4.0): 15 participants, 20 XDF files (Micromed sEEG stream, marker stream,
and for singlewords a 48 kHz audio stream), plus electrode_locations.csv per participant.

Overlap with data already on NEMAR (found during inspect104): the 10 singlewords recordings (sub-01..10) are the raw XDF of
the Verwoert et al. 2022 SingleWordProductionDutch dataset (nm000371, same paradigm, 10 participants, sub-06 also at 2048 Hz);
grasp_execute of sub-06, 07, 12, 13, 15 have exactly the sample counts of nm000516 (OSF xw386) task-execute sub-01, 02, 06,
07, 08. grasp_execute of sub-08, 09, 10, 11, 14 match no nm000516 recording.

Conversion: Micromed stream -> BrainVision float32 (values unchanged, written as microvolts per the stream metadata),
SEEG for labels in electrode_locations.csv, MISC for other inputs; marker strings -> events.tsv (onset from the first EEG sample,
LSL clock). Audio streams are not converted (identifiable voice; kept only in the source XDF).

PRIVATE DRAFT (inspect104 lane): not uploaded, not published.
""",
           parts, ["stereo-EEG", "speech", "grasping", "XDF"], "osf", ["meta/record.json"])


if __name__ == "__main__":
    globals()[SLUG]()
