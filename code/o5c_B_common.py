"""o5c lane B (figshare + zenodo) shared helpers, run inside Voyager Jobs. Builds on b3w3_common / b2zen_common.
EDF header + annotation parsing (byte level, no decoding of signal data), verbatim copies with sha256, EDF header scrub
(patient/recording identification fields + day -> 01) that leaves every data record byte-identical, channels.tsv writer,
electrodes n/a writer, dataset_description / README helpers, report writer."""
import csv, datetime, hashlib, json, os, re, shutil, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from b3w3_common import wtsv, wjson, write_vhdr, sha256_file, add_electrodes_na  # noqa: F401,E402

R = os.environ.get("R", "/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261005")
OPEN500 = os.path.join(R, "work", "open500")
WORKB = os.path.join(R, "work", "o5c_B")
CH_COLS = ["name", "type", "units", "low_cutoff", "high_cutoff", "sampling_frequency", "reference", "group", "status", "status_description", "description"]


def src_dir(cid):
    return os.path.join(OPEN500, cid)


def out_dir(cid):
    return os.path.join(WORKB, cid, "bids")


def rep_dir(cid):
    d = os.path.join(WORKB, cid, "reports"); os.makedirs(d, exist_ok=True); return d


def fresh_out(cid):
    o = out_dir(cid)
    if os.path.exists(os.path.join(o, ".nemar", "config.json")):
        raise SystemExit(f"REFUSE: {o} already has .nemar (uploaded tree)")
    if os.path.isdir(o):
        shutil.rmtree(o)
    os.makedirs(o)
    return o


def copy_verbatim(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst); os.chmod(dst, 0o644)
    h = sha256_file(dst)
    return {"src": src, "dst": dst, "bytes": os.path.getsize(dst), "sha256": h, "sha256_src": sha256_file(src), "identical": h == sha256_file(src)}


# ---------------------------------------------------------------- EDF / BDF
def edf_header(p):
    """Parse the fixed + signal headers of an EDF/EDF+/BDF file (bytes only)."""
    with open(p, "rb") as f:
        h = f.read(256)
        ns = int(h[252:256])
        rest = f.read(ns * 256)
    bdf = h[0] == 0xFF
    d = {"bdf": bdf, "patient": h[8:88].decode("latin-1").strip(), "recording": h[88:168].decode("latin-1").strip(),
         "startdate": h[168:176].decode("latin-1"), "starttime": h[176:184].decode("latin-1"), "hdr_bytes": int(h[184:192]),
         "reserved": h[192:236].decode("latin-1").strip(), "n_records": int(h[236:244]), "rec_dur": float(h[244:252]), "ns": ns}
    def col(o, w):
        return [rest[o + i * w:o + (i + 1) * w].decode("latin-1").strip() for i in range(ns)]
    o = 0
    d["labels"] = col(o, 16); o += 16 * ns
    d["transducer"] = col(o, 80); o += 80 * ns
    d["units"] = col(o, 8); o += 8 * ns
    d["pmin"] = [float(x) if x else None for x in col(o, 8)]; o += 8 * ns
    d["pmax"] = [float(x) if x else None for x in col(o, 8)]; o += 8 * ns
    d["dmin"] = [int(float(x)) if x else None for x in col(o, 8)]; o += 8 * ns
    d["dmax"] = [int(float(x)) if x else None for x in col(o, 8)]; o += 8 * ns
    d["prefilter"] = col(o, 80); o += 80 * ns
    d["nsamp"] = [int(x) for x in col(o, 8)]
    d["bytes_per_sample"] = 3 if bdf else 2
    d["record_bytes"] = sum(d["nsamp"]) * d["bytes_per_sample"]
    d["duration_s"] = d["n_records"] * d["rec_dur"]
    d["file_bytes"] = os.path.getsize(p)
    d["expected_bytes"] = d["hdr_bytes"] + d["n_records"] * d["record_bytes"]
    d["sfreq"] = [n / d["rec_dur"] if d["rec_dur"] else None for n in d["nsamp"]]
    return d


def edf_annotations(p, hdr=None, encoding=None):
    """Return list of (onset_s, duration_s or None, text) from every 'EDF Annotations'/'BDF Annotations' signal, decoded as UTF-8
    (fallback latin-1). Also returns the per-record time-keeping onsets (first TAL of each record)."""
    hdr = hdr or edf_header(p)
    idx = [i for i, l in enumerate(hdr["labels"]) if l.upper() in ("EDF ANNOTATIONS", "BDF ANNOTATIONS")]
    if not idx:
        return [], []
    bps = hdr["bytes_per_sample"]
    offs = np.cumsum([0] + [n * bps for n in hdr["nsamp"]])
    out, rec_onsets = [], []
    with open(p, "rb") as f:
        f.seek(hdr["hdr_bytes"])
        for r in range(hdr["n_records"]):
            rec = f.read(hdr["record_bytes"])
            if len(rec) < hdr["record_bytes"]:
                break
            for k, i in enumerate(idx):
                chunk = rec[offs[i]:offs[i + 1]]
                tals = [t for t in chunk.split(b"\x00") if t]
                for j, tal in enumerate(tals):
                    parts = tal.split(b"\x14")
                    ons = parts[0]
                    dur = None
                    if b"\x15" in ons:
                        ons, dur = ons.split(b"\x15", 1)
                    try:
                        onset = float(ons.decode("ascii"))
                    except Exception:
                        continue
                    duration = float(dur) if dur else None
                    texts = [t for t in parts[1:] if t]
                    if k == 0 and j == 0 and not texts:
                        rec_onsets.append(onset)
                        continue
                    for t in texts:
                        try:
                            s = t.decode("utf-8")
                        except UnicodeDecodeError:
                            s = t.decode(encoding or "latin-1", "replace")
                        out.append((onset, duration, s))
    return out, rec_onsets


def edf_identifiers_safe(patient, recording):
    """Conservative placeholder check for an EDF+ patient/recording header field pair, patched
    2026-10-12 after nm000472 (src-generic-12): the previous check in o5c_B_conv_generic12.py
    used a hand-written regex that assumed any 'patient_<digits>' code and the literal word
    'name' were safe placeholders, so it skipped scrubbing. NEMAR's own identifier-scan does
    not special-case either: its stopword list for the patient.code/patient.name slots does
    NOT include 'name' (unlike the generic free-text check), so a literal 'name' placeholder
    is flagged as an identifying name; and a digit/underscore code such as 'patient_2_3_17'
    can itself be mis-read as a day/month/year date by the scanner's date-candidate regex
    (independent of whether the real birthdate slot is already anonymised). nm000472's header
    had both: a 'patient_<n>_<n>_<n>'-style code (flagged as a birthdate pattern) and a literal
    'name' token (flagged as a name), while the actual birthdate slot was already a correctly
    anonymised '01-JAN-yyyy'; NEMAR's identifier screen still blocked the deposit
    (edf-patient-birthdate x1, edf-patient-name x1).
    Treat ONLY the literal token 'X' as a safe code/sex/name placeholder (never another word,
    however placeholder-looking); treat a birthdate as safe when it is 'X' or year-only
    (day=01, month=JAN); treat a non-annexed digit/underscore code as UNSAFE by default (it may
    itself read as a date) rather than assuming any 'prefix_digits' shape is harmless.
    Returns (safe: bool, reason: str) for the conversion report; never prints the fields."""
    toks = patient.split()
    if len(toks) != 4 or toks[1].upper() not in ("M", "F", "X"):
        return False, f"patient field is not the standard 4-token EDF+ shape ({len(toks)} tokens)"
    code, sex, birth, name = toks
    if code != "X":
        return False, "code subfield is not the literal placeholder 'X' (a digit/underscore code can itself read as a date)"
    if name != "X":
        return False, "name subfield is not the literal placeholder 'X' (other placeholder-looking words, e.g. 'name', are not treated as safe by NEMAR's scanner)"
    m = re.fullmatch(r"(\d{2})-([A-Z]{3})-(\d{4})", birth)
    if not (birth == "X" or (m and m.group(1) == "01" and m.group(2) == "JAN")):
        return False, "birthdate subfield is not 'X' or a year-only 01-JAN-yyyy shape"
    rtoks = recording.split()
    if rtoks and rtoks[0].lower() == "startdate":
        if len(rtoks) >= 2:
            rd = rtoks[1]
            rm = re.fullmatch(r"(\d{2})-([A-Z]{3})-(\d{4})", rd)
            if not (rd == "X" or (rm and rm.group(1) == "01" and rm.group(2) == "JAN")):
                return False, "recording Startdate is not 'X' or a year-only 01-JAN-yyyy shape"
        if [t for t in rtoks[2:] if t != "X"]:
            return False, "recording field has a non-X administration/technician/equipment code"
    elif recording not in ("", "X"):
        return False, "recording field is not empty/X and does not start with 'Startdate'"
    return True, "patient/recording fields are already the minimal anonymised shape"


def edf_scrub_header(src, dst, patient="X X X X", recording=None, keep_day=False):
    """Copy an EDF/BDF file with anonymised identification fields: patient -> `patient`, recording -> 'Startdate DD-MMM-YYYY X X X'
    with the day set to 01 (unless keep_day), startdate day -> 01. Everything from byte 168+ (except startdate) and all data
    records are copied unchanged. Returns a dict with the old fields and sha256 of the data region (identical before/after)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as f:
        h = bytearray(f.read(256))
    old = {"patient": bytes(h[8:88]).decode("latin-1").strip(), "recording": bytes(h[88:168]).decode("latin-1").strip(),
           "startdate": bytes(h[168:176]).decode("latin-1"), "starttime": bytes(h[176:184]).decode("latin-1")}
    sd = old["startdate"]
    dd, mm, yy = sd[0:2], sd[3:5], sd[6:8]
    try:
        y = int(yy); y = 2000 + y if y < 85 else 1900 + y
        mon = datetime.date(y, int(mm), 1).strftime("%b").upper()
    except Exception:
        y, mon = None, "X"
    if not keep_day:
        dd = "01"
    if recording is None:
        recording = f"Startdate {dd}-{mon}-{y if y else 'X'} X X X"
    h[8:88] = patient.encode("latin-1").ljust(80)[:80]
    h[88:168] = recording.encode("latin-1").ljust(80)[:80]
    h[168:176] = f"{dd}.{mm}.{yy}".encode("ascii")
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fi.seek(256); fo.write(bytes(h))
        shutil.copyfileobj(fi, fo, 1 << 24)
    os.chmod(dst, 0o644)
    # verify: everything after byte 256 identical
    def tail_sha(p):
        hh = hashlib.sha256()
        with open(p, "rb") as f:
            f.seek(256)
            for b in iter(lambda: f.read(1 << 24), b""):
                hh.update(b)
        return hh.hexdigest()
    a, b = tail_sha(src), tail_sha(dst)
    assert a == b, "data region changed"
    return {"old": old, "new": {"patient": patient, "recording": recording, "startdate": f"{dd}.{mm}.{yy}"}, "tail_sha256": a,
            "bytes": os.path.getsize(dst), "sha256_src": sha256_file(src), "sha256_dst": sha256_file(dst)}


def edf_signal_check(p, hdr, ch_idx, n_rec=20):
    """Read the first n_rec records of channel ch_idx as digital ints (for round-trip comparison with MNE)."""
    bps = hdr["bytes_per_sample"]
    offs = np.cumsum([0] + [n * bps for n in hdr["nsamp"]])
    vals = []
    with open(p, "rb") as f:
        f.seek(hdr["hdr_bytes"])
        for r in range(min(n_rec, hdr["n_records"])):
            rec = f.read(hdr["record_bytes"])
            chunk = rec[offs[ch_idx]:offs[ch_idx + 1]]
            if bps == 2:
                vals.append(np.frombuffer(chunk, dtype="<i2").astype(np.int64))
            else:
                a = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, 3).astype(np.int64)
                v = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
                v[v >= 1 << 23] -= 1 << 24
                vals.append(v)
    return np.concatenate(vals)


# ---------------------------------------------------------------- BIDS text
def channels_rows(names, types, units, sfreq, extra=None, low="n/a", high="n/a", ref="n/a"):
    rows = []
    for i, n in enumerate(names):
        r = {"name": n, "type": types[i], "units": units[i], "low_cutoff": low if isinstance(low, str) else low[i],
             "high_cutoff": high if isinstance(high, str) else high[i], "sampling_frequency": sfreq,
             "reference": ref if isinstance(ref, str) else ref[i], "group": "n/a", "status": "good", "status_description": "n/a", "description": "n/a"}
        if extra:
            r.update(extra[i])
        rows.append([r[k] for k in CH_COLS])
    return rows


def write_channels(path, names, types, units, sfreq, **kw):
    wtsv(path, CH_COLS, channels_rows(names, types, units, sfreq, **kw))


def count_types(types):
    out = {}
    for key, t in (("ECOGChannelCount", "ECOG"), ("SEEGChannelCount", "SEEG"), ("DBSChannelCount", "DBS"), ("EEGChannelCount", "EEG"),
                   ("EOGChannelCount", "EOG"), ("ECGChannelCount", "ECG"), ("EMGChannelCount", "EMG"), ("MiscChannelCount", "MISC"),
                   ("TriggerChannelCount", "TRIG")):
        out[key] = sum(1 for x in types if x == t)
    return out


def ieeg_sidecar(task_name, sfreq, duration_s, types, power_line, reference, manufacturer="n/a", **kw):
    sc = {"TaskName": task_name, "SamplingFrequency": sfreq, "PowerLineFrequency": power_line, "SoftwareFilters": "n/a",
          "iEEGReference": reference, "RecordingDuration": round(float(duration_s), 6), "RecordingType": kw.pop("RecordingType", "continuous"),
          "Manufacturer": manufacturer}
    sc.update(count_types(types)); sc.update(kw)
    return sc


def dataset_description(name, authors, license_, doi, url, refs, how_to_ack, ethics, generated_by, dataset_type="raw", funding=None, keywords=None, source_version=None, extra=None):
    d = {"Name": name, "BIDSVersion": "1.10.0", "DatasetType": dataset_type, "License": license_, "Authors": authors,
         "HowToAcknowledge": how_to_ack, "ReferencesAndLinks": refs, "EthicsApprovals": ethics,
         "SourceDatasets": [{"DOI": f"doi:{doi}", "URL": url, **({"Version": source_version} if source_version else {})}],
         "GeneratedBy": generated_by}
    if funding:
        d["Funding"] = funding
    if keywords:
        d["Keywords"] = keywords
    if extra:
        d.update(extra)
    return d


def bidsignore(out, lines):
    open(os.path.join(out, ".bidsignore"), "w").write("\n".join(lines) + "\n")


def _jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def wjson_any(p, o):
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w") as f:
        json.dump(o, f, indent=2, ensure_ascii=False, default=_jdefault)
        f.write("\n")


def report(cid, obj):
    p = os.path.join(rep_dir(cid), "conversion_report.json")
    wjson_any(p, obj)
    o = out_dir(cid)
    if os.path.isdir(o):
        wjson_any(os.path.join(o, "code", "conversion_report.json"), obj)
    return p


def copy_code(cid, files):
    """Copy converter sources into <bids>/code/ for provenance."""
    cd = os.path.join(out_dir(cid), "code"); os.makedirs(cd, exist_ok=True)
    for f in files:
        shutil.copyfile(os.path.join(HERE, f), os.path.join(cd, f))


ID_PAT = re.compile(r"(\b(19|20)\d\d[-/.](0[1-9]|1[0-2])[-/.](0[1-9]|[12]\d|3[01])\b)|(\b(0[1-9]|[12]\d|3[01])[-/.](0[1-9]|1[0-2])[-/.](19|20)\d\d\b)|"
                    r"(@)|(\b(MRN|DOB|patient name|birth|hospital)\b)", re.I)


def flag(strings):
    return sorted({s[:200] for s in strings if ID_PAT.search(s)})


def edf_redact_annotations(path, pattern=rb"Montage:", replacement=b"Montage: X"):
    """In-place: every EDF+ annotation TAL whose text matches `pattern` gets its text replaced by `replacement` padded with
    spaces to the same byte length (TAL structure, record size and all signal samples unchanged). Returns the number of
    redacted TALs and the list of distinct redacted texts (for the private report)."""
    hdr = edf_header(path)
    idx = [i for i, l in enumerate(hdr["labels"]) if l.upper() in ("EDF ANNOTATIONS", "BDF ANNOTATIONS")]
    if not idx:
        return 0, []
    bps = hdr["bytes_per_sample"]
    offs = np.cumsum([0] + [n * bps for n in hdr["nsamp"]])
    n_red = 0; texts = set()
    with open(path, "r+b") as f:
        for r in range(hdr["n_records"]):
            base = hdr["hdr_bytes"] + r * hdr["record_bytes"]
            for i in idx:
                f.seek(base + offs[i]); chunk = bytearray(f.read(offs[i + 1] - offs[i]))
                changed = False
                # TALs are separated by 0x00; inside a TAL, 0x14 separates onset[/duration] from one or more annotation texts
                out = bytearray(); pos = 0
                while pos < len(chunk):
                    z = chunk.find(b"\x00", pos)
                    if z < 0:
                        z = len(chunk)
                    tal = bytes(chunk[pos:z])
                    if b"\x14" in tal:
                        parts = tal.split(b"\x14")
                        for q in range(1, len(parts)):
                            if parts[q] and re.search(pattern, parts[q]):
                                texts.add(parts[q].decode("utf-8", "replace"))
                                parts[q] = replacement.ljust(len(parts[q]), b" ")[:len(parts[q])]
                                changed = True; n_red += 1
                        tal = b"\x14".join(parts)
                    out += tal
                    if z < len(chunk):
                        out += b"\x00"
                    pos = z + 1
                assert len(out) == len(chunk)
                chunk = out
                if changed:
                    f.seek(base + offs[i]); f.write(bytes(chunk))
    return n_red, sorted(texts)


def bdf_to_brainvision(src, base, converter, nrec_chunk=50):
    """Lossless BDF (24-bit) -> BrainVision INT_32 (value = count x resolution, resolution = (pmax-pmin)/(dmax-dmin)).
    Annotation signals are skipped. Returns (names, units, resolutions, n_samples, sfreq)."""
    hdr = edf_header(src)
    assert hdr["bdf"]
    keep = [i for i, l in enumerate(hdr["labels"]) if l.upper() not in ("EDF ANNOTATIONS", "BDF ANNOTATIONS")]
    nsamp = [hdr["nsamp"][i] for i in keep]
    assert len(set(nsamp)) == 1, "mixed sampling rates in BDF"
    ns = nsamp[0]; sf = ns / hdr["rec_dur"]
    bps = 3
    offs = np.cumsum([0] + [n * bps for n in hdr["nsamp"]])
    res = [(hdr["pmax"][i] - hdr["pmin"][i]) / (hdr["dmax"][i] - hdr["dmin"][i]) for i in keep]
    off = [hdr["pmin"][i] - hdr["dmin"][i] * res[j] for j, i in enumerate(keep)]
    units = ["uV" if hdr["units"][i] in ("uV", "µV") else (hdr["units"][i] or "n/a") for i in keep]
    names = [hdr["labels"][i] for i in keep]
    os.makedirs(os.path.dirname(base), exist_ok=True)
    total = 0
    with open(src, "rb") as fi, open(base + ".eeg", "wb") as fo:
        fi.seek(hdr["hdr_bytes"])
        for r0 in range(0, hdr["n_records"], nrec_chunk):
            nr = min(nrec_chunk, hdr["n_records"] - r0)
            buf = fi.read(nr * hdr["record_bytes"])
            if len(buf) < nr * hdr["record_bytes"]:
                nr = len(buf) // hdr["record_bytes"]; buf = buf[:nr * hdr["record_bytes"]]
            if nr == 0:
                break
            B = np.frombuffer(buf, dtype=np.uint8).reshape(nr, hdr["record_bytes"])
            out = np.empty((nr * ns, len(keep)), dtype=np.int32)
            for j, i in enumerate(keep):
                a = B[:, offs[i]:offs[i + 1]].reshape(nr, ns, 3).astype(np.int32)
                v = a[:, :, 0] | (a[:, :, 1] << 8) | (a[:, :, 2] << 16)
                v = np.where(v >= (1 << 23), v - (1 << 24), v)
                out[:, j] = v.reshape(-1)
            fo.write(out.astype("<i4").tobytes()); total += nr * ns
    write_vhdr(base, len(keep), sf, names, units, fmt="INT_32", resolutions=res, comment=f"{converter}; lossless INT_32 copy of {os.path.basename(src)} (BDF 24-bit counts x resolution)")
    return names, units, res, total, sf, [float(o) for o in off]
