# Absolute paths in `code/` (close-out, 3 Nov 2026)

The conversion scripts were run on Voyager (SDSC) inside Kubernetes Jobs and keep the paths of that environment. They are listed here instead of being edited, so the scripts stay exactly as run. To re-run a script, replace each path with the location named in the last column.

| file | line | path as written | what it is / what to use |
|---|---|---|---|
| `code/convert104.py` | 4 | `harness/d1k011_convert.py` | campaign tooling, not shipped here (not needed to read the data) |
| `code/convert104.py` | 11 | `/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261001` | earlier campaign root on Voyager (no longer exists); read it as your working directory |
| `code/convert104.py` | 86 | `harness/insp104/convert104.py` | shipped here as `code/convert104.py` |
| `code/o5c_B_common.py` | 12 | `/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261005` | campaign root on Voyager (`$R`/`W`); replace with your own working directory |
| `code/b3w3_common.py` | 5 | `/voyager/ceph/groups/sdp190/bpinto/ieeg-nemar-20261005` | campaign root on Voyager (`$R`/`W`); replace with your own working directory |
