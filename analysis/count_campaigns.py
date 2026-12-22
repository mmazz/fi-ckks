#!/usr/bin/env python3
"""Count configurations and bit flips per backend (heaan, heaanNN, openfhe, openfheNN).

Reads <dir>/campaigns_start.csv (one row per campaign) and, for every campaign id,
looks up its row in <dir>/campaigns_end.csv to add up the injections.

Usage:
    python3 count_campaigns.py                       # results_server results_client results_NN
    python3 count_campaigns.py results_server results_NN
    python3 count_campaigns.py --id-col campaign_id --lib-col library --inj-col injections
    python3 count_campaigns.py ../results_NN --where "stage=encode|encrypt_c0|encrypt_c1|decrypt_c0|decrypt_c1|decode"
    python3 count_campaigns.py ../results_NN --where "stage=decrypt_c0" --where "withNTT=0" --detected  --err-thr 1e-1
"""
import argparse
import csv
import os
import gzip
import math
import sys
from collections import defaultdict

DEFAULT_DIRS = ["results_server", "results_client", "results_NN"]

# Candidate column names, tried in order (case-insensitive).
ID_CANDIDATES = ["campaign_id", "id", "campaign"]
LIB_CANDIDATES = ["library", "lib", "backend", "binary"]
INJ_CANDIDATES = ["total_bitflips", "injections", "num_injections", "n_injections",
                  "total_injections"]
BITS_CANDIDATES = ["amountbits", "amount_bits", "nbits"]
LOGN_CANDIDATES = ["logn", "log_n"]

# Columns that only change between repetitions of the same configuration.
DEFAULT_IGNORE = ["seed", "seed_input"]
STAGE_CANDIDATES = ["stage"]
SEED_CANDIDATES = ["seed"]
SEED_INPUT_CANDIDATES = ["seed_input"]
GROUPS = ["heaan", "heaanNN", "openfhe", "openfheNN"]
def parse_filters(exprs):
    """Parse --where expressions 'col=v1,v2' or 'col!=v1,v2' into (col, negate, values)."""
    filters = []
    for e in exprs:
        if "!=" in e:
            col, vals = e.split("!=", 1)
            negate = True
        elif "=" in e:
            col, vals = e.split("=", 1)
            negate = False
        else:
            sys.exit(f"[error] bad --where '{e}', expected col=value or col!=value")
        # '|' separates alternative values, so values may contain commas.
        values = {v.strip().lower() for v in vals.split("|")}
        filters.append((col.strip(), negate, values))
    return filters

def find_col(header, candidates, override, what, path, required=True):
    """Return the real column name in header for the given candidates (or the override)."""
    lower = {h.lower(): h for h in header}
    if override:
        if override.lower() in lower:
            return lower[override.lower()]
        sys.exit(f"[error] {path}: column '{override}' not found. Columns: {header}")
    for c in candidates:
        if c in lower:
            return lower[c]
    if required:
        sys.exit(f"[error] {path}: no {what} column (tried {candidates}). "
                 f"Columns: {header}\nPass it with the matching --*-col option.")
    return None


def classify(lib_value, dirname):
    """Map a library value (and the results directory) to one of GROUPS."""
    v = lib_value.lower()
    if "openfhe" in v or "ofhe" in v:
        base = "openfhe"
    elif "heaan" in v:
        base = "heaan"
    else:
        return None
    is_nn = "nn" in v.replace("openfhe", "").replace("heaan", "") or "nn" in dirname.lower()
    return base + ("NN" if is_nn else "")


def read_end(path, args):
    """Return {campaign_id: injections} from campaigns_end.csv (last row wins)."""
    end = {}
    dup = 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        id_col = find_col(reader.fieldnames, ID_CANDIDATES, args.id_col, "id", path)
        inj_col = find_col(reader.fieldnames, INJ_CANDIDATES, args.inj_col, "injections", path)
        for row in reader:
            cid = row[id_col].strip()
            try:
                n = int(float(row[inj_col]))
            except (ValueError, TypeError):
                print(f"[warn] {path}: campaign {cid} has a non-numeric injection count "
                      f"'{row[inj_col]}', skipped")
                continue
            if cid in end:
                dup += 1
            end[cid] = n
    if dup:
        print(f"[warn] {path}: {dup} repeated ids, kept the last row of each")
    return end
TRUE_VALUES = {"1", "1.0", "true", "yes", "y", "t"}


def fault_class(row, args, half):
    """Label of the table row an injection belongs to, from its limb and coeff.
    half is N/2 for this campaign (only used with --split-coeff-half)."""
    parts = []
    if args.split_limb0:
        parts.append("limb 0" if int(row["limb"]) == 0 else "limb >0")
    if args.split_coeff0 or args.split_coeff_half:
        j = int(row["coeff"])
        if args.split_coeff0 and j == 0:
            parts.append("coeff 0")
        elif args.split_coeff_half and j == half:
            parts.append("coeff N/2")
        elif args.split_coeff0 and args.split_coeff_half:
            parts.append("coeff other")
        elif args.split_coeff0:
            parts.append("coeff >0")
        else:
            parts.append("coeff !=N/2")
    return ", ".join(parts) or "all"


def count_detected(path, args, half=None):
    """Return {fault class: counts} for the rows with bit in [bit_min, bit_max), or None
    if the file is unusable. Counts are rows, detected, and both split by err_thr."""
    if not os.path.isfile(path):
        return None
    out = defaultdict(lambda: defaultdict(int))
    try:
        with gzip.open(path, "rt", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            needed = [args.det_col]
            if args.err_thr is not None:
                needed.append(args.err_col)
            if args.bit_min is not None or args.bit_max is not None:
                needed.append("bit")
            if args.split_coeff0 or args.split_coeff_half:
                needed.append("coeff")
            if args.split_limb0:
                needed.append("limb")
            missing = [c for c in needed if c not in fields]
            if missing:
                print(f"[warn] {path}: missing columns {missing}, skipped")
                return None
            for row in reader:
                if args.bit_min is not None and int(row["bit"]) < args.bit_min:
                    continue
                if args.bit_max is not None and int(row["bit"]) >= args.bit_max:
                    continue
                c = out[fault_class(row, args, half)]
                c["rows"] += 1
                is_det = row[args.det_col].strip().lower() in TRUE_VALUES
                if is_det:
                    c["det"] += 1
                if args.err_thr is None:
                    continue
                try:
                    err = float(row[args.err_col])
                except (ValueError, TypeError):
                    err = math.nan
                # NaN/inf count as above the threshold (the output is broken anyway).
                hi = math.isnan(err) or err >= args.err_thr
                c[("det_" if is_det else "und_") + ("hi" if hi else "lo")] += 1
    except (OSError, EOFError) as e:
        print(f"[warn] {path}: unreadable ({e}), skipped")
        return None
    return out




def process_dir(d, args, totals, seeds):
    start_path = os.path.join(d, "campaigns_start.csv")
    end_path = os.path.join(d, "campaigns_end.csv")
    if not os.path.isfile(start_path):
        print(f"[warn] {start_path} not found, directory skipped")
        return
    end = read_end(end_path, args) if os.path.isfile(end_path) else {}
    if not end:
        print(f"[warn] {end_path} missing or empty: no bit flips counted for {d}")

    ignore = {c.lower() for c in args.ignore_cols.split(",") if c}
    with open(start_path, newline="") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames
        id_col = find_col(header, ID_CANDIDATES, args.id_col, "id", start_path)
        lib_col = find_col(header, LIB_CANDIDATES, args.lib_col, "library", start_path)
        bits_col = find_col(header, BITS_CANDIDATES, args.bits_col, "amountBits",
                            start_path, required=False)
        logn_col = None
        if args.split_coeff_half and args.log_n is None:
            logn_col = find_col(header, LOGN_CANDIDATES, None, "logN", start_path,
                                required=False)
            if logn_col is None:
                sys.exit(f"[error] {start_path}: no logN column (tried {LOGN_CANDIDATES}). "
                         f"Pass --log-n.")
        if args.seeds:
            stage_col = find_col(header, STAGE_CANDIDATES, None, "stage", start_path)
            seed_col = find_col(header, SEED_CANDIDATES, None, "seed", start_path)
            sin_col = find_col(header, SEED_INPUT_CANDIDATES, None, "seed_input", start_path)
        cfg_cols = [h for h in header if h != id_col and h.lower() not in ignore]
        # Resolve filter columns against this file's header (case-insensitive).
        filters = [(find_col(header, [], col, "filter", start_path), neg, vals)
                   for col, neg, vals in args.filters]
        filtered_out = 0
        for row in reader:
            cid = row[id_col].strip()
            # Keep the row only if every --where condition holds.
            if not all((row[c].strip().lower() in vals) != neg for c, neg, vals in filters):
                filtered_out += 1
                continue
            group = classify(row[lib_col], os.path.basename(os.path.normpath(d)))
            if group is None:
                print(f"[warn] {start_path}: campaign {cid} has unknown library "
                      f"'{row[lib_col]}', skipped")
                continue
            t = totals[group]
            t["campaigns"] += 1
            # Configuration key: dir + every parameter except id and repetition seeds.
            t["configs"].add((d,) + tuple(row[c] for c in cfg_cols))
            if args.seeds:
                sd, si = row[seed_col].strip(), row[sin_col].strip()
                s = seeds[(d, group, row[stage_col].strip())]
                s["campaigns"] += 1
                s["seed"].add(sd)
                s["seed_input"].add(si)
                s["pairs"].add((sd, si))
            if cid not in end:
                t["unfinished"] += 1
                continue
            n = end[cid]
            t["injections"] += n
            k = 1
            if bits_col:
                try:
                    k = max(1, int(float(row[bits_col])))
                except (ValueError, TypeError):
                    k = 1
            t["bits"] += n * k
            if args.detected:
                # Per-campaign data file: <dir>/data/<6-digit id>.csv.gz
                data_path = os.path.join(d, "data", f"campaign_{cid.zfill(6)}.csv.gz")
                half = None
                if args.split_coeff_half:
                    logn = args.log_n if logn_col is None else int(float(row[logn_col]))
                    half = 1 << (logn - 1)
                res = count_detected(data_path, args, half)
                if res is None:
                    t["det_missing"] += 1
                else:
                    for cls, c in res.items():
                        for key, val in c.items():
                            t["det"][cls][key] += val
                        if c["det"] > 0:
                            t["det"][cls]["campaigns"] += 1

    print(f"[info] {d}: read ({filtered_out:,} campaigns filtered out by --where)")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="*", default=DEFAULT_DIRS)
    p.add_argument("--id-col", default=None)
    p.add_argument("--lib-col", default=None)
    p.add_argument("--inj-col", default=None)
    p.add_argument("--bits-col", default=None, help="bits flipped per injection (multibit)")
    p.add_argument("--ignore-cols", default=",".join(DEFAULT_IGNORE),
                   help="comma-separated columns ignored when grouping configurations")
    p.add_argument("--where", action="append", default=[],
                   help="filter campaigns: 'col=v1,v2' or 'col!=v' (repeatable, all must hold)")
    p.add_argument("--detected", action="store_true",
                   help="also count detected rows from <dir>/data/<id>.csv.gz")
    p.add_argument("--det-col", default="detected",
                   help="name of the detection column in the data files")
    p.add_argument("--err-thr", type=float, default=None,
                   help="error threshold: split rows into below/above (implies --detected)")
    p.add_argument("--err-col", default="l2_rel",
                   help="error column compared against --err-thr")
    p.add_argument("--bit-min", type=int, default=None,
                   help="only count injections with bit >= this (implies --detected)")
    p.add_argument("--bit-max", type=int, default=None,
                   help="only count injections with bit < this (implies --detected)")
    p.add_argument("--split-coeff0", action="store_true",
                   help="separate coefficient 0 from the rest (implies --detected)")
    p.add_argument("--split-coeff-half", action="store_true",
                   help="separate coefficient N/2 from the rest (implies --detected)")
    p.add_argument("--log-n", type=int, default=None,
                   help="log2 of the ring dimension N, if campaigns_start.csv has no logN column")
    p.add_argument("--split-limb0", action="store_true",
                   help="separate limb 0 from the rest (implies --detected)")
    p.add_argument("--seeds", action="store_true",
                   help="count distinct seed / seed_input values per directory, group and stage")
    args = p.parse_args()
    args.filters = parse_filters(args.where)

    if (args.err_thr is not None or args.bit_min is not None or args.bit_max is not None
            or args.split_coeff0 or args.split_coeff_half or args.split_limb0):
        args.detected = True
    totals = defaultdict(lambda: {"campaigns": 0, "configs": set(), "unfinished": 0,
                                  "injections": 0, "bits": 0,
                                  "det": defaultdict(lambda: defaultdict(int)),
                                  "det_missing": 0})


    seeds = defaultdict(lambda: {"campaigns": 0, "seed": set(),
                                 "seed_input": set(), "pairs": set()})
    for d in args.dirs:
        process_dir(d, args, totals, seeds)
    print()
    print(f"{'group':<11}{'campaigns':>11}{'configs':>10}{'unfinished':>12}"
          f"{'injections':>15}{'bits flipped':>15}")
    grand = {"campaigns": 0, "configs": 0, "unfinished": 0, "injections": 0, "bits": 0}
    for g in GROUPS:
        t = totals[g]
        nconf = len(t["configs"])
        print(f"{g:<11}{t['campaigns']:>11,}{nconf:>10,}{t['unfinished']:>12,}"
              f"{t['injections']:>15,}{t['bits']:>15,}")
        grand["campaigns"] += t["campaigns"]
        grand["configs"] += nconf
        grand["unfinished"] += t["unfinished"]
        grand["injections"] += t["injections"]
        grand["bits"] += t["bits"]
    print("-" * 74)
    print(f"{'total':<11}{grand['campaigns']:>11,}{grand['configs']:>10,}"
          f"{grand['unfinished']:>12,}{grand['injections']:>15,}{grand['bits']:>15,}")

    for base in ("heaan", "openfhe"):
        a, b = totals[base], totals[base + "NN"]
        print(f"\n{base} + {base}NN: {a['campaigns'] + b['campaigns']:,} campaigns, "
              f"{len(a['configs']) + len(b['configs']):,} configurations, "
              f"{a['injections'] + b['injections']:,} injections, "
              f"{a['bits'] + b['bits']:,} bits flipped")

    print(f"\nheaan + openfhe (NN included): {grand['campaigns']:,} campaigns, "
          f"{grand['configs']:,} configurations, {grand['injections']:,} injections, "
          f"{grand['bits']:,} bits flipped")
    if args.detected:
        lo = "min" if args.bit_min is None else args.bit_min
        hi = "max" if args.bit_max is None else args.bit_max
        print(f"\nbits in [{lo}, {hi})")
        print(f"{'group':<11}{'fault':<24}{'rows':>12}{'detected':>12}{'det %':>8}"
              f"{'campaigns w/ det':>18}")
        for g in GROUPS:
            for cls, c in sorted(totals[g]["det"].items()):
                print(f"{g:<11}{cls:<24}{c['rows']:>12,}{c['det']:>12,}"
                      f"{100 * c['det'] / c['rows']:>7.1f}%{c['campaigns']:>18,}")
        for g in GROUPS:
            if totals[g]["det_missing"]:
                print(f"[warn] {g}: {totals[g]['det_missing']:,} campaigns without data file")
        if args.err_thr is not None:
            print(f"\n{args.err_col} threshold = {args.err_thr:g}  "
                  f"(below: < thr, above: >= thr or NaN)")
            print(f"{'group':<11}{'fault':<24}{'det below':>12}{'det above':>12}"
                  f"{'undet below':>13}{'undet above':>13}")
            for g in GROUPS:
                for cls, c in sorted(totals[g]["det"].items()):
                    print(f"{g:<11}{cls:<24}{c['det_lo']:>12,}{c['det_hi']:>12,}"
                          f"{c['und_lo']:>13,}{c['und_hi']:>13,}")
    if args.seeds:
        print()
        print(f"{'dir':<20}{'group':<11}{'stage':<14}{'campaigns':>11}"
              f"{'seeds':>8}{'seed_in':>9}{'pairs':>8}")
        for key in sorted(seeds):
            d, g, stage = key
            s = seeds[key]
            print(f"{d:<20}{g:<11}{stage:<14}{s['campaigns']:>11,}"
                  f"{len(s['seed']):>8,}{len(s['seed_input']):>9,}{len(s['pairs']):>8,}")

if __name__ == "__main__":
    main()
