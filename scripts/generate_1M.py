#!/usr/bin/env python3
"""
Generate 1M Dubai Personas — Chunked & Resumable
=================================================
Splits generation into 10 chunks of 100K each. Each chunk is saved
individually as gzip-compressed JSONL, then concatenated.

Resumable: if a chunk file already exists, it is skipped.

Usage:
    python scripts/generate_1M.py                    # full 1M
    python scripts/generate_1M.py --chunks 0 1 2     # only chunks 0-2
    python scripts/generate_1M.py --clean            # delete all chunks first
    python scripts/generate_1M.py --calibrate        # run calibration after

Output:
    data/dubai_personas_1M.jsonl.gz         (final concatenated file)
    data/calibration_report.json            (if --calibrate)
"""

import argparse
import gzip
import json
import os
import sys
import time
from collections import defaultdict

# Add parent dir so we can import the DAG module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from dubai_persona_dag import DubaiPersonaDAG, DUBAI_SCHEMA, compute_statistics


CHUNK_SIZE = 100_000
N_CHUNKS = 10
TOTAL = CHUNK_SIZE * N_CHUNKS
SEED_BASE = 42
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


def generate_chunk(chunk_id: int, n: int = CHUNK_SIZE) -> str:
    """Generate one chunk of personas, return output path."""
    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, f'chunk_{chunk_id:03d}.jsonl.gz')

    if os.path.exists(out_path):
        print(f"  [SKIP] {out_path} already exists")
        return out_path

    seed = SEED_BASE + chunk_id
    sampler = DubaiPersonaDAG(seed=seed)
    t0 = time.time()

    with gzip.open(out_path, 'wt', encoding='utf-8') as f:
        for i in range(n):
            persona = sampler.sample_one()
            f.write(json.dumps(persona, ensure_ascii=False) + '\n')
            if (i + 1) % 25_000 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                print(f"  chunk_{chunk_id:03d}: {i+1:,}/{n:,} ({rate:.0f} pers/s)",
                      file=sys.stderr)

    elapsed = time.time() - t0
    size_mb = os.path.getsize(out_path) / 1e6
    print(f"  [DONE] chunk_{chunk_id:03d}: {n:,} personas, {size_mb:.1f} MB, {elapsed:.1f}s",
          file=sys.stderr)
    return out_path


def concatenate_chunks(chunk_ids: list[int], output_path: str):
    """Concatenate chunk files into final output."""
    chunk_dir = DATA_DIR
    with gzip.open(output_path, 'wb') as out_f:
        for cid in chunk_ids:
            chunk_path = os.path.join(chunk_dir, f'chunk_{cid:03d}.jsonl.gz')
            if not os.path.exists(chunk_path):
                print(f"  [WARN] Missing {chunk_path}, skipping", file=sys.stderr)
                continue
            with gzip.open(chunk_path, 'rb') as in_f:
                out_f.write(in_f.read())
            print(f"  Added chunk_{cid:03d}")

    total_size = os.path.getsize(output_path) / 1e6
    print(f"  Final file: {output_path} ({total_size:.1f} MB)")


def run_calibration(data_path: str, sample_size: int = 100_000):
    """Run calibration analysis on a sample of the dataset."""
    print(f"\nRunning calibration on {sample_size:,} sample...", file=sys.stderr)
    personas = []
    with gzip.open(data_path, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= sample_size:
                break
            personas.append(json.loads(line.strip()))

    stats = compute_statistics(personas)

    # Define calibration targets
    targets = {
        "D-05_nationality": {
            "Indian": 28.5, "Pakistani": 10.0, "Emirati": 9.0,
            "Bangladeshi": 6.0, "Filipino": 5.5, "Egyptian": 4.5, "British": 3.5
        },
        "D-26_religion": {
            "Islam_Sunni": 60.0, "Islam_Shiia": 14.5, "Christianity": 12.9,
            "Hinduism": 6.2, "Buddhism": 3.2
        },
        "D-01_visa_type": {
            "Employment": 52.0, "Dependent": 15.0,
            "Domestic_Worker": 6.0, "Golden_Visa": 3.0
        },
        "D-11_salary_aed": {
            "Under_5K": 15.0, "5K_10K": 20.0, "10K_15K": 18.0,
            "15K_25K": 20.0, "25K_35K": 12.0, "35K_50K": 8.0,
            "50K_100K": 5.0, "Over_100K": 2.0
        },
        "D-20_ownership": {
            "Renter": 72.0, "Owner_occupier": 15.0, "Company_provided": 8.0
        },
        "D-19_housing_type": {
            "Villa": 8.0, "Apartment_2BR": 18.0,
            "Shared_bedspace": 8.0, "Labor_camp": 6.0
        },
        "D-24_transport": {
            "Personal_car_owned": 45.0, "Metro_Bus": 16.0,
            "Company_transport": 8.0
        },
        "D-38_payment_method": {
            "Credit_card": 28.0, "Debit_card": 20.0, "Cash": 18.0,
            "Apple_Pay_Google_Pay": 15.0, "Tabby_BNPL": 10.0
        },
    }

    calibration = {}
    for dim_id, dim_targets in targets.items():
        dist = stats[dim_id]["distribution"]
        actuals = {k: round(dist.get(k, 0), 1) for k in dim_targets}
        deltas = {k: round(actuals[k] - v, 1) for k, v in dim_targets.items()}
        max_delta = max(abs(d) for d in deltas.values())
        status = "OK" if max_delta < 3.0 else "DRIFT"
        calibration[dim_id] = {
            "label_en": stats[dim_id]["label_en"],
            "targets": dim_targets,
            "actuals": actuals,
            "delta": deltas,
            "status": status,
        }

    report = {
        "metadata": {
            "n_total": TOTAL,
            "n_sampled_for_stats": sample_size,
            "seed_base": SEED_BASE,
            "schema_version": "dubai-persona-dag-v2",
        },
        "calibration": calibration,
        "all_distributions": {dim_id: {
            "label_en": s["label_en"],
            "group": s["group"],
            "distribution": s["distribution"],
        } for dim_id, s in stats.items()},
    }

    cal_path = os.path.join(DATA_DIR, 'calibration_report.json')
    with open(cal_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nCalibration Report: {cal_path}", file=sys.stderr)
    print(f"{'='*50}")
    for dim_id, cal in calibration.items():
        icon = "✅" if cal["status"] == "OK" else "⚠️"
        print(f"  {icon} {dim_id}: {cal['status']}")
        for k in cal["targets"]:
            delta_str = f"{cal['delta'][k]:+.1f}"
            print(f"      {k:30s} target={cal['targets'][k]:5.1f}%  "
                  f"actual={cal['actuals'][k]:5.1f}%  delta={delta_str}")
    print(f"{'='*50}")

    return report


def main():
    parser = argparse.ArgumentParser(description='Generate 1M Dubai personas (chunked)')
    parser.add_argument('--chunks', type=int, nargs='+', default=list(range(N_CHUNKS)),
                        help='Chunk IDs to generate (default: all 10)')
    parser.add_argument('--clean', action='store_true',
                        help='Delete existing chunk files before generating')
    parser.add_argument('--calibrate', action='store_true',
                        help='Run calibration analysis after generation')
    parser.add_argument('--output', type=str,
                        default=os.path.join(DATA_DIR, 'dubai_personas_1M.jsonl.gz'),
                        help='Final output path')
    args = parser.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    if args.clean:
        for cid in range(N_CHUNKS):
            p = os.path.join(DATA_DIR, f'chunk_{cid:03d}.jsonl.gz')
            if os.path.exists(p):
                os.remove(p)
                print(f"  Deleted {p}")

    print(f"Generating {len(args.chunks)} chunks x {CHUNK_SIZE:,} = "
          f"{len(args.chunks)*CHUNK_SIZE:,} personas", file=sys.stderr)
    t_start = time.time()

    for cid in args.chunks:
        print(f"\n--- Chunk {cid} ---", file=sys.stderr)
        generate_chunk(cid)

    # Concatenate
    print(f"\nConcatenating {len(args.chunks)} chunks...", file=sys.stderr)
    concatenate_chunks(args.chunks, args.output)

    # Clean up chunk files after successful concatenation
    for cid in args.chunks:
        p = os.path.join(DATA_DIR, f'chunk_{cid:03d}.jsonl.gz')
        if os.path.exists(p):
            os.remove(p)
            print(f"  Cleaned up chunk_{cid:03d}.jsonl.gz")

    elapsed = time.time() - t_start
    total_size = os.path.getsize(args.output) / 1e6
    print(f"\nDone! {total_size:.1f} MB in {elapsed:.1f}s", file=sys.stderr)

    if args.calibrate:
        run_calibration(args.output)


if __name__ == '__main__':
    main()
