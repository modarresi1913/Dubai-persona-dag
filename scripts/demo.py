#!/usr/bin/env python3
"""
Quick Demo: Generate 10 sample Dubai personas and print their profiles.

Usage:
    python scripts/demo.py
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from dubai_persona_dag import DubaiPersonaDAG, print_validation_report


if __name__ == '__main__':
    sampler = DubaiPersonaDAG(seed=42)
    personas = sampler.sample_n(10, progress_every=5)

    for i, p in enumerate(personas):
        print(f"\n{'='*50}")
        print(f"  Persona #{i+1}")
        print(f"{'='*50}")
        print(sampler.to_natural_language(p))

    print(f"\n{'='*50}")
    print(f"  Validation Report (n=10)")
    print(f"{'='*50}")
    print_validation_report(personas)
