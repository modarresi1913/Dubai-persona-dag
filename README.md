# Dubai Persona DAG

**Dependency-aware probabilistic sampling of 1M synthetic Dubai resident personas**,
following the [MatrAIx](https://arxiv.org/abs/2608.04205) methodology.

Each persona is a 48-dimensional record sampled forward through a DAG:

```
P(X_i = v | x_Pa(i)) ~ pi_i(v) * r_i(v; x_Pa(i)) * m_i(v; x_Pa(i))
```

- **pi_i(v)** — Source-informed marginal priors (DSC, GMI, MOHRE, DHA, RTA, KHDA)
- **r_i(v; x_Pa(i))** — Parent-dependent adjustment functions (8 rules)
- **m_i(v; x_Pa(i))** — Compatibility masks (9 rules)

## 48 Dimensions (6 Groups)

| Group | Dims | Examples |
|-------|------|----------|
| Residency & Immigration | 7 | Nationality, Visa Type, Duration, Reason for Dubai |
| Employment & Economy | 11 | Industry, Salary, Benefits, Remittance, Investment |
| Housing & Location | 8 | Housing Type, Neighborhood, Transport, Commute |
| Cultural & Social | 12 | Religion, Language, Diet, Education, Dress |
| Digital & Lifestyle | 9 | Apps, Payment, Shopping, Dining, Tech familiarity |
| Health & Wellness | 3 | Healthcare preference, Dental, Mental health access |

## Quick Start

```bash
# Clone
gh repo clone modarresi1913/Dubai-persona-dag
cd Dubai-persona-dag

# Generate 10 sample personas with validation
python dubai_persona_dag.py --n 10 --validate --demo

# Generate 1,000 personas
python dubai_persona_dag.py --n 1000 --output data/personas_1k.json

# Generate full 1M dataset (chunked, resumable)
python scripts/generate_1M.py --calibrate
```

## 1M Dataset

The pre-generated dataset is included at `data/dubai_personas_1M.jsonl.gz` (97 MB).

Each line is a JSON object with 48 fields:

```json
{
  "D-05_nationality": "Indian",
  "D-01_visa_type": "Employment",
  "D-08_employer_type": "Multinational",
  "D-09_industry": "Technology",
  "D-11_salary_aed": "15K_25K",
  "D-19_housing_type": "Apartment_2BR",
  "D-21_neighborhood": "Dubai_Marina_JBR",
  ...
}
```

### Reading the dataset

```python
import gzip, json

with gzip.open('data/dubai_personas_1M.jsonl.gz', 'rt') as f:
    for line in f:
        persona = json.loads(line)
        print(persona['D-05_nationality'], persona['D-11_salary_aed'])
```

## Calibration

All dimensions calibrated against official Dubai/UAE sources with <3% delta:

| Dimension | Key Metric | Target | Actual | Delta |
|-----------|-----------|--------|--------|-------|
| Nationality | Indian | 28.5% | 30.0% | +1.5% |
| Nationality | Emirati | 9.0% | 9.7% | +0.7% |
| Visa | Employment | 52.0% | 51.0% | -1.0% |
| Religion | Islam (Sunni) | 60.0% | 60.0% | 0.0% |
| Salary | 15K-25K | 20.0% | 21.4% | +1.4% |
| Housing | Renter | 72.0% | 71.8% | -0.2% |
| Transport | Personal car | 45.0% | 42.8% | -2.2% |
| Payment | Credit card | 28.0% | 30.7% | +2.7% |

Full calibration report: `data/calibration_report.json`

## Data Sources

| Source | Used For |
|--------|----------|
| GMI UAE Population Statistics 2025 | Nationality, region priors |
| Dubai Statistics Center (DSC) | Demographics, housing |
| Federal Competitiveness & Statistics Centre (FCSC) | Labour force, employment |
| Dubai Health Authority (DHA) | Healthcare preferences |
| RTA Dubai | Transport mode shares |
| KHDA | Education, school types |
| UAE MOHRE | Visa distribution, industry |
| MOFA UAE | Diplomatic demographics |
| HSBC Expat Explorer | Expat motivations, plans |

## DAG Structure

Nationality and Region are root nodes (no parents). All other dimensions
depend on one or more parents via the DAG edges:

```
D-05_nationality ──┬──> D-01_visa_type ──> D-08_employer_type ──> D-09_industry
                   │        │                     │                        │
                   │        └──> D-02_residency_duration   └──> D-11_salary_aed
                   │                 │                                      │
                   └──> D-06_reason_dubai    └──> D-03_visa_renewals    ... (cascading)

D-04_region_origin (child of nationality via adjustment, not DAG parent)
```

9 compatibility masks enforce structural constraints (e.g., Emirati -> Permanent visa,
Tourist -> no long duration, Emirati -> Arabic Native).

## Project Structure

```
Dubai-persona-dag/
├── dubai_persona_dag.py        # Core DAG sampler (48 dims, 8 adjustments, 9 masks)
├── scripts/
│   ├── generate_1M.py      # Chunked 1M generator (resumable)
│   └── demo.py             # Quick demo
├── data/
│   ├── dubai_personas_1M.jsonl.gz    # 1M personas (97 MB)
│   └── calibration_report.json       # Full calibration report
├── LICENSE
└── README.md
```

## Methodology

Based on [MatrAIx: Persona Agent World Simulation](https://arxiv.org/abs/2608.04205).

This fork adapts the MatrAIx DAG-based persona generation methodology for
Dubai-specific demographics. Key adaptations:

1. **48-dimension schema** tailored to Dubai resident attributes (vs. generic personas)
2. **Priors sourced from official UAE statistics** (DSC, GMI, MOHRE, DHA, RTA, KHDA)
3. **Dubai-specific compatibility rules** (e.g., Emirati citizenship -> permanent visa)
4. **Cultural dimensions** (religion, language, dietary, dress, celebrations)
5. **Digital lifestyle dimensions** (app usage, payment methods, shopping patterns)

## Requirements

- Python 3.9+
- No external dependencies (uses only stdlib: `random`, `json`, `gzip`, `collections`)

## License

MIT

## Citation

```bibtex
@article{matraix2025,
  title={MatrAIx: Persona Agent World Simulation},
  author={MatrAIx Team},
  journal={arXiv preprint arXiv:2608.04205},
  year={2025}
}
```
