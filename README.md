# LLM-Assisted Urban Thermal Corridor Literature Review

This repository contains a reproducible Python pipeline for an LLM-assisted systematic literature review of urban thermal corridor/network studies and their integration with social-equity or vulnerability analysis.

The code supports the literature-review workflow used in the manuscript on morphology-based urban thermal-network analysis and social-health vulnerability. It is intended as transparent, reusable research code rather than a general-purpose bibliometric package.

## What This Code Does

- Imports bibliographic records exported from Web of Science (`.xls`, `.xlsx`, or `.csv`).
- Standardizes metadata fields such as title, abstract, year, DOI, document type, keywords, journal, authors, and affiliations.
- Filters to article/review/early-access records and removes duplicates using normalized DOI or title fingerprint.
- Uses `GPT-4o-mini` through the OpenAI API to code titles and abstracts into a controlled JSON schema.
- Applies deterministic rule-based corrections for corridor outputs and seasonality.
- Normalizes methods, vulnerable groups, locations, and intervention keywords.
- Produces record-level outputs for transparency.
- Generates a manual-validation sample and a simple validation report after human review.

## Repository Structure

```text
src/
  llm_systematic_review_pipeline.py
docs/
  code_availability_statement.md
  manual_validation_protocol.md
examples/
  example_wos_minimal.csv
data/
  README.md
requirements.txt
README.md
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt
```

Set your OpenAI API key in the environment:

```bash
$env:OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
```

On macOS/Linux:

```bash
export OPENAI_API_KEY="YOUR_OPENAI_API_KEY"
```

## Input Data

Export records from Web of Science with at least:

- Article Title / Title / TI
- Abstract / AB
- Publication Year / PY
- DOI / DI
- Document Type / DT
- Author Keywords / DE
- Keywords Plus / ID
- Source Title / SO
- Authors / AU
- Affiliations / C1

Raw Web of Science exports are not included in this repository because database export files may be subject to licensing restrictions.

## Workflow

Run preprocessing and deduplication:

```bash
python src/llm_systematic_review_pipeline.py --phase prep --input data/your_wos_export.xlsx --outdir outputs
```

Run LLM-assisted coding:

```bash
python src/llm_systematic_review_pipeline.py --phase label --outdir outputs
```

Generate summary metrics:

```bash
python src/llm_systematic_review_pipeline.py --phase post --outdir outputs
```

Generate a manual-validation sample:

```bash
python src/llm_systematic_review_pipeline.py --phase validation-sample --outdir outputs --validation-sample-size 50
```

After filling the manual validation columns, compute agreement and correction rates:

```bash
python src/llm_systematic_review_pipeline.py --phase validation-report --outdir outputs --reviewed-validation-csv outputs/processed/manual_validation_sample_reviewed.csv
```

## Main Outputs

- `outputs/raw/wos_loaded.csv`: standardized imported records.
- `outputs/interim/wos_dedup.csv`: filtered and deduplicated records.
- `outputs/interim/labels.jsonl`: record-level LLM outputs.
- `outputs/processed/labeled_master.csv`: metadata joined with corrected labels.
- `outputs/processed/summary_metrics.json`: summary counts and rates.
- `outputs/processed/manual_validation_sample.csv`: records selected for human validation.
- `outputs/processed/manual_validation_report.json`: agreement and correction-rate metrics after manual review.

## Important Methodological Notes

The LLM is used for structured title/abstract coding only. It is not treated as an independent source of evidence.

The pipeline uses conservative coding rules:

- Ambiguous or implicit evidence is coded into simpler or less specific categories.
- `both` is used for corridor outputs only when both corridor/connectivity and pinchpoint/bottleneck evidence are explicit.
- `both` is used for seasonality only when summer and winter are explicitly studied or compared.
- Rule-based post-processing generates corrected fields (`corridor_outputs_fix`, `seasonality_fix`) for summary statistics.

Manual validation remains necessary. The repository includes a validation-sample workflow so authors can report manual correction rates and agreement metrics in the manuscript or supplementary materials.

## Suggested Citation

If you use or adapt this code, please cite the associated manuscript when available and reference this GitHub repository.
