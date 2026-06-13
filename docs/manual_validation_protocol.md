# Manual Validation Protocol

This protocol is intended to support reporting of coding reliability for the LLM-assisted review.

## Sampling Strategy

Review all records with high interpretive importance:

- `corridor_outputs_fix` in `both`, `pinchpoint`, or `barrier`
- `equity_tested = 1`
- `equity_actionability = 1`

Then review a stratified random sample from the remaining records. The default script draws 50 records, but this can be increased.

## Fields To Validate

For each sampled record, manually check title and abstract and fill:

- `manual_relevance_uhi_corridor`
- `manual_corridor_outputs`
- `manual_seasonality`
- `manual_equity_presence`
- `manual_equity_data_used`
- `manual_equity_tested`
- `manual_equity_actionability`
- `reviewer_notes`

Use the same controlled categories as the automated fields.

## Reliability Reporting

After manual review, run:

```bash
python src/llm_systematic_review_pipeline.py --phase validation-report --outdir outputs --reviewed-validation-csv outputs/processed/manual_validation_sample_reviewed.csv
```

Report:

- number and percentage of records manually reviewed
- manual correction rate by field
- percent agreement by field
- Cohen's kappa if two independent reviewers are used

## Limitations To Disclose

- Coding is based on titles and abstracts, not full texts.
- Some studies may discuss methods or equity analysis only in the full text.
- Terminology for corridors, bottlenecks, barriers, and ventilation networks is heterogeneous.
- Regex post-processing reduces some false positives but cannot eliminate all classification errors.

