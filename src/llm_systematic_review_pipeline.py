"""LLM-assisted systematic literature review pipeline.

This script processes Web of Science exports, removes duplicates, codes
titles/abstracts with a conservative LLM prompt, applies deterministic
post-processing rules, and prepares outputs for manual validation.

The workflow was designed for urban thermal corridor/network and equity
literature reviews, but the controlled vocabularies can be adapted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - convenience fallback for minimal environments
    def tqdm(iterable, **_: Any):
        return iterable


OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
BASE_SLEEP_SECONDS = float(os.getenv("BASE_SLEEP_SECONDS", "3.5"))
MAX_RETRY_PER_ITEM = int(os.getenv("MAX_RETRY_PER_ITEM", "12"))
BACKOFF_MIN_SECONDS = 4
BACKOFF_MAX_SECONDS = 90

INTERVENTION_VOCAB = [
    "Trees",
    "Street trees",
    "Parks/Green spaces",
    "Green roofs",
    "Cool roofs",
    "Cool pavements",
    "Shading/Canopies",
    "Water/Blue",
    "Ventilation corridors",
    "Building form/setback",
    "High albedo",
    "Permeable surfaces",
    "Urban greening (general)",
    "Policy/Zoning",
    "Cooling centers/Heat warning",
]

PROMPT_TEMPLATE = f"""You are a rigorous and conservative literature coder for urban heat island (UHI), urban thermal corridors, and thermal-network studies.

INPUT:
Title: {{title}}
Abstract: {{abstract}}

Rules:
- Be conservative. If evidence is ambiguous or not explicit, choose the simpler or less specific option and return empty lists for unknowns.
- Use only the title and abstract provided. Do not infer from outside knowledge.

- For corridor_outputs, choose exactly one:
  * "corridor only": the paper identifies/models corridors/connectivity but does not explicitly report pinchpoints, bottlenecks, chokepoints, or barriers.
  * "pinchpoint": the paper explicitly reports pinch points, bottlenecks, chokepoints, or constriction zones without also reporting a corridor/connectivity map.
  * "barrier": the paper explicitly reports barriers, obstacles, or blockage zones.
  * "both": the paper explicitly reports both corridors/connectivity and pinchpoints/bottlenecks. Do not select "both" unless both are clearly present.

- For seasonality, be strict:
  * "both" only if both summer and winter are explicitly studied or compared.
  * If only summer, hot season, or warm season is studied, return "summer".
  * If only winter or cold season is studied, return "winter".
  * If annual, year-round, or overall analysis is reported, return "annual".
  * If season is not specified, return "NA".

Return one strict JSON object with keys:
- relevance_uhi_corridor: 0 or 1
- methods: list of any of ["MSPA","MCR","Circuitscape","Linkage Mapper","graph-theory","CFD/wind","remote sensing","ML","others"]
- corridor_outputs: one of ["corridor only","pinchpoint","barrier","both"]
- seasonality: one of ["summer","winter","both","annual","NA"]
- equity_presence: 0 or 1
- equity_data_used: 0 or 1
- equity_tested: 0 or 1
- equity_actionability: 0 or 1
- vulnerable_groups: list chosen from ["low-income","elderly","children","race/ethnicity","migrants","others"]
- interventions: short string, no more than 15 words
- intervention_keywords: list of concise keywords chosen only from {INTERVENTION_VOCAB}
- study_countries: list of country names; return [] if unknown or multi-country unspecified
- study_cities: list of city names without country suffix; return [] if unknown
- years_covered: string, for example "2016-2022" or "2019"
- article_type: one of ["research","review","policy","opinion"]

Output JSON only. No extra commentary.
"""

METHODS_ORDER = [
    "MSPA",
    "MCR",
    "Circuitscape",
    "Linkage Mapper",
    "graph-theory",
    "CFD/wind",
    "remote sensing",
    "ML",
    "others",
]

METHOD_ALIASES = {
    "mspa": "MSPA",
    "mcr": "MCR",
    "minimum cumulative resistance": "MCR",
    "circuit": "Circuitscape",
    "circuitscape": "Circuitscape",
    "linkage mapper": "Linkage Mapper",
    "linkagemapper": "Linkage Mapper",
    "graph theory": "graph-theory",
    "graph-theory": "graph-theory",
    "graph": "graph-theory",
    "cfd/wind": "CFD/wind",
    "cfd": "CFD/wind",
    "wind": "CFD/wind",
    "remote sensing": "remote sensing",
    "satellite": "remote sensing",
    "machine learning": "ML",
    "ml": "ML",
}

INTERVENTION_NORMALIZATION = {
    "trees": "Trees",
    "street trees": "Street trees",
    "street-tree": "Street trees",
    "park": "Parks/Green spaces",
    "parks": "Parks/Green spaces",
    "green space": "Parks/Green spaces",
    "green roof": "Green roofs",
    "cool roof": "Cool roofs",
    "cool pavement": "Cool pavements",
    "cool paving": "Cool pavements",
    "shade": "Shading/Canopies",
    "canopy": "Shading/Canopies",
    "shading": "Shading/Canopies",
    "water": "Water/Blue",
    "blue": "Water/Blue",
    "ventilation corridor": "Ventilation corridors",
    "wind corridor": "Ventilation corridors",
    "airflow path": "Ventilation corridors",
    "building form": "Building form/setback",
    "setback": "Building form/setback",
    "urban form": "Building form/setback",
    "high albedo": "High albedo",
    "albedo": "High albedo",
    "permeable": "Permeable surfaces",
    "porous pavement": "Permeable surfaces",
    "urban greening": "Urban greening (general)",
    "greening": "Urban greening (general)",
    "policy": "Policy/Zoning",
    "zoning": "Policy/Zoning",
    "cooling center": "Cooling centers/Heat warning",
    "heat warning": "Cooling centers/Heat warning",
}

PINCH_PATTERN = re.compile(
    r"\b(pinch[\s-]*point|bottle[\s-]*neck|chok[e]?\s*point|constriction|critical\s+(node|link)|hot\s*spot)\b",
    re.IGNORECASE,
)
BARRIER_PATTERN = re.compile(r"\b(barrier|obstacle|blockage)\b", re.IGNORECASE)
CORRIDOR_PATTERN = re.compile(
    r"\b(corridor|ventilation\s+corridor|wind\s+corridor|cool(?:ing)?\s+corridor|green\s+corridor|"
    r"airflow\s+path|ventilation\s+path|connectivit(?:y|ies)\s+(?:network|corridor)|"
    r"network\s+analysis|UHI\s+network|thermal\s+network)\b",
    re.IGNORECASE,
)
SUMMER_PATTERN = re.compile(r"\b(summer|hot\s*season|warm\s*season)\b", re.IGNORECASE)
WINTER_PATTERN = re.compile(r"\b(winter|cold\s*season)\b", re.IGNORECASE)
ANNUAL_PATTERN = re.compile(r"\b(annual|year[-\s]*round|all\s*year|overall)\b", re.IGNORECASE)


@dataclass(frozen=True)
class OutputPaths:
    root: Path
    raw: Path
    interim: Path
    processed: Path
    figures: Path

    @classmethod
    def create(cls, root: str | Path) -> "OutputPaths":
        root_path = Path(root)
        paths = cls(
            root=root_path,
            raw=root_path / "raw",
            interim=root_path / "interim",
            processed=root_path / "processed",
            figures=root_path / "figures",
        )
        for path in paths.__dict__.values():
            path.mkdir(parents=True, exist_ok=True)
        return paths


def normalize_doi(value: Any) -> str | None:
    if pd.isna(value) or value is None:
        return None
    text = str(value).strip().lower()
    text = text.replace("https://doi.org/", "").replace("http://doi.org/", "")
    return text or None


def title_fingerprint(title: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "", str(title).lower())
    return hashlib.md5(normalized.encode("utf-8")).hexdigest()


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column not in df.columns:
            df[column] = None
    return df


def to_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except Exception:
        pass
    if ";" in text or "," in text:
        return [item.strip() for item in re.split(r"[;,]", text) if item.strip()]
    return [text]


def normalize_methods(value: Any) -> list[str]:
    output = set()
    for item in to_list(value):
        lower = item.lower()
        mapped = None
        for key, label in METHOD_ALIASES.items():
            if key in lower:
                mapped = label
                break
        output.add(mapped or "others")
    if not output:
        output.add("others")
    return sorted(output, key=METHODS_ORDER.index)


def normalize_intervention_keywords(value: Any) -> list[str]:
    normalized = []
    for item in [x.lower().strip() for x in to_list(value)]:
        match = None
        for key, label in INTERVENTION_NORMALIZATION.items():
            if key in item:
                match = label
                break
        if match is None:
            for label in INTERVENTION_VOCAB:
                if item == label.lower():
                    match = label
                    break
        if match:
            normalized.append(match)
    unique = []
    for label in INTERVENTION_VOCAB:
        if label in normalized and label not in unique:
            unique.append(label)
    return unique


def load_wos_table(path: str | Path) -> pd.DataFrame:
    input_path = Path(path)
    suffix = input_path.suffix.lower()
    if suffix in {".xls", ".xlsx"}:
        df = pd.read_excel(input_path, dtype=str)
    elif suffix == ".csv":
        df = pd.read_csv(input_path, dtype=str, encoding="utf-8", keep_default_na=False)
    else:
        raise ValueError("Input must be a .xls, .xlsx, or .csv file exported from Web of Science.")

    rename = {
        "Article Title": "title",
        "Title": "title",
        "TI": "title",
        "Abstract": "abstract",
        "AB": "abstract",
        "Publication Year": "year",
        "PY": "year",
        "DOI": "doi",
        "DI": "doi",
        "Document Type": "doc_type",
        "DT": "doc_type",
        "Author Keywords": "author_kw",
        "DE": "author_kw",
        "Keywords Plus": "keywords_plus",
        "ID": "keywords_plus",
        "Source Title": "journal",
        "SO": "journal",
        "Authors": "authors",
        "AU": "authors",
        "Affiliations": "affiliations",
        "C1": "affiliations",
    }
    df = df.rename(columns={column: rename.get(column, column) for column in df.columns})
    required = [
        "title",
        "abstract",
        "year",
        "doi",
        "doc_type",
        "author_kw",
        "keywords_plus",
        "journal",
        "authors",
        "affiliations",
    ]
    df = ensure_columns(df, required)
    df["doi_norm"] = df["doi"].apply(normalize_doi)
    df["title_fp"] = df["title"].apply(title_fingerprint)
    return df


def deduplicate_records(df: pd.DataFrame) -> pd.DataFrame:
    keep_types = {
        "article",
        "review",
        "article; early access",
        "review; early access",
        "early access",
        "articles",
        "reviews",
    }

    def keep_doc_type(value: Any) -> bool:
        if pd.isna(value) or value is None:
            return True
        text = str(value).lower()
        return any(doc_type in text for doc_type in keep_types)

    filtered = df[df["title"].notna()].copy()
    filtered = filtered[filtered["doc_type"].apply(keep_doc_type)].copy()

    with_doi = filtered[filtered["doi_norm"].notna()].sort_values("year", ascending=False)
    with_doi = with_doi.drop_duplicates(subset=["doi_norm"], keep="first")

    no_doi = filtered[filtered["doi_norm"].isna()].sort_values("year", ascending=False)
    no_doi = no_doi.drop_duplicates(subset=["title_fp"], keep="first")

    return pd.concat([with_doi, no_doi], ignore_index=True)


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Set it in the environment before running label phase.")
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("The openai package is required for label phase. Install requirements.txt.") from exc
    return OpenAI(api_key=api_key)


def llm_code_record(client, title: str, abstract: str):
    title_short = (title or "")[:600]
    abstract_short = (abstract or "")[:5000]
    return client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {
                "role": "user",
                "content": PROMPT_TEMPLATE.format(title=title_short, abstract=abstract_short),
            }
        ],
        temperature=0.0,
        response_format={"type": "json_object"},
    )


def fix_corridor_output(title: str, abstract: str, current: Any) -> str:
    text = f"{title or ''} {abstract or ''}".lower()
    has_pinch = bool(PINCH_PATTERN.search(text))
    has_barrier = bool(BARRIER_PATTERN.search(text))
    has_corridor = bool(CORRIDOR_PATTERN.search(text))
    current_text = (current or "").strip().lower()

    if has_corridor and has_pinch:
        return "both"
    if has_pinch and not has_corridor:
        return "pinchpoint"
    if has_barrier:
        return "barrier"
    if has_corridor:
        return "corridor only"
    if current_text in {"both", "pinchpoint", "barrier", "corridor only"}:
        return "corridor only" if current_text == "both" else current_text
    return "corridor only"


def fix_seasonality(current: Any, title: str = "", abstract: str = "") -> str:
    text = f"{title or ''} {abstract or ''}"
    has_summer = bool(SUMMER_PATTERN.search(text))
    has_winter = bool(WINTER_PATTERN.search(text))
    has_annual = bool(ANNUAL_PATTERN.search(text))
    if has_summer and has_winter:
        return "both"
    if has_summer and not has_winter:
        return "summer"
    if has_winter and not has_summer:
        return "winter"
    if has_annual:
        return "annual"
    current_text = (current or "").strip().lower()
    if current_text in {"summer", "winter", "both", "annual"}:
        return current_text
    return "NA"


def run_labeling(df: pd.DataFrame, jsonl_path: Path, sleep_seconds: float = BASE_SLEEP_SECONDS) -> None:
    client = get_openai_client()
    completed = set()
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    key = row.get("doi_norm") or row.get("title_fp")
                    if key:
                        completed.add(key)
                except json.JSONDecodeError:
                    pass

    from openai import APIConnectionError, APIError, RateLimitError

    whitelist = {
        "relevance_uhi_corridor",
        "methods",
        "corridor_outputs",
        "corridor_outputs_fix",
        "seasonality",
        "seasonality_fix",
        "equity_presence",
        "equity_data_used",
        "equity_tested",
        "equity_actionability",
        "vulnerable_groups",
        "interventions",
        "intervention_keywords",
        "study_countries",
        "study_cities",
        "years_covered",
        "article_type",
        "title_fp",
        "doi_norm",
    }

    with jsonl_path.open("a", encoding="utf-8") as handle:
        for _, row in tqdm(df.iterrows(), total=len(df), desc="LLM labeling"):
            key = row.get("doi_norm") or row.get("title_fp")
            if key in completed:
                continue

            title = row.get("title", "")
            abstract = row.get("abstract", "")
            attempt = 0
            backoff = sleep_seconds
            while True:
                try:
                    response = llm_code_record(client, title, abstract)
                    payload = json.loads(response.choices[0].message.content)
                    payload["title_fp"] = row["title_fp"]
                    payload["doi_norm"] = row.get("doi_norm")
                    payload["corridor_outputs_fix"] = fix_corridor_output(
                        title, abstract, payload.get("corridor_outputs")
                    )
                    payload["seasonality_fix"] = fix_seasonality(
                        payload.get("seasonality"), title, abstract
                    )
                    payload = {field: payload.get(field) for field in whitelist}
                    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    handle.flush()
                    time.sleep(sleep_seconds)
                    break
                except RateLimitError as exc:
                    if "insufficient_quota" in str(exc) or "check your plan and billing" in str(exc):
                        raise
                    attempt += 1
                    if attempt > MAX_RETRY_PER_ITEM:
                        raise
                    backoff = min(max(backoff * 1.7, BACKOFF_MIN_SECONDS), BACKOFF_MAX_SECONDS)
                    time.sleep(backoff + random.uniform(0, 1.5))
                except (APIConnectionError, APIError) as exc:
                    attempt += 1
                    if attempt > MAX_RETRY_PER_ITEM:
                        error = {
                            "title_fp": row["title_fp"],
                            "doi_norm": row.get("doi_norm"),
                            "error": f"API error after retries: {str(exc)[:300]}",
                        }
                        handle.write(json.dumps(error, ensure_ascii=False) + "\n")
                        handle.flush()
                        break
                    backoff = min(max(backoff * 1.7, BACKOFF_MIN_SECONDS), BACKOFF_MAX_SECONDS)
                    time.sleep(backoff + random.uniform(0, 1.5))


def assemble_master(df_meta: pd.DataFrame, jsonl_path: Path, out_csv: Path) -> pd.DataFrame:
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    labels = pd.DataFrame(rows)
    if "error" in labels.columns:
        labels = labels[~labels["error"].notna()].copy()

    for column in [
        "equity_presence",
        "equity_data_used",
        "equity_tested",
        "equity_actionability",
        "relevance_uhi_corridor",
    ]:
        if column in labels.columns:
            labels[column] = pd.to_numeric(labels[column], errors="coerce").fillna(0).astype(int)
        else:
            labels[column] = 0

    labels["methods"] = labels["methods"].apply(normalize_methods) if "methods" in labels.columns else [[]] * len(labels)
    labels["vulnerable_groups"] = (
        labels["vulnerable_groups"].apply(to_list) if "vulnerable_groups" in labels.columns else [[]] * len(labels)
    )
    labels["study_countries"] = (
        labels["study_countries"].apply(to_list) if "study_countries" in labels.columns else [[]] * len(labels)
    )
    labels["study_cities"] = (
        labels["study_cities"].apply(to_list) if "study_cities" in labels.columns else [[]] * len(labels)
    )
    labels["intervention_keywords"] = (
        labels["intervention_keywords"].apply(normalize_intervention_keywords)
        if "intervention_keywords" in labels.columns
        else [[]] * len(labels)
    )

    meta_min = df_meta[["title", "abstract", "doi_norm", "title_fp"]].copy()
    labels = labels.merge(meta_min, on=["doi_norm", "title_fp"], how="left")
    labels["seasonality_fix"] = labels.apply(
        lambda row: fix_seasonality(row.get("seasonality_fix") or row.get("seasonality"), row.get("title", ""), row.get("abstract", "")),
        axis=1,
    )
    labels["corridor_outputs_fix"] = labels.apply(
        lambda row: fix_corridor_output(row.get("title", ""), row.get("abstract", ""), row.get("corridor_outputs_fix") or row.get("corridor_outputs")),
        axis=1,
    )

    labels = labels.drop(columns=["title", "abstract"])
    meta = df_meta[["title", "abstract", "year", "journal", "doc_type", "doi_norm", "title_fp"]].copy()
    table = labels.merge(meta, on=["doi_norm", "title_fp"], how="left")
    table["year"] = pd.to_numeric(table["year"], errors="coerce")
    table.to_csv(out_csv, index=False)
    return table


def summarize_outputs(table: pd.DataFrame, paths: OutputPaths) -> None:
    relevant = table[table["relevance_uhi_corridor"] == 1].copy()
    summary = {
        "total_records": int(len(table)),
        "relevant_records": int(len(relevant)),
        "corridor_outputs": relevant["corridor_outputs_fix"].value_counts(dropna=False).to_dict()
        if len(relevant)
        else {},
        "seasonality": relevant["seasonality_fix"].value_counts(dropna=False).to_dict()
        if len(relevant)
        else {},
        "equity_presence_rate": float(relevant["equity_presence"].mean()) if len(relevant) else 0.0,
        "equity_data_used_rate": float(relevant["equity_data_used"].mean()) if len(relevant) else 0.0,
        "equity_tested_rate": float(relevant["equity_tested"].mean()) if len(relevant) else 0.0,
        "equity_actionability_rate": float(relevant["equity_actionability"].mean()) if len(relevant) else 0.0,
    }
    with (paths.processed / "summary_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)


def create_validation_sample(
    table: pd.DataFrame,
    out_csv: Path,
    random_sample_size: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    high_impact = table[
        (table["corridor_outputs_fix"].isin(["both", "pinchpoint", "barrier"]))
        | (table["equity_tested"] == 1)
        | (table["equity_actionability"] == 1)
    ].copy()
    remaining = table.drop(index=high_impact.index, errors="ignore").copy()
    sample_n = min(random_sample_size, len(remaining))
    sampled = remaining.sample(n=sample_n, random_state=seed) if sample_n > 0 else remaining.head(0)
    validation = pd.concat([high_impact, sampled], ignore_index=True).drop_duplicates(
        subset=["doi_norm", "title_fp"]
    )
    validation["manual_relevance_uhi_corridor"] = ""
    validation["manual_corridor_outputs"] = ""
    validation["manual_seasonality"] = ""
    validation["manual_equity_presence"] = ""
    validation["manual_equity_data_used"] = ""
    validation["manual_equity_tested"] = ""
    validation["manual_equity_actionability"] = ""
    validation["reviewer_notes"] = ""
    validation.to_csv(out_csv, index=False)
    return validation


def compute_validation_report(reviewed_csv: Path, out_json: Path) -> dict[str, Any]:
    reviewed = pd.read_csv(reviewed_csv)
    metrics: dict[str, Any] = {"reviewed_records": int(len(reviewed))}
    comparisons = {
        "relevance_uhi_corridor": "manual_relevance_uhi_corridor",
        "corridor_outputs_fix": "manual_corridor_outputs",
        "seasonality_fix": "manual_seasonality",
        "equity_presence": "manual_equity_presence",
        "equity_data_used": "manual_equity_data_used",
        "equity_tested": "manual_equity_tested",
        "equity_actionability": "manual_equity_actionability",
    }
    for auto_col, manual_col in comparisons.items():
        if manual_col not in reviewed.columns:
            continue
        mask = reviewed[manual_col].notna() & (reviewed[manual_col].astype(str).str.strip() != "")
        subset = reviewed.loc[mask, [auto_col, manual_col]].copy()
        if subset.empty:
            continue
        subset[auto_col] = subset[auto_col].astype(str).str.strip().str.lower()
        subset[manual_col] = subset[manual_col].astype(str).str.strip().str.lower()
        agreement = (subset[auto_col] == subset[manual_col]).mean()
        metrics[f"{auto_col}_reviewed_n"] = int(len(subset))
        metrics[f"{auto_col}_percent_agreement"] = float(agreement)
        metrics[f"{auto_col}_manual_correction_rate"] = float(1 - agreement)
    with out_json.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LLM-assisted systematic literature review pipeline.")
    parser.add_argument("--phase", choices=["prep", "label", "post", "validation-sample", "validation-report", "all"], required=True)
    parser.add_argument("--input", help="Web of Science export as .xls, .xlsx, or .csv")
    parser.add_argument("--outdir", default="outputs", help="Output directory")
    parser.add_argument("--max-records", type=int, default=None, help="Optional debugging limit")
    parser.add_argument("--validation-sample-size", type=int, default=50)
    parser.add_argument("--reviewed-validation-csv", help="Filled validation sample CSV for validation-report phase")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = OutputPaths.create(args.outdir)
    path_loaded = paths.raw / "wos_loaded.csv"
    path_dedup = paths.interim / "wos_dedup.csv"
    path_labels = paths.interim / "labels.jsonl"
    path_master = paths.processed / "labeled_master.csv"
    path_validation = paths.processed / "manual_validation_sample.csv"
    path_validation_report = paths.processed / "manual_validation_report.json"

    if args.phase in {"prep", "all"}:
        if not args.input:
            raise SystemExit("--input is required for prep/all phases.")
        raw = load_wos_table(args.input)
        if args.max_records:
            raw = raw.head(args.max_records)
        raw.to_csv(path_loaded, index=False)
        deduped = deduplicate_records(raw)
        deduped.to_csv(path_dedup, index=False)
        print(f"Loaded {len(raw)} records; retained {len(deduped)} records after document-type filtering and deduplication.")
        if args.phase == "prep":
            return

    if args.phase in {"label", "all"}:
        if not path_dedup.exists():
            raise SystemExit("Missing wos_dedup.csv. Run --phase prep first.")
        deduped = pd.read_csv(path_dedup, dtype=str, keep_default_na=False)
        if args.max_records:
            deduped = deduped.head(args.max_records)
        run_labeling(deduped, path_labels)
        table = assemble_master(deduped, path_labels, path_master)
        print(f"Wrote labeled master table with {len(table)} records.")
        if args.phase == "label":
            return

    if args.phase in {"post", "all"}:
        if not path_master.exists():
            if not path_dedup.exists() or not path_labels.exists():
                raise SystemExit("Missing labeled outputs. Run prep and label first.")
            deduped = pd.read_csv(path_dedup, dtype=str, keep_default_na=False)
            table = assemble_master(deduped, path_labels, path_master)
        else:
            table = pd.read_csv(path_master)
        summarize_outputs(table, paths)
        print(f"Wrote summary metrics to {paths.processed / 'summary_metrics.json'}.")
        if args.phase == "post":
            return

    if args.phase in {"validation-sample", "all"}:
        if not path_master.exists():
            raise SystemExit("Missing labeled_master.csv. Run label phase first.")
        table = pd.read_csv(path_master)
        validation = create_validation_sample(
            table,
            path_validation,
            random_sample_size=args.validation_sample_size,
        )
        print(f"Wrote manual validation sample with {len(validation)} records to {path_validation}.")
        if args.phase == "validation-sample":
            return

    if args.phase == "validation-report":
        if not args.reviewed_validation_csv:
            raise SystemExit("--reviewed-validation-csv is required for validation-report phase.")
        metrics = compute_validation_report(Path(args.reviewed_validation_csv), path_validation_report)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
