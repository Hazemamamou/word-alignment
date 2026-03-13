import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

SUPPORTED_MODELS = {"gpt-3.5-turbo", "gpt-4o-mini"}

DEFAULT_TEMPLATE = """You are a target keyword extractor for the domain of chemistry, specialized in pesticide names.

Your task is to return one and only one Portuguese keyword that is the best translation of the given English input term.

Rules:
1. Return exactly one answer.
2. Do not explain your answer.
3. Do not use bullet points.
4. Do not add extra text.
5. If the term is already commonly used unchanged in Portuguese, return that term.
6. If you are unsure, return the closest valid pesticide/chemistry Portuguese term.

Examples:
Input: phosphorus
Response: fósforo

Input: insecticide
Response: inseticida

Input: herbicide
Response: herbicida

Input: {input_term}
Response:"""


def normalize_text(text: object) -> str:
    """Normalize text for comparison."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return str(text).strip().lower()


def ensure_api_key() -> str:
    """Load and validate OPENAI_API_KEY."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY not found. Put it in your environment or in a .env file."
        )
    return api_key


def validate_model(model_name: str) -> None:
    """Validate supported model choice."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from: {sorted(SUPPORTED_MODELS)}"
        )


def load_keywords(file_path: str, sheet_name: str = "seeds_simplemaths") -> List[str]:
    """
    Load keywords from the first column of an Excel sheet.
    """
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    first_col = df.iloc[:, 0]
    keywords = [str(x).strip() for x in first_col if pd.notna(x) and str(x).strip()]
    return keywords


def build_model(model_name: str, temperature: float, max_tokens: int) -> ChatOpenAI:
    """Initialize ChatOpenAI model."""
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=ensure_api_key(),
    )


def query_model(model: ChatOpenAI, keyword: str, template: str) -> str:
    """Query the model for a single keyword."""
    prompt = template.format(input_term=keyword)
    response = model.invoke(prompt)
    text = response.content if hasattr(response, "content") else str(response)
    return str(text).strip()


def generate_predictions(
    keywords: List[str],
    model_name: str,
    template: str,
    temperature: float,
    max_tokens: int,
) -> pd.DataFrame:
    """Generate predictions for all keywords."""
    model = build_model(model_name=model_name, temperature=temperature, max_tokens=max_tokens)

    rows = []
    for keyword in tqdm(keywords, desc="Generating predictions"):
        try:
            response = query_model(model, keyword, template)
        except Exception as exc:
            print(f"[WARN] Failed on keyword='{keyword}': {exc}")
            response = "N/A"

        rows.append(
            {
                "keyword": keyword,
                "response": response,
                "model": model_name,
            }
        )

    return pd.DataFrame(rows)


def load_ground_truth_mapping(
    ground_truth_path: str,
    english_col: str = "English",
    pt_start_col: int = 5,
) -> Dict[str, Set[str]]:
    """
    Load ground truth mapping from English -> set of Portuguese translations.

    Assumes:
    - one column named English
    - Portuguese variants begin from column index pt_start_col onward
    """
    df = pd.read_excel(ground_truth_path)

    if english_col not in df.columns:
        raise ValueError(f"Column '{english_col}' not found in ground truth file.")

    mapping: Dict[str, Set[str]] = {}

    for _, row in df.iterrows():
        en = normalize_text(row[english_col])
        if not en:
            continue

        pt_values = row.iloc[pt_start_col:].tolist()
        pt_set = {
            normalize_text(v)
            for v in pt_values
            if normalize_text(v)
        }

        if en not in mapping:
            mapping[en] = set()
        mapping[en].update(pt_set)

    return mapping


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    ground_truth_map: Dict[str, Set[str]],
) -> Dict[str, float]:
    """
    Evaluate predictions.

    Metrics:
    - accuracy   = correct / total keywords
    - precision  = correct / total predicted non-empty
    - recall     = correct / total ground-truth entries
    - f1-score
    """
    total_keywords = len(predictions_df)
    correct_predictions = 0
    total_predicted = 0
    total_ground_truth = 0

    for _, row in predictions_df.iterrows():
        keyword = normalize_text(row["keyword"])
        predicted = normalize_text(row["response"])

        gt_set = ground_truth_map.get(keyword, set())
        total_ground_truth += len(gt_set)

        if predicted and predicted != "n/a":
            total_predicted += 1
            if predicted in gt_set:
                correct_predictions += 1

    accuracy = correct_predictions / total_keywords if total_keywords > 0 else 0.0
    precision = correct_predictions / total_predicted if total_predicted > 0 else 0.0
    recall = correct_predictions / total_ground_truth if total_ground_truth > 0 else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
        "correct_predictions": int(correct_predictions),
        "total_keywords": int(total_keywords),
        "total_predicted": int(total_predicted),
        "total_ground_truth": int(total_ground_truth),
    }


def save_outputs(
    predictions_df: pd.DataFrame,
    output_csv: str,
    metrics: Optional[Dict[str, float]] = None,
    metrics_json: Optional[str] = None,
) -> None:
    """Save predictions and optional metrics."""
    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"[OK] Saved predictions to: {output_path}")

    if metrics and metrics_json:
        metrics_path = Path(metrics_json)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"[OK] Saved metrics to: {metrics_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="NoRAG pesticide keyword translation with OpenAI models."
    )
    parser.add_argument(
        "--keywords_file",
        type=str,
        required=True,
        help="Path to Excel file containing seed keywords.",
    )
    parser.add_argument(
        "--sheet_name",
        type=str,
        default="seeds_simplemaths",
        help="Excel sheet name for seed keywords.",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=sorted(SUPPORTED_MODELS),
        help="Model to use.",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="results/norag_predictions.csv",
        help="Path to save predictions CSV.",
    )
    parser.add_argument(
        "--ground_truth_file",
        type=str,
        default=None,
        help="Optional Excel file for evaluation.",
    )
    parser.add_argument(
        "--metrics_json",
        type=str,
        default="results/norag_metrics.json",
        help="Path to save metrics JSON if evaluation is enabled.",
    )
    parser.add_argument(
        "--english_col",
        type=str,
        default="English",
        help="English column name in the ground truth file.",
    )
    parser.add_argument(
        "--pt_start_col",
        type=int,
        default=5,
        help="Ground truth Portuguese columns start index (default: 5).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Model temperature.",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=64,
        help="Max output tokens.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of keywords.",
    )

    args = parser.parse_args()

    validate_model(args.model)
    ensure_api_key()

    keywords = load_keywords(args.keywords_file, args.sheet_name)
    if args.limit is not None:
        keywords = keywords[: args.limit]

    print(f"[INFO] Loaded {len(keywords)} keywords from {args.keywords_file}")

    predictions_df = generate_predictions(
        keywords=keywords,
        model_name=args.model,
        template=DEFAULT_TEMPLATE,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    metrics = None
    if args.ground_truth_file:
        ground_truth_map = load_ground_truth_mapping(
            ground_truth_path=args.ground_truth_file,
            english_col=args.english_col,
            pt_start_col=args.pt_start_col,
        )
        metrics = evaluate_predictions(predictions_df, ground_truth_map)

        print("\nEvaluation Metrics")
        print("------------------")
        for key, value in metrics.items():
            print(f"{key}: {value}")

    save_outputs(
        predictions_df=predictions_df,
        output_csv=args.output_csv,
        metrics=metrics,
        metrics_json=args.metrics_json if metrics else None,
    )


if __name__ == "__main__":
    main()