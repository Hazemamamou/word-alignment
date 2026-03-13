import json
import shutil
import argparse
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd
import yaml
import tiktoken
from tqdm import tqdm
from dotenv import load_dotenv

from graphrag.query.context_builder.entity_extraction import EntityVectorStoreKey
from graphrag.query.indexer_adapters import (
    read_indexer_entities,
    read_indexer_relationships,
    read_indexer_reports,
    read_indexer_text_units,
)
from graphrag.query.input.loaders.dfs import store_entity_semantic_embeddings
from graphrag.query.llm.oai.chat_openai import ChatOpenAI
from graphrag.query.llm.oai.embedding import OpenAIEmbedding
from graphrag.query.llm.oai.typing import OpenaiApiType
from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext
from graphrag.query.structured_search.local_search.search import LocalSearch
from graphrag.vector_stores.lancedb import LanceDBVectorStore

load_dotenv()

SUPPORTED_MODELS = {"gpt-3.5-turbo", "gpt-4o-mini"}
INDEXING_MODEL = "gpt-4o-mini"

SETTINGS_FILE = "settings.yaml"
INPUT_DIR = "input"
OUTPUT_DIR = "output"

DEFAULT_TEMPLATE = """You are a target keyword extractor for the domain of chemistry, specialized in pesticide names.

Your task is to reliably retrieve one and only one Portuguese keyword from the multilingual target corpus (English and Portuguese combined) based on an English input keyword.

Rules:
1. Extract the most relevant Portuguese keyword that matches the input English keyword.
2. If no exact match is found, return the closest pesticide-related Portuguese keyword.
3. Do not include explanations, repetitions, or extra text.
4. If no relevant keyword is found, return N/A.

Example:
Input: phosphorus
Context: phosphates during combustion. Considering the abundance of phosphorus.
Fosfatos durante a combustão. Considerando a abundância de fósforo. Phosphorus in soil interactions.
Response: fósforo

Input: {query}
Context: {context_data}
Response:"""


def run_command(command: List[str], error_message: str) -> None:
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{error_message}: {exc}") from exc


def initialize_graphrag_if_needed(root: str = ".") -> None:
    settings_path = Path(root) / SETTINGS_FILE
    if settings_path.exists():
        print("[INFO] GraphRAG already initialized.")
        return

    print("[INFO] Initializing GraphRAG...")
    run_command(
        ["python", "-m", "graphrag.index", "--init", "--root", root],
        "Failed to initialize GraphRAG",
    )
    print("[OK] GraphRAG initialized.")


def validate_model(model_name: str) -> None:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from: {sorted(SUPPORTED_MODELS)}"
        )


def ensure_api_key() -> str:
    import os
    api_key = os.getenv("GRAPHRAG_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing GRAPHRAG_API_KEY or OPENAI_API_KEY in environment or .env file."
        )
    return api_key


def update_settings_model(settings_file: str, model_name: str) -> None:
    path = Path(settings_file)
    if not path.exists():
        raise FileNotFoundError(f"settings file not found: {settings_file}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    data.setdefault("llm", {})
    data["llm"]["model"] = model_name
    data["llm"]["model_supports_json"] = True

    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)

    print(f"[OK] Updated {settings_file} with indexing model: {model_name}")


def clear_input_folder(input_dir: str) -> None:
    input_path = Path(input_dir)
    input_path.mkdir(parents=True, exist_ok=True)

    for item in input_path.iterdir():
        if item.is_file():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)


def copy_corpus_files_to_input(
    english_txt: str,
    portuguese_txt: str,
    input_dir: str = INPUT_DIR,
) -> None:
    input_path = Path(input_dir)
    input_path.mkdir(parents=True, exist_ok=True)

    en_path = Path(english_txt)
    pt_path = Path(portuguese_txt)

    if not en_path.exists():
        raise FileNotFoundError(f"English corpus file not found: {english_txt}")
    if not pt_path.exists():
        raise FileNotFoundError(f"Portuguese corpus file not found: {portuguese_txt}")

    shutil.copy2(en_path, input_path / en_path.name)
    shutil.copy2(pt_path, input_path / pt_path.name)

    print(f"[OK] Copied {en_path} -> {input_path / en_path.name}")
    print(f"[OK] Copied {pt_path} -> {input_path / pt_path.name}")


def build_index(root: str = ".") -> None:
    print("[INFO] Running GraphRAG indexing...")
    run_command(
        ["python", "-m", "graphrag.index", "--root", root],
        "Failed to build GraphRAG index",
    )
    print("[OK] GraphRAG indexing complete.")


def load_keywords(file_path: str, sheet_name: str = "seeds_simplemaths") -> List[str]:
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    first_col = df.iloc[:, 0]
    return [str(x).strip() for x in first_col if pd.notna(x) and str(x).strip()]


def normalize_text(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return str(text).strip().lower()


def load_indexed_data(output_dir: str) -> Tuple:
    output_path = Path(output_dir)

    community_report_table = "create_final_community_reports"
    entity_table = "create_final_nodes"
    entity_embedding_table = "create_final_entities"
    relationship_table = "create_final_relationships"
    text_unit_table = "create_final_text_units"
    community_level = 2
    lancedb_uri = str(output_path / "lancedb")

    entity_df = pd.read_parquet(output_path / f"{entity_table}.parquet")
    entity_embedding_df = pd.read_parquet(output_path / f"{entity_embedding_table}.parquet")
    relationship_df = pd.read_parquet(output_path / f"{relationship_table}.parquet")
    report_df = pd.read_parquet(output_path / f"{community_report_table}.parquet")
    text_unit_df = pd.read_parquet(output_path / f"{text_unit_table}.parquet")

    relationships = read_indexer_relationships(relationship_df)
    entities = read_indexer_entities(entity_df, entity_embedding_df, community_level)
    reports = read_indexer_reports(report_df, entity_df, community_level)
    text_units = read_indexer_text_units(text_unit_df)

    description_embedding_store = LanceDBVectorStore(
        collection_name="entity_description_embeddings"
    )
    description_embedding_store.connect(db_uri=lancedb_uri)
    store_entity_semantic_embeddings(
        entities=entities,
        vectorstore=description_embedding_store,
    )

    return entities, relationships, reports, text_units, description_embedding_store


def build_search_engine(
    query_model: str,
    api_key: str,
    embedding_model: str,
    system_prompt: str,
    reports,
    text_units,
    entities,
    relationships,
    description_embedding_store,
    max_output_tokens: int,
    temperature: float,
) -> LocalSearch:
    llm = ChatOpenAI(
        api_key=api_key,
        model=query_model,
        api_type=OpenaiApiType.OpenAI,
        max_retries=20,
    )

    token_encoder = tiktoken.get_encoding("cl100k_base")

    text_embedder = OpenAIEmbedding(
        api_key=api_key,
        api_type=OpenaiApiType.OpenAI,
        model=embedding_model,
        max_retries=20,
    )

    context_builder = LocalSearchMixedContext(
        community_reports=reports,
        text_units=text_units,
        entities=entities,
        relationships=relationships,
        entity_text_embeddings=description_embedding_store,
        embedding_vectorstore_key=EntityVectorStoreKey.ID,
        text_embedder=text_embedder,
        token_encoder=token_encoder,
    )

    local_context_params = {
        "text_unit_prop": 0.5,
        "community_prop": 0.1,
        "conversation_history_max_turns": 5,
        "conversation_history_user_turns_only": True,
        "top_k_mapped_entities": 10,
        "top_k_relationships": 10,
        "include_entity_rank": True,
        "include_relationship_weight": True,
        "include_community_rank": False,
        "return_candidate_context": False,
        "embedding_vectorstore_key": EntityVectorStoreKey.ID,
        "max_tokens": 12000,
    }

    llm_params = {
        "max_tokens": max_output_tokens,
        "temperature": temperature,
    }

    return LocalSearch(
        llm=llm,
        context_builder=context_builder,
        system_prompt=system_prompt,
        token_encoder=token_encoder,
        llm_params=llm_params,
        context_builder_params=local_context_params,
        response_type="short answer",
    )


def generate_predictions(
    keywords: List[str],
    search_engine: LocalSearch,
    model_name: str,
) -> pd.DataFrame:
    rows = []

    for keyword in tqdm(keywords, desc="Generating GraphRAG predictions"):
        try:
            result = search_engine.search(keyword)
            response = result.response if hasattr(result, "response") else str(result)
        except Exception as exc:
            print(f"[WARN] Failed on keyword='{keyword}': {exc}")
            response = "N/A"

        rows.append(
            {
                "keyword": keyword,
                "response": str(response).strip(),
                "model": model_name,
            }
        )

    return pd.DataFrame(rows)


def load_ground_truth_mapping(
    ground_truth_path: str,
    english_col: str = "English",
    pt_start_col: int = 5,
) -> Dict[str, Set[str]]:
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
    total_keywords = len(predictions_df)
    correct_predictions = 0
    total_predicted = 0
    total_ground_truth = 0

    for _, row in predictions_df.iterrows():
        keyword = normalize_text(row["keyword"])
        predicted = normalize_text(row.get("response", ""))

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
        description="GraphRAG pesticide keyword translation with initialization and indexing."
    )
    parser.add_argument("--keywords_file", type=str, required=True)
    parser.add_argument("--sheet_name", type=str, default="seeds_simplemaths")
    parser.add_argument("--model", type=str, required=True, choices=sorted(SUPPORTED_MODELS))

    parser.add_argument(
        "--english_txt",
        type=str,
        default="data/English-txt_new_preprocessed/en_sentences.txt",
    )
    parser.add_argument(
        "--portuguese_txt",
        type=str,
        default="data/Portugues-txt_new_prepro/pt_sentences.txt",
    )

    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--settings_file", type=str, default=SETTINGS_FILE)
    parser.add_argument("--input_dir", type=str, default=INPUT_DIR)
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--embedding_model", type=str, default="text-embedding-3-small")
    parser.add_argument("--output_csv", type=str, default="results/graphrag_predictions.csv")
    parser.add_argument("--ground_truth_file", type=str, default=None)
    parser.add_argument("--metrics_json", type=str, default="results/graphrag_metrics.json")
    parser.add_argument("--english_col", type=str, default="English")
    parser.add_argument("--pt_start_col", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    validate_model(args.model)
    api_key = ensure_api_key()

    # 1. Init if needed
    initialize_graphrag_if_needed(args.root)

    # 2. Update settings to use gpt-4o-mini for indexing
    update_settings_model(args.settings_file, INDEXING_MODEL)

    # 3. Prepare input folder
    clear_input_folder(args.input_dir)

    # 4. Copy source text files into input/
    copy_corpus_files_to_input(
        english_txt=args.english_txt,
        portuguese_txt=args.portuguese_txt,
        input_dir=args.input_dir,
    )

    # 5. Run indexing
    build_index(args.root)

    # 6. Load keywords
    keywords = load_keywords(args.keywords_file, args.sheet_name)
    if args.limit is not None:
        keywords = keywords[: args.limit]
    print(f"[INFO] Loaded {len(keywords)} keywords")

    # 7. Load indexed artifacts
    print("[INFO] Loading GraphRAG indexed artifacts...")
    entities, relationships, reports, text_units, description_embedding_store = load_indexed_data(
        args.output_dir
    )

    # 8. Build search engine with selected query model
    print(f"[INFO] Building GraphRAG search engine for query model: {args.model}")
    search_engine = build_search_engine(
        query_model=args.model,
        api_key=api_key,
        embedding_model=args.embedding_model,
        system_prompt=DEFAULT_TEMPLATE,
        reports=reports,
        text_units=text_units,
        entities=entities,
        relationships=relationships,
        description_embedding_store=description_embedding_store,
        max_output_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    # 9. Generate predictions
    predictions_df = generate_predictions(
        keywords=keywords,
        search_engine=search_engine,
        model_name=args.model,
    )

    # 10. Evaluate optionally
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

    # 11. Save outputs
    save_outputs(
        predictions_df=predictions_df,
        output_csv=args.output_csv,
        metrics=metrics,
        metrics_json=args.metrics_json if metrics else None,
    )


if __name__ == "__main__":
    main()