import json
import re
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()

SUPPORTED_MODELS = {"gpt-3.5-turbo", "gpt-4o-mini"}

TEMPLATE1 = """You are a target keyword extractor for the domain of chemistry, specialized in pesticide names.

Your task is to reliably retrieve one Portuguese keyword from the target corpus based on the English keyword from the source corpus.

Look at the example below.

Example:
Input: phosphorus
Source context: phosphates during combustion. Considering the abundance of phosphorus.
Target context: Fosfatos durante a combustão. Considerando a abundância de fósforo.
Response: fósforo

Input: {input_term}
Source context: {source_key_phrases}
Target context: {target_key_phrases}
Response:"""

TEMPLATE2 = """You are a target keyword extractor for the domain of chemistry, specialized in pesticide names.

Your task is to return one and only one Portuguese keyword from the target corpus based on the source keyword and retrieved contexts.

Rules:
1. Return exactly one answer.
2. Do not explain your answer.
3. Do not include extra text.
4. If no exact match is found, return the closest relevant Portuguese pesticide/chemistry keyword.
5. If nothing relevant is found, return N/A.

Example:
Input: phosphorus
Source context: phosphates during combustion. Considering the abundance of phosphorus.
Target context: Fosfatos durante a combustão. Considerando a abundância de fósforo.
Response: fósforo

Input: {input_term}
Source context: {source_key_phrases}
Target context: {target_key_phrases}
Response:"""


def normalize_text(text: object) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    return str(text).strip().lower()


def validate_model(model_name: str) -> None:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from: {sorted(SUPPORTED_MODELS)}"
        )


def clean_text(text: str) -> str:
    """Remove XML/HTML-like tags and normalize whitespace."""
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_english_json_sentences(json_path: str) -> pd.DataFrame:
    """
    Load English corpus from a JSON file containing a list of objects:
    [
      {"id": "en_0", "text": "..."},
      ...
    ]
    """
    path = Path(json_path)
    if not path.exists():
        raise FileNotFoundError(f"English JSON file not found: {json_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("English JSON must contain a list of records.")

    rows = []
    for item in data:
        if not isinstance(item, dict):
            continue
        text = clean_text(str(item.get("text", "")).strip())
        if text:
            rows.append(
                {
                    "doc_id": item.get("id", ""),
                    "text": text,
                }
            )

    if not rows:
        raise ValueError(f"No valid English text records found in {json_path}")

    return pd.DataFrame(rows)


def split_plain_text_into_sentences(text: str) -> List[str]:
    """
    Light sentence splitting for Portuguese plain text.
    Keeps things simple and robust.
    """
    text = clean_text(text)
    if not text:
        return []

    # Split on punctuation followed by whitespace and uppercase/digit-ish continuation
    parts = re.split(r"(?<=[\.\!\?\:])\s+", text)
    parts = [p.strip() for p in parts if p.strip()]
    return parts


def load_portuguese_text_sentences(txt_path: str) -> pd.DataFrame:
    """
    Load Portuguese corpus from a plain text file and split into sentence-like units.
    """
    path = Path(txt_path)
    if not path.exists():
        raise FileNotFoundError(f"Portuguese text file not found: {txt_path}")

    text = path.read_text(encoding="utf-8", errors="ignore")
    sentences = split_plain_text_into_sentences(text)

    if not sentences:
        raise ValueError(f"No valid Portuguese text found in {txt_path}")

    rows = [{"doc_id": f"pt_{i}", "text": sent} for i, sent in enumerate(sentences)]
    return pd.DataFrame(rows)


def build_vectorstore(
    df: pd.DataFrame,
    embedding_model: str,
    chunk_size: int,
    chunk_overlap: int,
) -> FAISS:
    """
    Build FAISS vector store from a dataframe with a text column.
    """
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: List[str] = []
    for text in df["text"].tolist():
        text = str(text).strip()
        if not text:
            continue
        chunks.extend(splitter.split_text(text))

    if not chunks:
        raise ValueError("No text chunks were created for vector store.")

    embeddings = OpenAIEmbeddings(model=embedding_model)
    return FAISS.from_texts(texts=chunks, embedding=embeddings)


def build_model(model_name: str, temperature: float, max_tokens: int) -> ChatOpenAI:
    return ChatOpenAI(
        model=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def retrieve_context(retriever, query: str) -> str:
    docs = retriever.invoke(query)
    return "\n\n".join(getattr(doc, "page_content", str(doc)) for doc in docs)


def get_rag_response(
    keyword: str,
    retriever_en,
    retriever_pt,
    model: ChatOpenAI,
    template: str,
) -> Dict[str, str]:
    try:
        context_en = retrieve_context(retriever_en, keyword)
        context_pt = retrieve_context(retriever_pt, keyword)

        prompt = ChatPromptTemplate.from_template(template)
        final_prompt = prompt.format(
            input_term=keyword,
            source_key_phrases=context_en,
            target_key_phrases=context_pt,
        )

        response = model.invoke(final_prompt)
        response_text = response.content if hasattr(response, "content") else str(response)

        return {
            "response": str(response_text).strip(),
            "source_context": context_en,
            "target_context": context_pt,
            "status": "success",
        }

    except Exception as exc:
        print(f"[WARN] Failed on keyword='{keyword}': {exc}")
        return {
            "response": "N/A",
            "source_context": "",
            "target_context": "",
            "status": "error",
        }


def load_keywords(file_path: str, sheet_name: str = "seeds_simplemaths") -> List[str]:
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    first_col = df.iloc[:, 0]
    return [str(x).strip() for x in first_col if pd.notna(x) and str(x).strip()]


def generate_predictions(
    keywords: List[str],
    retriever_en,
    retriever_pt,
    model_name: str,
    temperature: float,
    max_tokens: int,
    use_template1: bool,
    use_template2: bool,
) -> pd.DataFrame:
    model = build_model(model_name=model_name, temperature=temperature, max_tokens=max_tokens)

    rows = []
    for keyword in tqdm(keywords, desc="Generating RAG predictions"):
        row = {
            "keyword": keyword,
            "model": model_name,
        }

        if use_template1:
            result1 = get_rag_response(keyword, retriever_en, retriever_pt, model, TEMPLATE1)
            row["response_template1"] = result1["response"]
            row["source_context_template1"] = result1["source_context"]
            row["target_context_template1"] = result1["target_context"]
            row["status_template1"] = result1["status"]

        if use_template2:
            result2 = get_rag_response(keyword, retriever_en, retriever_pt, model, TEMPLATE2)
            row["response_template2"] = result2["response"]
            row["source_context_template2"] = result2["source_context"]
            row["target_context_template2"] = result2["target_context"]
            row["status_template2"] = result2["status"]

        rows.append(row)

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


def evaluate_one_column(
    predictions_df: pd.DataFrame,
    response_col: str,
    ground_truth_map: Dict[str, Set[str]],
) -> Dict[str, float]:
    total_keywords = len(predictions_df)
    correct_predictions = 0
    total_predicted = 0
    total_ground_truth = 0

    for _, row in predictions_df.iterrows():
        keyword = normalize_text(row["keyword"])
        predicted = normalize_text(row.get(response_col, ""))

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


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    ground_truth_map: Dict[str, Set[str]],
) -> Dict[str, Dict[str, float]]:
    metrics = {}

    if "response_template1" in predictions_df.columns:
        metrics["template1"] = evaluate_one_column(
            predictions_df=predictions_df,
            response_col="response_template1",
            ground_truth_map=ground_truth_map,
        )

    if "response_template2" in predictions_df.columns:
        metrics["template2"] = evaluate_one_column(
            predictions_df=predictions_df,
            response_col="response_template2",
            ground_truth_map=ground_truth_map,
        )

    return metrics


def save_outputs(
    predictions_df: pd.DataFrame,
    output_csv: str,
    metrics: Optional[Dict[str, Dict[str, float]]] = None,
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


def print_metrics(metrics: Dict[str, Dict[str, float]]) -> None:
    for template_name, template_metrics in metrics.items():
        print(f"\nMetrics for {template_name}")
        print("-" * 24)
        for key, value in template_metrics.items():
            print(f"{key}: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG pesticide keyword translation with English JSON and Portuguese text corpora."
    )
    parser.add_argument("--keywords_file", type=str, required=True, help="Excel file with English keywords.")
    parser.add_argument("--sheet_name", type=str, default="seeds_simplemaths", help="Excel sheet name for keywords.")

    parser.add_argument(
        "--english_json",
        type=str,
        required=True,
        help="English corpus JSON file, e.g. en_sentences.json",
    )
    parser.add_argument(
        "--portuguese_txt",
        type=str,
        required=True,
        help="Portuguese corpus plain text file, e.g. pt_sentences.txt",
    )

    parser.add_argument("--model", type=str, required=True, choices=sorted(SUPPORTED_MODELS), help="Model to use.")
    parser.add_argument("--output_csv", type=str, default="results/rag_predictions.csv", help="Path to save predictions CSV.")
    parser.add_argument("--ground_truth_file", type=str, default=None, help="Optional Excel file for evaluation.")
    parser.add_argument("--metrics_json", type=str, default="results/rag_metrics.json", help="Path to save metrics JSON.")
    parser.add_argument("--english_col", type=str, default="English", help="English column name in ground truth file.")
    parser.add_argument("--pt_start_col", type=int, default=5, help="Ground truth Portuguese columns start index.")
    parser.add_argument("--embedding_model", type=str, default="text-embedding-3-small", help="Embedding model.")
    parser.add_argument("--chunk_size", type=int, default=300, help="Chunk size for text splitting.")
    parser.add_argument("--chunk_overlap", type=int, default=100, help="Chunk overlap for text splitting.")
    parser.add_argument("--k", type=int, default=4, help="Top-k retrieved chunks.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Model temperature.")
    parser.add_argument("--max_tokens", type=int, default=128, help="Max output tokens.")
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of keywords.")
    parser.add_argument(
        "--templates",
        type=str,
        default="all",
        choices=["all", "template1", "template2"],
        help="Which template(s) to run.",
    )
    args = parser.parse_args()

    validate_model(args.model)

    keywords = load_keywords(args.keywords_file, args.sheet_name)
    if args.limit is not None:
        keywords = keywords[: args.limit]
    print(f"[INFO] Loaded {len(keywords)} keywords")

    print("[INFO] Loading English JSON corpus...")
    df_en = load_english_json_sentences(args.english_json)

    print("[INFO] Loading Portuguese text corpus...")
    df_pt = load_portuguese_text_sentences(args.portuguese_txt)

    print("[INFO] Building English vector store...")
    vectorstore_en = build_vectorstore(
        df=df_en,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print("[INFO] Building Portuguese vector store...")
    vectorstore_pt = build_vectorstore(
        df=df_pt,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    retriever_en = vectorstore_en.as_retriever(search_kwargs={"k": args.k})
    retriever_pt = vectorstore_pt.as_retriever(search_kwargs={"k": args.k})

    use_template1 = args.templates in {"all", "template1"}
    use_template2 = args.templates in {"all", "template2"}

    predictions_df = generate_predictions(
        keywords=keywords,
        retriever_en=retriever_en,
        retriever_pt=retriever_pt,
        model_name=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        use_template1=use_template1,
        use_template2=use_template2,
    )

    metrics = None
    if args.ground_truth_file:
        ground_truth_map = load_ground_truth_mapping(
            ground_truth_path=args.ground_truth_file,
            english_col=args.english_col,
            pt_start_col=args.pt_start_col,
        )
        metrics = evaluate_predictions(predictions_df, ground_truth_map)
        print_metrics(metrics)

    save_outputs(
        predictions_df=predictions_df,
        output_csv=args.output_csv,
        metrics=metrics,
        metrics_json=args.metrics_json if metrics else None,
    )


if __name__ == "__main__":
    main()