# Cross-Lingual Pesticide Keyword Alignment with NoRAG, RAG, and GraphRAG

This repository contains clear, reproducible pipelines for cross-lingual pesticide terminology alignment between English and Brazilian Portuguese.

## Included systems

- NoRAG
- RAG
- GraphRAG

## Setup

Create a Python 3.11 environment:

```bash
py -3.11 -m venv venv
venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Add a `.env` file:

```env
OPENAI_API_KEY=your_openai_key_here
GRAPHRAG_API_KEY=your_openai_key_here
```

## Data

- `data/Keywords.xlsx`
- `data/keywords_groundtruth_aligned_en_pt.xlsx`
- `data/English-txt_new_preprocessed/en_sentences.json`
- `data/English-txt_new_preprocessed/en_sentences.txt`
- `data/Portugues-txt_new_prepro/pt_sentences.txt`

## NoRAG

```bash
python scripts/run_norag_pesticide_translation.py \
  --keywords_file data/Keywords.xlsx \
  --sheet_name seeds_simplemaths \
  --model gpt-4o-mini \
  --output_csv results/norag_gpt4omini.csv \
  --ground_truth_file data/keywords_groundtruth_aligned_en_pt.xlsx \
  --metrics_json results/norag_gpt4omini_metrics.json
```

## RAG

```bash
python scripts/run_rag_pesticide_translation.py \
  --keywords_file data/Keywords.xlsx \
  --sheet_name seeds_simplemaths \
  --english_json data/English-txt_new_preprocessed/en_sentences.json \
  --portuguese_txt data/Portugues-txt_new_prepro/pt_sentences.txt \
  --model gpt-4o-mini \
  --output_csv results/rag_gpt4omini.csv \
  --ground_truth_file data/keywords_groundtruth_aligned_en_pt.xlsx \
  --metrics_json results/rag_gpt4omini_metrics.json
```

## GraphRAG

The GraphRAG script initializes GraphRAG if needed, updates `settings.yaml` to use `gpt-4o-mini` for indexing, copies the English and Portuguese corpus files into `input/`, runs indexing, then queries with either `gpt-4o-mini` or `gpt-3.5-turbo`.

```bash
python scripts/run_graphrag_pesticide_translation.py \
  --keywords_file data/Keywords.xlsx \
  --sheet_name seeds_simplemaths \
  --model gpt-4o-mini \
  --english_txt data/English-txt_new_preprocessed/en_sentences.txt \
  --portuguese_txt data/Portugues-txt_new_prepro/pt_sentences.txt \
  --ground_truth_file data/keywords_groundtruth_aligned_en_pt.xlsx \
  --output_csv results/graphrag_gpt4omini.csv \
  --metrics_json results/graphrag_gpt4omini_metrics.json
```

## Evaluation

All systems optionally report accuracy, precision, recall, and F1 against the gold Portuguese alignments.

## Outputs

Results are saved under `results/` as CSV predictions and JSON metrics files.
