# Redrob Hackathon : The Data & AI Challenge 

# Recruiters AI : Intelligent Candidate Discovery & Ranking

## Team: Recruiters

This repository contains the code for the Redrob Intelligent Candidate Discovery & Ranking Challenge. 

The approach uses a lightning-fast, highly optimized 3-stage heuristic and scoring pipeline running entirely on pure Python to process 100,000 candidates in under 5 minutes without exceeding 16GB RAM or using any external LLM APIs during the ranking phase.

## Requirements
- Python 3.10+
- No external Python libraries required (pure Python standard library used).

## Reproduction Instructions

To reproduce the submission, place the `candidates.jsonl` file in the same directory as the script and run:

```bash
python3 rank.py --input candidates.jsonl --output submission.csv --top 100
```

This will produce the `submission.csv` containing the top 100 candidates ranked by score, complete with concise reasoning strings.

## Methodology

I explicitly optimized for latency and rule adherence by avoiding per-candidate LLM invocations.
1. **Hard Filtering:** Immediately disqualifies honeypot traps (e.g. impossible skill durations), out-of-bounds experience levels, and strictly non-product consulting backgrounds.

2. **Deep Scoring:** Calculates a 0-100 score utilizing:
   - Density of targeted technical keywords (`pinecone`, `embeddings`, `ndcg`, `rag`, etc.)
   - Redrob behavioral signals (`recruiter_response_rate`, `github_activity_score`, `profile_completeness_score`)
   - Career quality (product companies vs pure service, loyalty vs job-hopping)

3. **Reasoning:** Dynamically generates fact-based, non-templated sounding reasoning strings verifying the alignment with the JD.
