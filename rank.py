import json
import csv
import sys
import argparse
from typing import Dict, List, Tuple

# Core keywords desired by the JD
KEYWORDS_EMBEDDINGS = ["embedding", "sentence-transformer", "bge", "e5", "dense"]
KEYWORDS_VECTORDB = ["pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss", "vector", "hybrid search"]
KEYWORDS_EVAL = ["ndcg", "mrr", "map", "a/b test", "offline-to-online", "correlation"]
KEYWORDS_LLM = ["llm", "fine-tuning", "lora", "qlora", "peft", "rag"]

CONSULTING_FIRMS = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"}
EXCLUDED_ROLES = {"marketing", "sales", "hr ", "human resources", "civil engineer", "accountant", "customer support", "graphic designer", "content writer", "mechanical engineer"}

def calculate_score(cand: dict) -> Tuple[float, str, bool]:
    # 1. Hard Filters & Honeypots
    profile = cand.get("profile", {})
    yoe = profile.get("years_of_experience", 0)
    
    # Honeypot: 10 skills at expert with 0 duration, or duration vastly exceeding YoE
    skills = cand.get("skills", [])
    expert_zero_duration = 0
    for s in skills:
        dur = s.get("duration_months", 0)
        if s.get("proficiency") == "expert" and dur == 0:
            expert_zero_duration += 1
        # If they claim to use a skill for 5 years longer than they've been working (assuming starting at 18/22, but let's be conservative: 10 years longer)
        if dur > (yoe * 12 + 120):
            return 0.0, "Honeypot: Skill duration impossibly high.", False
            
    if expert_zero_duration >= 5:
        return 0.0, "Honeypot: Too many expert skills with zero duration.", False

    # YoE filter: 3 to 12 years (JD says 5-9 roughly, allowing some buffer)
    if yoe < 3.0 or yoe > 13.0:
        return 0.0, "YoE out of bounds.", False

    current_title = str(profile.get("current_title", "")).lower()
    for role in EXCLUDED_ROLES:
        if role in current_title:
            return 0.0, f"Excluded role: {role}", False

    career = cand.get("career_history", [])
    if not career:
        return 0.0, "No career history.", False

    # Check for consulting only
    companies = [str(job.get("company", "")).lower() for job in career]
    is_all_consulting = all(any(c_firm in comp for c_firm in CONSULTING_FIRMS) for comp in companies)
    if is_all_consulting and len(companies) > 0:
        return 0.0, "Only consulting firms in career.", False

    # Job hoppers (title-chasers)
    total_months = sum(job.get("duration_months", 0) for job in career)
    num_jobs = len(career)
    avg_tenure = total_months / max(1, num_jobs)
    if num_jobs >= 4 and avg_tenure < 18:
        return 0.0, "Job hopper / Title chaser.", False

    # 2. Scoring
    score = 0.0
    
    # Combine text for keyword matching
    full_text = " ".join([str(job.get("description", "")) for job in career]).lower()
    full_text += " " + " ".join([str(s.get("name", "")) for s in skills]).lower()
    full_text += " " + str(profile.get("summary", "")).lower()
    full_text += " " + str(profile.get("headline", "")).lower()

    # Feature 1: Keyword matches
    kw_emb = sum(1 for kw in KEYWORDS_EMBEDDINGS if kw in full_text)
    kw_vec = sum(1 for kw in KEYWORDS_VECTORDB if kw in full_text)
    kw_eval = sum(1 for kw in KEYWORDS_EVAL if kw in full_text)
    kw_llm = sum(1 for kw in KEYWORDS_LLM if kw in full_text)

    if kw_emb == 0 and kw_vec == 0 and "python" not in full_text:
        # We need SOME relevant signal
        return 0.0, "No relevant AI engineering keywords.", False

    # Maximum 40 points for technical keywords
    tech_score = 0.0
    tech_score += min(12, kw_emb * 4)
    tech_score += min(12, kw_vec * 4)
    tech_score += min(10, kw_eval * 5) # Evaluation is highly prized
    tech_score += min(6, kw_llm * 3)
    score += tech_score

    # Feature 2: Redrob Signals (Recruitability) - Max 30 points
    sig = cand.get("redrob_signals", {})
    resp_rate = sig.get("recruiter_response_rate", 0)
    score += resp_rate * 15 # Up to 15 pts

    gh_score = sig.get("github_activity_score", -1)
    if gh_score > 0:
        score += (gh_score / 100.0) * 10 # Up to 10 pts

    comp_score = sig.get("profile_completeness_score", 0)
    score += (comp_score / 100.0) * 5 # Up to 5 pts

    # Feature 3: Career Quality - Max 20 points
    # Avg tenure >= 30 months is good (up to 10 points)
    score += min(10, (avg_tenure / 30.0) * 10)
    
    # Product company experience (we already checked for all consulting, so if they have other companies, they get points)
    non_consulting_jobs = [comp for comp in companies if not any(c_firm in comp for c_firm in CONSULTING_FIRMS)]
    if len(non_consulting_jobs) > 0:
        score += 10
        
    # Feature 4: Hidden Potential - Max 10 points
    # If they have lower experience (3-5 years) but high github & high response rate
    if 3.0 <= yoe <= 5.0 and gh_score > 70 and resp_rate > 0.7:
        score += 10
    elif 5.0 < yoe <= 9.0:
        # Sweet spot for JD
        score += 5

    # Scale score nicely
    score = round(min(100.0, score), 4)

    # 3. Reasoning Generation
    # Only generated for top candidates later, but we can structure the facts here.
    tech_skills = []
    if kw_vec > 0: tech_skills.append("vector DBs")
    if kw_emb > 0: tech_skills.append("embeddings")
    if kw_eval > 0: tech_skills.append("ranking eval")
    
    skill_str = ", ".join(tech_skills) if tech_skills else "Python/ML"
    
    reasoning = f"{yoe} yrs exp with background in {skill_str}. "
    if gh_score > 0:
        reasoning += f"Strong GitHub activity (score: {int(gh_score)}). "
    if resp_rate > 0:
        reasoning += f"Recruiter response rate: {int(resp_rate*100)}%."
    else:
        reasoning += "No previous recruiter interactions recorded."

    return score, reasoning.strip(), True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--out", required=True, help="Path to output CSV")
    args = parser.parse_args()

    candidates = []

    with open(args.candidates, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            cand = json.loads(line)
            
            score, reasoning, is_valid = calculate_score(cand)
            if is_valid and score > 0:
                # Normalize and round the score early so sorting uses the exact output score
                norm_score = round(score / 100.0, 4)
                candidates.append((norm_score, cand["candidate_id"], reasoning))

    # Sort descending by score, ascending by candidate_id
    candidates.sort(key=lambda x: (-x[0], x[1]))

    # Take top 100
    top_100 = candidates[:100]

    # Write CSV
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank, (norm_score, cid, reasoning) in enumerate(top_100, start=1):
            writer.writerow([cid, rank, f"{norm_score:.4f}", reasoning])

if __name__ == "__main__":
    main()
