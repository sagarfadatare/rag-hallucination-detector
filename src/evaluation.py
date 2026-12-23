import json
import re
from src.providers import chat

CLAIM_SYSTEM = """You are a careful factuality evaluator.
Extract atomic, verifiable factual claims from the answer.
Return ONLY valid JSON in this schema:
{"claims":["claim 1","claim 2"]}
Do not include opinions, greetings, or instructions as factual claims.
If there are no factual claims, return {"claims": []}.
Do not add claims that are not present in the answer."""

JUDGE_SYSTEM = """You are an evidence-grounded claim verification evaluator.
For EACH claim, compare it only with the supplied evidence passages.
Use exactly one verdict:
SUPPORTED = evidence directly supports the claim.
CONTRADICTED = evidence directly conflicts with the claim.
INSUFFICIENT_EVIDENCE = evidence neither establishes nor refutes the claim.
Do not use outside knowledge. A passage being topically related is not enough.
Cite only evidence IDs supplied in the prompt.
Return ONLY JSON:
{"results":[
 {"claim":"...","verdict":"SUPPORTED|CONTRADICTED|INSUFFICIENT_EVIDENCE",
  "confidence":0.0,"evidence_ids":["E1"],"reason":"short explanation"}
]}
Confidence must be between 0 and 1. Be conservative."""

def _extract_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("Evaluator did not return valid JSON.")
        return json.loads(match.group(0))

def extract_claims(answer, provider):
    result = chat(
        provider, CLAIM_SYSTEM,
        f"Extract factual claims from this answer:\n\n{answer}",
        temperature=0.0,
    )
    payload = _extract_json(result)
    claims = payload.get("claims", [])
    if not isinstance(claims, list):
        raise ValueError("Claim extractor returned an invalid claims field.")
    return [str(c).strip() for c in claims if str(c).strip()]

def verify_claims(claims, evidence, provider):
    evidence_text = "\n\n".join(
        f"[{item['id']}] {item['text']}" for item in evidence
    )
    prompt = (
        f"Evidence passages:\n{evidence_text}\n\n"
        f"Claims to verify:\n{json.dumps(claims, ensure_ascii=False)}"
    )
    result = chat(provider, JUDGE_SYSTEM, prompt, temperature=0.0)
    payload = _extract_json(result)
    rows = payload.get("results", [])
    if not isinstance(rows, list):
        raise ValueError("Judge returned an invalid results field.")
    allowed_ids = {item["id"] for item in evidence}
    clean = []
    allowed_verdicts = {"SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"}
    for row in rows:
        verdict = str(row.get("verdict", "INSUFFICIENT_EVIDENCE")).upper()
        if verdict not in allowed_verdicts:
            verdict = "INSUFFICIENT_EVIDENCE"
        ids = [str(x) for x in row.get("evidence_ids", []) if str(x) in allowed_ids]
        try:
            confidence = max(0.0, min(1.0, float(row.get("confidence", 0.0))))
        except (ValueError, TypeError):
            confidence = 0.0
        clean.append({
            "claim": str(row.get("claim", "")),
            "verdict": verdict,
            "confidence": confidence,
            "evidence_ids": ids,
            "reason": str(row.get("reason", "")),
        })
    return clean

def evaluate_answer(answer, evidence, provider):
    claims = extract_claims(answer, provider)
    if not claims:
        return {
            "claims": [],
            "counts": {"SUPPORTED": 0, "CONTRADICTED": 0, "INSUFFICIENT_EVIDENCE": 0},
            "faithfulness": None,
        }
    results = verify_claims(claims, evidence, provider)
    counts = {
        label: sum(1 for row in results if row["verdict"] == label)
        for label in ("SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE")
    }
    # This is a claim-level support ratio, not a calibrated probability.
    faithfulness = counts["SUPPORTED"] / len(results) if results else 0.0
    return {"claims": results, "counts": counts, "faithfulness": faithfulness}
