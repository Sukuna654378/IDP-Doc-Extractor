import re
from typing import List, Dict, Any

def tokenize_bilingual(text: str) -> List[str]:
    # Splits words and punctuation cleanly to match WikiANN token conventions
    return re.findall(r"\w+|[^\w\s]", text.strip(), flags=re.UNICODE)

def aggregate_entities_with_gate(
    tokens: List[str],
    tags: List[str],
    confidences: List[float],
    threshold: float = 0.80,
    manual_mins_per_doc: float = 4.5,
    hourly_analyst_cost: float = 18.0,
) -> Dict[str, Any]:
    entities = []
    audit_queue = []
    current_ent = None

    for idx, (tok, tag, conf) in enumerate(zip(tokens, tags, confidences)):
        if conf < threshold:
            audit_queue.append({
                "Token Index": idx,
                "Token": tok,
                "Predicted Tag": tag,
                "Confidence (%)": round(conf * 100, 1),
                "Risk Reason": f"Below {threshold*100:.0f}% automation gate",
            })

        if tag.startswith("B-"):
            if current_ent:
                entities.append(current_ent)
            current_ent = {
                "type": tag[2:],
                "tokens": [tok],
                "scores": [conf],
            }
        elif tag.startswith("I-") and current_ent and current_ent["type"] == tag[2:]:
            current_ent["tokens"].append(tok)
            current_ent["scores"].append(conf)
        else:
            if current_ent:
                entities.append(current_ent)
                current_ent = None

    if current_ent:
        entities.append(current_ent)

    structured_records = []
    for ent in entities:
        avg_conf = sum(ent["scores"]) / len(ent["scores"])
        min_conf = min(ent["scores"])
        approved = min_conf >= threshold
        structured_records.append({
            "entity_text": " ".join(ent["tokens"]),
            "entity_type": ent["type"],
            "avg_confidence": round(avg_conf * 100, 2),
            "min_token_confidence": round(min_conf * 100, 2),
            "routing_status": "AUTO_APPROVED_ERP" if approved else "HUMAN_AUDIT_REQUIRED",
        })

    # Straight-Through Processing (STP) business KPI calculation
    stp_approved = len(audit_queue) == 0
    automation_ratio = 1.0 if stp_approved else max(0.0, 1.0 - (len(audit_queue) / max(len(tokens), 1)))
    minutes_saved = round(manual_mins_per_doc * automation_ratio, 2)
    cost_saved = round((minutes_saved / 60.0) * hourly_analyst_cost, 2)

    return {
        "stp_status": "AUTO-APPROVED (ERP READY)" if stp_approved else "FLAGGED FOR HUMAN AUDIT",
        "stp_approved": stp_approved,
        "entities_count": len(structured_records),
        "flagged_tokens_count": len(audit_queue),
        "automation_rate_pct": round(automation_ratio * 100, 1),
        "minutes_saved": minutes_saved,
        "cost_saved_usd": cost_saved,
        "structured_entities": structured_records,
        "audit_queue": audit_queue,
    }