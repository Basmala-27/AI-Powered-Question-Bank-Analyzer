"""Rule based difficulty / bloom labels for the questions that don't have them.

Uses the bloom action verbs plus a few things like answer format, tables and length.
Labels made here are marked in label_source.
"""
import re

import pandas as pd

# highest level first: a question that says "explain ... and justify" is judged by "justify"
BLOOM_VERBS = {
    6: ["design", "create", "construct", "propose", "devise", "formulate", "develop", "compose", "plan", "invent"],
    5: ["evaluate", "justify", "assess", "critique", "argue", "judge", "defend", "recommend", "to what extent", "how effective"],
    4: ["analyze", "analyse", "compare", "contrast", "differentiate", "distinguish", "examine", "infer", "deduce",
        "investigate", "what evidence", "relationship between", "difference between"],
    3: ["calculate", "compute", "solve", "determine", "find the", "apply", "demonstrate", "predict", "use the",
        "how much", "how many", "show that", "sketch", "construct a", "draw"],
    2: ["explain", "describe", "summarize", "summarise", "discuss", "interpret", "classify", "outline", "why",
        "illustrate", "give an example", "how does", "how do"],
    1: ["define", "list", "state", "name", "identify", "recall", "label", "what is", "what are", "who ", "when "],
}
_PATTERNS = {lvl: re.compile(r"\b(" + "|".join(re.escape(v.strip()) for v in verbs) + r")(?:s|es|ed|d|ing)?\b", re.I)
             for lvl, verbs in BLOOM_VERBS.items()}

QTYPE_BY_LEVEL = {1: "Recall", 2: "Conceptual", 3: "Application", 4: "Analytical", 5: "Evaluation", 6: "Design"}

FORMAT_POINTS = {"mcq": 0, "short_answer": 0, "numerical_value": 1, "equation_or_expression": 1,
                 "explanation_answer": 1, "multi_part_answer": 2, "calculation_with_work_answer": 2}

# level of the exam the question comes from (real metadata of the source, not derived from the text)
TYPE_POINTS = {"state": 0, "national": 1, "international": 1, "competition": 2}
CATEGORY_POINTS = {"pre-qualifying": 0, "semifinal": 1, "final": 2}


EASY_MAX, MEDIUM_MAX = 2, 5


_FACT_START = re.compile(r"^(what (is|are|was|were)|who|when|where|which (term|of the following (is|are))|name)\b", re.I)


def bloom_level(question, answer_format=""):
    """Bloom level 1-6 from the action verbs found in the question text."""
    text = str(question)[:600]
    for level in (6, 5, 4, 3, 2, 1):
        if _PATTERNS[level].search(text):
            return level
    if answer_format == "calculation_with_work_answer":
        return 3
    # no action verb: a short factual stem is recall, a question with maths or several numbers is
    # an application, everything else is understanding
    quantitative = "$" in text or len(re.findall(r"\d+(?:\.\d+)?", text)) >= 2
    if quantitative:
        return 3
    if len(text.split()) <= 15 and _FACT_START.match(text.strip()):
        return 1
    return 2


def difficulty_score(row, level):
    score = {1: 0, 2: 1, 3: 2, 4: 3, 5: 3, 6: 3}[level]
    score += FORMAT_POINTS.get(row.get("answer_format", ""), 0)
    if any(str(row.get(c, "")).strip().lower() in {"true", "1", "yes"} for c in ("has_table", "has_image")):
        score += 1
    if len(str(row.get("context", "") or "")) > 500:
        score += 1
    score += TYPE_POINTS.get(str(row.get("assessment_type", "")).lower(), 0)
    score += CATEGORY_POINTS.get(str(row.get("assessment_category", "")).lower(), 0)
    question = str(row.get("question", ""))
    if len(question.split()) > 40:
        score += 1
    if len(re.findall(r"\d+(?:\.\d+)?", question)) >= 3:
        score += 1
    return score


def difficulty_label(score):
    return "Easy" if score <= EASY_MAX else "Medium" if score <= MEDIUM_MAX else "Hard"


def add_labels(df):
    """Adds bloom_level, question_type and difficulty. Needs the columns from build_combined_dataset.py."""
    out = df.copy()
    records = out.astype(object).where(out.notna(), "").to_dict("records")
    levels = [bloom_level(r.get("question", ""), r.get("answer_format", "")) for r in records]
    scores = [difficulty_score(r, lvl) for r, lvl in zip(records, levels)]
    out["bloom_level"] = ["L%d" % lvl for lvl in levels]
    out["question_type"] = [QTYPE_BY_LEVEL[lvl] for lvl in levels]
    out["difficulty"] = [difficulty_label(s) for s in scores]
    return out
