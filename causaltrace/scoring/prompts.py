"""Judge prompts. RUBRIC is copied verbatim from the official ResearchQA compute_coverage.py::build_prompt.
CLAIMS is the spec's T2 prompt verbatim."""
import re
from typing import List

RUBRIC_LABELS = {"Not at all": 1, "Barely": 2, "Moderately": 3, "Mostly": 4, "Completely": 5}


def rubric_prompt(response: str, questions: List[str]) -> str:
    return (
        "Please judge the following questions based on the response below.\n"
        "For each question, select one of the following ratings to indicate the extent to which the response addresses the question:\n"
        "Not at all, Barely, Moderately, Mostly, Completely\n\n"
        "Definitions:\n"
        "- Not at all: *totally uninferable*\n"
        "- Barely: *unmentioned but inferrable*\n"
        "- Moderately: *mentioned but misses important details*\n"
        "- Mostly: *mentioned but misses some details*\n"
        "- Completely: *mentioned with sufficient details*\n\n"
        "Only output one of the five phrases for each question, separated by newlines, and nothing else.\n\n"
        f"Response: {response}\n"
        f"Questions:\n" + '\n'.join(questions) + "\n\nOutput:"
    )


CLAIMS_TEMPLATE = (
    'Break the following answer into a list of atomic factual claims. Each claim must be a single, self-contained '
    'statement that can be checked on its own. Resolve pronouns. Do not include opinions, hedges or meta-statements '
    'about the answer. Return JSON: {"claims": [...]}. Answer: {report_text}'
)


def claims_prompt(report_text: str) -> str:
    return CLAIMS_TEMPLATE.replace("{report_text}", report_text)


CITE_TAG_RE = re.compile(r"</?cite[^>]*>")


def strip_cite_tags(text: str) -> str:
    """For claim extraction only (rubric scoring keeps <cite> tags, as DR Tulu's official eval does)."""
    return CITE_TAG_RE.sub("", text or "")


ALL = {"rubric_template": rubric_prompt("{response}", ["{questions}"]), "claims_template": CLAIMS_TEMPLATE}
