"""Keyword rule indicator for bibliographic text."""
import re

NEG_PATTERNS = [
    r'\breview\b', r'\bmeta[- ]analysis\b', r'\bsystematic review\b', r'\bguideline\b', r'\bconsensus\b',
    r'\bassociation\b', r'\bGWAS\b', r'\bpolymorphism\b', r'\bSNPs?\b', r'\bcohort\b', r'\bpopulation\b',
    r'\bcase[- ]control\b', r'\brisk factor\b', r'\bmouse\b', r'\bmurine\b', r'\brat\b', r'\bzebrafish\b',
    r'\banimal model\b', r'\bcell line\b', r'\bin vitro\b', r'\bprotocol\b', r'\balgorithm\b', r'\bpipeline\b',
]

POS_PATTERNS = [
    r'\bcase report\b', r'\bcase series\b', r'\bfamily\b', r'\bproband\b', r'\bpedigree\b',
    r'\bpatient(s)?\b', r'\byears?-old\b', r'\bhomozygous\b', r'\bheterozygous\b', r'\bde novo\b',
    r'\bc\.[0-9]+', r'\bp\.[A-Z][a-z]{2}[0-9]+', r'\bmutation\b', r'\bvariant\b', r'\bsegregation\b',
]

NEG_RE = re.compile('|'.join(NEG_PATTERNS), flags=re.IGNORECASE)
POS_RE = re.compile('|'.join(POS_PATTERNS), flags=re.IGNORECASE)


def rule_pass(text: str) -> int:
    return int(bool(POS_RE.search(text)) and not NEG_RE.search(text))
