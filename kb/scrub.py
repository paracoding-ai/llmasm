# Secret scrubbing applied to every document before it leaves the box that produced it.
import re
PATTERNS=[
 (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",re.S),"[REDACTED PRIVATE KEY]"),
 (re.compile(r"PRIVATE KEY-*[\s\\n]*[A-Za-z0-9+/=]{4,}[A-Za-z0-9+/=\s\\n]*"),"PRIVATE KEY [REDACTED]"),
 (re.compile(r"\bAKIA[0-9A-Z]{16}\b"),"[REDACTED AWS KEY]"),
 (re.compile(r"\bAIza[0-9A-Za-z_\-]{25,}"),"[REDACTED GOOGLE API KEY]"),
 (re.compile(r"\bya29\.[0-9A-Za-z_\-\.]+"),"[REDACTED OAUTH TOKEN]"),
 (re.compile(r"\b1//[0-9A-Za-z_\-]{30,}"),"[REDACTED REFRESH TOKEN]"),
 (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b"),"[REDACTED GITHUB TOKEN]"),
 (re.compile(r"\bglpat-[^\s\"'`,;)\]}]+"),"[REDACTED GITLAB TOKEN]"),
 (re.compile(r"\b(?:gho|ghu|ghs|ghr|ghp)_[^\s\"'`,;)]+"),"[REDACTED GITHUB TOKEN]"),
 (re.compile(r"\bMII[A-Za-z0-9+/=]{8,}(?:[\s\\n]*[A-Za-z0-9+/=]{16,})*"),"[REDACTED DER/PEM BLOB]"),
 (re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),"[REDACTED SLACK TOKEN]"),
 (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{20,}"),"[REDACTED API KEY]"),
 (re.compile(r"\bpcs_[A-Za-z0-9_\-]{8,}"),"[REDACTED FLEET KEY]"),
 (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"),"[REDACTED JWT]"),
 (re.compile(r"(https?://)[^/\s:@]+:[^@\s/]+@"),r"\1[REDACTED CREDENTIALS]@"),
 (re.compile(r"(?i)\b(password|passwd|pwd|secret|client_secret|api[_-]?key|access[_-]?token|auth[_-]?token|private[_-]?key)(\s*[\"']?\s*[:=]\s*[\"']?)([^\s\"',;]{6,})"),r"\1\2[REDACTED]"),
]
def scrub(s):
    if not s: return s
    for p,r in PATTERNS: s=p.sub(r,s)
    return s
