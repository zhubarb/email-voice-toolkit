"""Heuristic detection of common credentials in locally reviewed mail."""

import re
from urllib.parse import parse_qsl, unquote, urlsplit

LINK = re.compile(r"(?:https?://|www\.)[^\s<>]+", re.I)
EMAIL = re.compile(r"[\w.!%+-]+@[\w.-]+\b")
PHONE = re.compile(r"(?<!\w)\+?\d(?:[(). -]*\d){8,15}(?!\w)")
CREDENTIAL_LINE = re.compile(
    r"^[^\r\n]*\b(?:password|api[ _-]?key|passcode|(?:door[ \t]+)?pin|one[ -]time (?:code|password))"
    r"\b(?:[ \t]*(?::|=|is\b)|[ \t]+\d{3})[^\r\n]*",
    re.I | re.M,
)
PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
    re.S,
)
ACCESS_KEYS = {
    "access_token", "api_key", "auth", "code", "key", "pin", "pwd", "sig", "signature",
    "token", "x-amz-credential", "x-amz-security-token", "x-amz-signature",
}
ACCESS_PATH = re.compile(
    r"(?:^|/)(?:password[-_/]?reset|reset[-_/]?password|reset|magic[-_/]?link|"
    r"verify[-_/]?email|account[-_/]?recovery)(?=/|[._-]|$)",
    re.I,
)
SHARING_HOSTS = {"docs.google.com", "drive.google.com", "1drv.ms"}


def redact_input(text):
    if text is None:
        return None
    text = PRIVATE_KEY.sub("[credential omitted]", text)
    text = CREDENTIAL_LINE.sub("[credential omitted]", text)
    return LINK.sub("[link]", text)


def mask_packet(text):
    return PHONE.sub("[number]", EMAIL.sub("[email]", redact_input(text or "")))


def access_link(url):
    try:
        parts = urlsplit(url if "://" in url else "https://" + url)
        host = parts.hostname or ""
        query = parse_qsl(parts.query, keep_blank_values=True)
    except ValueError:
        return True
    return (host in SHARING_HOSTS or host.endswith(".sharepoint.com")
            or bool(ACCESS_PATH.search(unquote(parts.path)))
            or any(key.casefold() in ACCESS_KEYS for key, _ in query))


def credentialed_target(text):
    return bool(CREDENTIAL_LINE.search(text) or PRIVATE_KEY.search(text)
                or any(access_link(link.group()) for link in LINK.finditer(text)))
