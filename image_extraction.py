"""Extract structured images and QQ CDN references without downloading media."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

QQ_IMAGE_HOSTS = (
    "qpic.cn",
    "qlogo.cn",
    "multimedia.nt.qq.com",
    "multimedia.nt.qq.com.cn",
)
QQ_NT_HOSTS = ("multimedia.nt.qq.com", "multimedia.nt.qq.com.cn")
QQ_NT_NON_IMAGE_APPIDS = frozenset({"1402", "1403", "1413", "1415"})
QQ_NT_NON_IMAGE_ORGFMTS = frozenset(
    {"t264", "t265", "h264", "h265", "mp4", "silk", "amr", "mp3", "wav", "ogg"}
)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")
NON_IMAGE_EXTENSIONS = frozenset(
    {
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
        ".avi",
        ".flv",
        ".m4v",
        ".3gp",
        ".ts",
        ".mp3",
        ".wav",
        ".silk",
        ".amr",
        ".ogg",
        ".oga",
        ".opus",
        ".m4a",
        ".aac",
        ".flac",
        ".wma",
        ".pdf",
        ".zip",
        ".rar",
        ".7z",
        ".tar",
        ".gz",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".txt",
        ".csv",
        ".json",
        ".xml",
        ".apk",
        ".exe",
        ".dmg",
    }
)
GENERIC_ATTACHMENT_MIMES = frozenset(
    {"", "application/octet-stream", "binary/octet-stream"}
)
URL_PATTERN = re.compile(r"https?://[^\s<>\"'\[\]]+", re.IGNORECASE)
CQ_CODE_PATTERN = re.compile(r"\[CQ:[^\]]+\]", re.IGNORECASE)
PLACEHOLDER_PATTERN = re.compile(
    r"\[(?:图片|动画表情|表情|视频|文件|图片消息，历史图片按需查看|图片消息，原图不可用|image|photo|sticker)\]",
    re.IGNORECASE,
)
CONTROL_CHARS_PATTERN = re.compile(r"[\x00-\x1f\x7f]+")
CAPTION_MAX = 120
CHILD_KEYS = (
    "msg_elements",
    "elements",
    "messages",
    "nodes",
    "message",
    "content",
    "data",
    "text",
)


def field(obj, key, default=None):
    return (
        obj.get(key, default)
        if isinstance(obj, Mapping)
        else getattr(obj, key, default)
    )


def kind(obj):
    value = field(obj, "type", "")
    return str(getattr(value, "value", value)).lower()


def image_source(obj):
    """Prefer downloaded files; OneBot's file hash alone is not a local path."""
    file = field(obj, "file")
    url = field(obj, "url")
    if isinstance(file, str) and (
        file.startswith(("file:", "base64://", "data:image/"))
        or (not file.startswith(("http://", "https://")) and Path(file).is_file())
    ):
        return file
    return url or file


def qq_image_url(value: str) -> str | None:
    """Recognize QQ image hosts while preserving signed URL query strings."""
    value = value.strip()
    if value.startswith("//"):
        value = "https:" + value
    elif "://" not in value:
        value = "https://" + value
    try:
        parsed = urlsplit(value)
        host = (parsed.hostname or "").lower()
        if parsed.scheme in ("http", "https") and any(
            host == suffix or host.endswith("." + suffix) for suffix in QQ_IMAGE_HOSTS
        ):
            if any(
                host == suffix or host.endswith("." + suffix) for suffix in QQ_NT_HOSTS
            ):
                query = parse_qs(parsed.query)
                if any(
                    appid in QQ_NT_NON_IMAGE_APPIDS for appid in query.get("appid", ())
                ) or any(
                    fmt.lower() in QQ_NT_NON_IMAGE_ORGFMTS
                    for fmt in query.get("orgfmt", ())
                ):
                    return None
            return value
    except ValueError:
        pass
    return None


def _is_image_attachment(mime: str, filename: str, url: str) -> bool:
    """Skip explicit non-image QQ CDN attachments (video, voice, files)."""
    normalized_mime = mime.split(";", 1)[0].strip().lower()
    if normalized_mime.startswith("image/") or normalized_mime == "image":
        return True
    if normalized_mime not in GENERIC_ATTACHMENT_MIMES:
        return False
    ext = Path(filename.strip()).suffix.lower() if filename else ""
    if ext in IMAGE_EXTENSIONS:
        return True
    if ext in NON_IMAGE_EXTENSIONS:
        return False
    return bool(qq_image_url(url))


def sanitize_caption(text: str) -> str:
    """Clean accompanying text for indexing without keeping URLs or control chars."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = URL_PATTERN.sub(" ", text)
    cleaned = CQ_CODE_PATTERN.sub(" ", cleaned)
    cleaned = PLACEHOLDER_PATTERN.sub(" ", cleaned)
    cleaned = CONTROL_CHARS_PATTERN.sub(" ", cleaned)
    return " ".join(cleaned.split())[:CAPTION_MAX]


def _plain_text(items) -> str:
    """Collect direct plain text segments from a structured component sequence."""
    if not isinstance(items, (list, tuple)):
        return ""
    return " ".join(
        str(field(item, "text", ""))
        for item in items
        if kind(item) in {"plain", "text"} and field(item, "text", "")
    )


def extract_message_caption(chain, raw=None) -> str:
    """Extract sanitized plain text from a message without leaking URLs."""
    text = _plain_text(chain)
    if not text and isinstance(raw, Mapping):
        raw_content = field(raw, "content", "")
        if isinstance(raw_content, str):
            text = raw_content
    return sanitize_caption(text)


def raw_plain_text(chain, raw=None) -> str:
    """Extract leading raw text before sanitization, used to skip slash commands."""
    text = _plain_text(chain).strip()
    if not text and isinstance(raw, Mapping):
        raw_content = field(raw, "content", "")
        if isinstance(raw_content, str):
            text = raw_content.strip()
    return text


@dataclass(frozen=True)
class Candidate:
    ref: str
    message_id: str
    origin: str
    sender_id: str = ""
    sender_name: str = ""
    timestamp: float = 0
    local_allowed: bool = False
    is_bot: bool = False
    caption: str = ""


def collect_images(
    chain,
    raw,
    *,
    message_id,
    sender_id,
    sender_name,
    timestamp,
    limit=20,
):
    """Collect a bounded image list, retaining reply and forward provenance.

    Args:
        chain: AstrBot components. Only actual image components allow local paths.
        raw: QQ official raw payload, or None when only the chain is checked.
        message_id: Incoming message identifier.
        sender_id: Incoming sender identifier.
        sender_name: Incoming sender display name.
        timestamp: Incoming event time in Unix seconds.
        limit: Maximum number of candidates to return.

    Returns:
        Image candidates deduplicated by reference and origin. Chain images come
        first, in AstrBot's request order: the message's own, then quoted ones.
    """
    found = []
    seen = set()
    visited = 0
    replies = [c for c in chain if kind(c) == "reply"]
    # QQ quote elements carry no ID; they belong to the quoted message instead.
    quote_id = next((str(field(r, "id")) for r in replies if field(r, "id")), "")
    # PreProcess localizes chain images, so raw URLs cannot match them by value.
    represented = {
        "当前消息": sum(kind(c) == "image" for c in chain),
        "引用": sum(
            kind(c) == "image" for r in replies for c in (field(r, "chain") or [])
        ),
    }

    def add(ref, mid, origin, sid, name, when, local=False, caption=""):
        if not isinstance(ref, str) or not ref.strip() or len(found) >= limit:
            return
        key = (mid, origin, ref)
        if key not in seen:
            seen.add(key)
            found.append(
                Candidate(
                    ref,
                    mid,
                    origin,
                    sid,
                    name,
                    when,
                    local,
                    caption=sanitize_caption(caption),
                )
            )

    def walk(obj, mid, origin, sid, name, when, depth=0, structured=False, caption=""):
        nonlocal visited
        visited += 1
        if depth > 8 or visited > 1024 or len(found) >= limit:
            return
        if isinstance(obj, str):
            if raw is not None:
                for match in URL_PATTERN.finditer(obj):
                    if len(found) >= limit:
                        break
                    url = qq_image_url(match.group().rstrip(".,;!，。；！)）"))
                    if url:
                        add(url, mid, origin, sid, name, when, caption=caption)
            return
        if isinstance(obj, (list, tuple)):
            for index, item in enumerate(obj, 1):
                if visited >= 1024 or len(found) >= limit:
                    break
                node_origin = (
                    f"{origin}/{index}" if origin.startswith("转发") else origin
                )
                walk(
                    item,
                    mid,
                    node_origin,
                    sid,
                    name,
                    when,
                    depth + 1,
                    structured,
                    caption,
                )
            return
        if obj is None:
            return
        t = kind(obj)
        if structured and t == "image":
            add(
                image_source(obj),
                mid,
                origin,
                sid,
                name,
                when,
                True,
                caption=caption,
            )
            return
        if structured and t == "plain":
            walk(
                field(obj, "text", ""),
                mid,
                origin,
                sid,
                name,
                when,
                depth + 1,
                caption=caption,
            )
            return
        if structured and t == "reply":
            mid = str(field(obj, "id") or mid)
            sid = str(field(obj, "sender_id") or "")
            name = str(field(obj, "sender_nickname") or "")
            reply_chain = field(obj, "chain")
            reply_caption = sanitize_caption(
                _plain_text(reply_chain)
                or str(field(obj, "message_str", "") or field(obj, "text", "") or "")
            )
            walk(
                reply_chain,
                mid,
                "引用",
                sid,
                name,
                field(obj, "time") or when,
                depth + 1,
                True,
                reply_caption,
            )
            return
        if structured and t in {"node", "nodes"}:
            nodes = field(obj, "nodes") or [obj]
            for index, node in enumerate(nodes, 1):
                node_content = field(node, "content") or []
                node_caption = sanitize_caption(_plain_text(node_content))
                walk(
                    node_content,
                    str(field(node, "id") or mid),
                    f"转发/{index}",
                    str(field(node, "uin") or ""),
                    str(field(node, "name") or ""),
                    field(node, "time") or when,
                    depth + 1,
                    True,
                    node_caption,
                )
            return
        if structured:
            return

        mid = str(field(obj, "id") or field(obj, "message_id") or mid)
        author = field(obj, "author") or field(obj, "sender")
        if author:
            sid = str(
                field(author, "member_openid")
                or field(author, "user_openid")
                or field(author, "id")
                or field(author, "user_id")
                or ""
            )
            name = str(field(author, "username") or field(author, "nickname") or "")
        obj_content = field(obj, "content", "")
        if isinstance(obj_content, str):
            local_caption = sanitize_caption(obj_content)
            if local_caption:
                caption = local_caption
        # Attachments are structural evidence; extension-less signed URLs are valid.
        attachments = field(obj, "attachments", []) or []
        if not isinstance(attachments, (list, tuple)):
            attachments = []
        recognized = [
            attachment
            for attachment in attachments
            if str(
                field(attachment, "content_type")
                or field(attachment, "contentType")
                or ""
            )
            .lower()
            .startswith("image")
            or str(field(attachment, "filename") or field(attachment, "name") or "")
            .lower()
            .endswith((".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"))
        ]
        # Localized components no longer carry the original URL. Match the known
        # attachment count, but retain unknown CDN attachments the adapter missed.
        if represented.get(origin) and represented[origin] == len(recognized):
            attachments = [a for a in attachments if a not in recognized]
        for attachment in attachments:
            mime = str(
                field(attachment, "content_type")
                or field(attachment, "contentType")
                or ""
            ).lower()
            url = field(attachment, "url")
            filename = str(
                field(attachment, "filename") or field(attachment, "name") or ""
            ).lower()
            if isinstance(url, str) and _is_image_attachment(mime, filename, url):
                normalized = (
                    url
                    if url.startswith(("http://", "https://"))
                    else "https:" + url
                    if url.startswith("//")
                    else "https://" + url
                )
                add(normalized, mid, origin, sid, name, when, caption=caption)
        if t == "image":
            data = field(obj, "data") or obj
            ref = field(data, "url") or field(data, "file")
            if isinstance(ref, str) and ref.startswith(("http://", "https://")):
                add(ref, mid, origin, sid, name, when, caption=caption)
        for key in CHILD_KEYS:
            child = field(obj, key)
            if child is not None:
                child_origin = origin
                if key in ("msg_elements", "messages", "nodes", "elements"):
                    child_origin = (
                        "引用" if str(field(obj, "message_type")) == "103" else "转发"
                    )
                child_sid, child_name = (
                    ("", "") if child_origin != origin else (sid, name)
                )
                child_caption = "" if child_origin != origin else caption
                child_mid = (quote_id or mid) if child_origin == "引用" else mid
                walk(
                    child,
                    child_mid,
                    child_origin,
                    child_sid,
                    child_name,
                    when,
                    depth + 1,
                    caption=child_caption,
                )

    own_caption = extract_message_caption(chain, raw)
    walk(
        [c for c in chain if kind(c) != "reply"] + replies,
        message_id,
        "当前消息",
        sender_id,
        sender_name,
        timestamp,
        structured=True,
        caption=own_caption,
    )
    if raw is not None:
        walk(
            raw,
            message_id,
            "当前消息",
            sender_id,
            sender_name,
            timestamp,
            caption=own_caption,
        )
    return found
