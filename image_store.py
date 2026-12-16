"""Image cache: bounded persistent storage and public-network downloads."""

import asyncio
import base64
import hashlib
import io
import ipaddress
import math
import os
import re
import sqlite3
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urljoin, urlsplit

import aiohttp
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageSequence

from .image_extraction import sanitize_caption

FORMATS = {
    "PNG": (".png", "image/png"),
    "JPEG": (".jpg", "image/jpeg"),
    "GIF": (".gif", "image/gif"),
    "WEBP": (".webp", "image/webp"),
    "BMP": (".bmp", "image/bmp"),
}
MAX_PIXELS = 25_000_000
MAX_PREVIEW_EDGE = 2048
MAX_ANIMATED_FRAMES = 16
MAX_ANIMATED_SCAN_FRAMES = 300
MAX_ANIMATED_SCAN_PIXELS = 120_000_000
SHEET_PADDING = 6
SHEET_HEADER_HEIGHT = 20
SHEET_MIN_SLOT_WIDTH = 40
SHEET_BG_COLOR = (245, 245, 245)
SHEET_LABEL_COLOR = (220, 38, 38)
MAX_GRID_IMAGES = 9
GRID_THUMB_EDGE = 320
GRID_PADDING = 8
GRID_HEADER_HEIGHT = 20
GRID_MIN_SLOT_WIDTH = 56
GRID_BG_COLOR = (245, 245, 245)
GRID_LABEL_COLOR = (220, 38, 38)
SEARCH_SCAN_LIMIT = 500
DUPLICATE_COLLAPSE_WINDOW = 60.0
FOLLOWUP_CAPTION_WINDOW = 30.0
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_ALNUM_RE = re.compile(r"[a-z0-9]+")


def public_address(address):
    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (
        ip.is_global
        and not ip.is_multicast
        and not ip.is_reserved
        and not (isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local)
    )


def validate_url(url):
    """Reject credentials, non-HTTP schemes and private IP literals."""
    parsed = urlsplit(url)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
    ):
        raise ValueError("unsupported image URL")
    if parsed.port not in (None, 80, 443):
        raise ValueError("unsupported image URL port")
    try:
        ipaddress.ip_address(parsed.hostname)
    except ValueError:
        if parsed.hostname.lower() == "localhost":
            raise ValueError("private image address") from None
    else:
        if not public_address(parsed.hostname):
            raise ValueError("private image address")


class PublicResolver(aiohttp.abc.AbstractResolver):
    """Validate the exact addresses the HTTP connector will use."""

    def __init__(self):
        self.resolver = aiohttp.resolver.DefaultResolver()

    async def resolve(self, host, port=0, family=0):
        results = await self.resolver.resolve(host, port, family)
        if not results or any(not public_address(item["host"]) for item in results):
            raise ValueError("private image address")
        return results

    async def close(self):
        await self.resolver.close()


async def read_source(session, ref, *, local_allowed, max_bytes):
    """Read one bounded source; redirects must pass the same network checks."""
    if ref.startswith(("http://", "https://")):
        async with asyncio.timeout(25):
            for _ in range(4):
                validate_url(ref)
                async with session.get(
                    ref,
                    allow_redirects=False,
                    auto_decompress=False,
                    headers={"Accept-Encoding": "identity"},
                ) as response:
                    if response.status in (301, 302, 303, 307, 308):
                        location = response.headers.get("Location")
                        if not location:
                            raise ValueError("empty image redirect")
                        ref = urljoin(ref, location)
                        continue
                    response.raise_for_status()
                    if (
                        response.headers.get("Content-Encoding", "identity").lower()
                        != "identity"
                    ):
                        raise ValueError(
                            "compressed HTTP image bodies are not supported"
                        )
                    if response.content_length and response.content_length > max_bytes:
                        raise ValueError("image exceeds size limit")
                    data = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        data.extend(chunk)
                        if len(data) > max_bytes:
                            raise ValueError("image exceeds size limit")
                    return bytes(data)
            raise ValueError("too many image redirects")
    if not local_allowed:
        raise ValueError("local source not allowed")
    if ref.startswith(("base64://", "data:image/")):
        encoded = ref[9:] if ref.startswith("base64://") else ref.partition(",")[2]
        if len(encoded) > (max_bytes + 2) // 3 * 4:
            raise ValueError("image exceeds size limit")
        data = base64.b64decode(encoded, validate=True)
    else:
        if ref.startswith("file:"):
            parsed = urlsplit(ref)
            if parsed.netloc:
                raise ValueError("network file paths are not supported")
            ref = unquote(parsed.path)
            if os.name == "nt" and len(ref) > 2 and ref[0] == "/" and ref[2] == ":":
                ref = ref[1:]
        if ref.startswith(("\\\\", "//")):
            raise ValueError("network file paths are not supported")

        def read():
            with Path(ref).open("rb") as stream:
                return stream.read(max_bytes + 1)

        data = await asyncio.to_thread(read)
    if len(data) > max_bytes:
        raise ValueError("image exceeds size limit")
    return data


def _format_sent_at(value):
    """Render Unix seconds as local MM-DD HH:MM so models do not misread epochs."""
    if isinstance(value, str):
        return value
    try:
        ts = float(value)
        if ts <= 0:
            return ""
        try:
            return datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")
        except (OSError, OverflowError, ValueError):
            return datetime.fromtimestamp(ts, tz=UTC).strftime("%m-%d %H:%M")
    except (TypeError, ValueError):
        return ""


def _tokenize_query(query):
    """Split CJK and alphanumeric queries into matching tokens with CJK bigrams."""
    text = (query or "").strip().lower()
    if not text:
        return []
    tokens = []
    for part in _CJK_RE.findall(text):
        tokens.append(part)
        if len(part) > 2:
            tokens.extend(part[i : i + 2] for i in range(len(part) - 1))
    tokens.extend(_ALNUM_RE.findall(text))
    if not tokens:
        return [text]
    return list(dict.fromkeys(tokens))


def _escape_like(text):
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _collapse_consecutive(rows, *, limit=None, window_sec=DUPLICATE_COLLAPSE_WINDOW):
    """Collapse consecutive same-sender duplicate bursts while preserving cursors."""
    groups = []
    for row in rows:
        item = dict(row)
        key = (
            item.get("sender_id", ""),
            item.get("digest", ""),
            item.get("origin", ""),
            item.get("caption", ""),
        )
        created = float(item.get("created") or 0.0)
        if (
            groups
            and groups[-1]["key"] == key
            and abs(groups[-1]["last_created"] - created) <= window_sec
        ):
            groups[-1]["count"] += 1
            groups[-1]["cursor_id"] = item["id"]
            groups[-1]["last_created"] = created
            continue
        if limit is not None and len(groups) >= limit:
            break
        groups.append(
            {
                "key": key,
                "row": item,
                "count": 1,
                "cursor_id": item["id"],
                "last_created": created,
            }
        )
    result = []
    for group in groups:
        entry = public_row(group["row"])
        if group["count"] > 1:
            entry["repeat_count"] = group["count"]
        result.append(entry)
    next_before = groups[-1]["cursor_id"] if groups else None
    return result, next_before


def public_row(row):
    """Expose optional fields only when present, keeping ordinary rows compact."""
    result = dict(row)
    for internal in ("digest", "created", "position"):
        result.pop(internal, None)
    if result.pop("is_bot", 0):
        result["sender_is_bot"] = True
    frames = result.pop("frames", 1)
    if frames and frames > 1:
        result["animated"] = True
    caption = sanitize_caption(result.pop("caption", "") or "")
    if caption:
        result["caption"] = caption
    if "sent_at" in result:
        formatted = _format_sent_at(result["sent_at"])
        if formatted:
            result["sent_at"] = formatted
    return result


def _pick_grid(count):
    """Choose a compact cols x rows layout capped at 4 columns."""
    if count <= 1:
        return 1, 1
    if count in (7, 8):
        return 4, 2
    cols = max(1, min(4, math.ceil(math.sqrt(count))))
    rows = math.ceil(count / cols)
    return cols, rows


def _render_single_frame_jpeg(data):
    """Render frame 0 as a bounded white-background JPEG."""
    with Image.open(io.BytesIO(data)) as img:
        img.seek(0)
        # Shrink before creating RGBA/EXIF copies of a potentially 25 MP image.
        img.thumbnail((MAX_PREVIEW_EDGE, MAX_PREVIEW_EDGE))
        preview = ImageOps.exif_transpose(img).convert("RGBA")
        background = Image.new("RGB", preview.size, "white")
        background.paste(preview, mask=preview.getchannel("A"))
        output = io.BytesIO()
        background.save(output, format="JPEG", quality=90)
        return output.getvalue()


def _render_animated_contact_sheet_jpeg(data, frame_count, cell_max_edge):
    """Sample frames evenly into a bounded labeled JPEG contact sheet.

    Returns ``(jpeg_bytes, meta)`` for multi-frame animations, or ``None`` when
    the caller should fall back to single-frame rendering.
    """
    requested = max(1, min(int(frame_count), MAX_ANIMATED_FRAMES))
    if requested <= 1:
        return None
    with Image.open(io.BytesIO(data)) as img:
        total_frames = int(getattr(img, "n_frames", 1) or 1)
        if total_frames <= 1:
            return None
        pixels_per_frame = max(1, img.width * img.height)
        pixel_frame_budget = MAX_ANIMATED_SCAN_PIXELS // pixels_per_frame
        scan_limit = min(total_frames, MAX_ANIMATED_SCAN_FRAMES, pixel_frame_budget)
        if scan_limit < 2:
            return None
        if scan_limit <= requested:
            targets = set(range(scan_limit))
        else:
            step = (scan_limit - 1) / (requested - 1)
            targets = {int(round(i * step)) for i in range(requested)}
        cols, rows = _pick_grid(len(targets))
        max_w = (MAX_PREVIEW_EDGE - (cols + 1) * SHEET_PADDING) // cols
        max_h = (
            MAX_PREVIEW_EDGE - (rows + 1) * SHEET_PADDING
        ) // rows - SHEET_HEADER_HEIGHT
        effective_edge = max(16, min(int(cell_max_edge), max_w, max_h))

        sampled = []
        max_target = max(targets)
        for idx, frame in enumerate(ImageSequence.Iterator(img)):
            if idx > max_target:
                break
            if idx not in targets:
                continue
            # Copy and shrink each selected frame before RGBA expansion.
            work = frame.copy()
            work.thumbnail((effective_edge, effective_edge), Image.Resampling.LANCZOS)
            rgba = ImageOps.exif_transpose(work).convert("RGBA")
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            sampled.append((f"#{idx + 1}", background))

    if len(sampled) <= 1:
        return None

    cols, rows = _pick_grid(len(sampled))
    cell_w = max(frame.width for _, frame in sampled)
    cell_h = max(frame.height for _, frame in sampled)
    slot_w = max(cell_w, SHEET_MIN_SLOT_WIDTH)
    slot_h = SHEET_HEADER_HEIGHT + cell_h
    sheet_w = cols * slot_w + (cols + 1) * SHEET_PADDING
    sheet_h = rows * slot_h + (rows + 1) * SHEET_PADDING

    sheet = Image.new("RGB", (sheet_w, sheet_h), SHEET_BG_COLOR)
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=13)
    except TypeError:
        font = ImageFont.load_default()

    for pos, (label, frame) in enumerate(sampled):
        row_idx, col_idx = divmod(pos, cols)
        slot_x = SHEET_PADDING + col_idx * (slot_w + SHEET_PADDING)
        slot_y = SHEET_PADDING + row_idx * (slot_h + SHEET_PADDING)
        draw.rectangle(
            [slot_x, slot_y, slot_x + slot_w - 1, slot_y + SHEET_HEADER_HEIGHT - 1],
            fill="white",
        )
        draw.text((slot_x + 4, slot_y + 2), label, fill=SHEET_LABEL_COLOR, font=font)
        paste_x = slot_x + (slot_w - frame.width) // 2
        paste_y = slot_y + SHEET_HEADER_HEIGHT + (cell_h - frame.height) // 2
        sheet.paste(frame, (paste_x, paste_y))

    output = io.BytesIO()
    sheet.save(output, format="JPEG", quality=85)
    meta = {
        "total_frames": total_frames,
        "scanned_frames": scan_limit,
        "sampled_frames": len(sampled),
        "cols": cols,
        "rows": rows,
    }
    return output.getvalue(), meta


class ImageStore:
    """SQLite indexes are scoped to a platform instance and a conversation.

    Methods are thread-safe and called through asyncio.to_thread by the plugin.
    Files are content-addressed; sightings keep independent IDs and provenance.
    """

    def __init__(
        self,
        root,
        *,
        retention_hours=72,
        max_bytes=512 * 1024**2,
        max_entries=10000,
        animated_contact_sheet=True,
        animated_frame_count=8,
        animated_cell_max_edge=640,
    ):
        self.root = Path(root)
        self.images = self.root / "images"
        self.images.mkdir(parents=True, exist_ok=True)
        self.retention = retention_hours * 3600
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.animated_contact_sheet = bool(animated_contact_sheet)
        self.animated_frame_count = max(
            1, min(int(animated_frame_count), MAX_ANIMATED_FRAMES)
        )
        self.animated_cell_max_edge = max(128, min(int(animated_cell_max_edge), 1024))
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.root / "index.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS assets (
                digest TEXT PRIMARY KEY, suffix TEXT NOT NULL,
                size INTEGER NOT NULL, mime TEXT NOT NULL, frames INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sightings (
                id TEXT PRIMARY KEY, scope TEXT NOT NULL, message_id TEXT NOT NULL,
                sender_id TEXT NOT NULL, sender_name TEXT NOT NULL,
                origin TEXT NOT NULL, sent_at REAL NOT NULL, created REAL NOT NULL,
                digest TEXT NOT NULL, is_bot INTEGER NOT NULL DEFAULT 0,
                position INTEGER NOT NULL DEFAULT 0,
                caption TEXT NOT NULL DEFAULT '',
                UNIQUE(scope, message_id, origin, digest)
            );
            CREATE INDEX IF NOT EXISTS by_scope ON sightings(scope, created DESC);
            CREATE INDEX IF NOT EXISTS by_digest ON sightings(digest);
            CREATE TABLE IF NOT EXISTS authors (
                scope TEXT NOT NULL, alias TEXT NOT NULL, message_id TEXT NOT NULL,
                sender_id TEXT NOT NULL, sender_name TEXT NOT NULL, sent_at REAL NOT NULL,
                is_bot INTEGER NOT NULL, created REAL NOT NULL,
                PRIMARY KEY(scope, alias)
            );
        """)
        columns = {row[1] for row in self.db.execute("PRAGMA table_info(sightings)")}
        if "position" not in columns:
            with self.db:
                self.db.execute(
                    "ALTER TABLE sightings ADD COLUMN position INTEGER NOT NULL DEFAULT 0"
                )
        if "caption" not in columns:
            with self.db:
                self.db.execute(
                    "ALTER TABLE sightings ADD COLUMN caption TEXT NOT NULL DEFAULT ''"
                )
        self.prune()

    def store(self, scope, candidate, data, *, seen=None, position=0):
        """Verify original bytes before admission, deduplication and eviction.

        ``seen`` is the message's arrival time and ``position`` the image's place
        in it, so listings follow the chat rather than download completion.
        """
        # Enforce our own lower limit without changing process-wide Pillow settings
        # or warning filters shared with AstrBot and other worker threads.
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in FORMATS or img.width * img.height > MAX_PIXELS:
                raise ValueError("unsupported image or excessive pixel count")
            suffix, mime = FORMATS[img.format]
            frames = 2 if getattr(img, "is_animated", False) else 1
            img.verify()
        if len(data) > self.max_bytes:
            raise ValueError("image exceeds total cache capacity")
        digest = hashlib.sha256(data).hexdigest()
        with self.lock:
            path = self.images / (digest + suffix)
            if not path.exists():
                temporary = self.images / (uuid.uuid4().hex + ".part")
                try:
                    temporary.write_bytes(data)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
            now = time.time()
            with self.db:
                self.db.execute(
                    "INSERT OR IGNORE INTO assets VALUES (?, ?, ?, ?, ?)",
                    (digest, suffix, len(data), mime, frames),
                )
                caption = sanitize_caption(getattr(candidate, "caption", "") or "")
                self.db.execute(
                    """INSERT INTO sightings (id, scope, message_id, sender_id, sender_name,
                        origin, sent_at, created, digest, is_bot, position, caption)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope, message_id, origin, digest)
                    DO UPDATE SET sender_id=excluded.sender_id,
                        sender_name=excluded.sender_name, sent_at=excluded.sent_at,
                        created=excluded.created, is_bot=excluded.is_bot,
                        position=excluded.position,
                        caption=CASE WHEN excluded.caption != '' THEN excluded.caption ELSE sightings.caption END""",
                    (
                        "img_" + uuid.uuid4().hex[:16],
                        scope,
                        candidate.message_id,
                        candidate.sender_id,
                        candidate.sender_name[:120],
                        candidate.origin,
                        candidate.timestamp or now,
                        seen or now,
                        digest,
                        int(candidate.is_bot),
                        position,
                        caption,
                    ),
                )
            row = self.db.execute(
                "SELECT id FROM sightings WHERE scope=? AND message_id=? AND origin=? AND digest=?",
                (scope, candidate.message_id, candidate.origin, digest),
            ).fetchone()
            self.prune(scan_files=False)
            return row["id"]

    def prune(self, *, scan_files=True):
        """Expire metadata and evict oldest assets until within the byte budget."""
        with self.lock, self.db:
            self.db.execute(
                "DELETE FROM sightings WHERE created < ?",
                (time.time() - self.retention,),
            )
            self.db.execute(
                "DELETE FROM sightings WHERE id IN (SELECT id FROM sightings ORDER BY created DESC LIMIT -1 OFFSET ?)",
                (self.max_entries,),
            )
            # Oldest last sighting wins. Repeated images in active chats stay useful.
            rows = self.db.execute("""SELECT a.*, MAX(s.created) AS latest FROM assets a
                LEFT JOIN sightings s ON a.digest=s.digest GROUP BY a.digest ORDER BY latest""").fetchall()
            total = sum(row["size"] for row in rows)
            for row in rows:
                path = self.images / (row["digest"] + row["suffix"])
                if (
                    row["latest"] is None
                    or total > self.max_bytes
                    or (scan_files and not path.is_file())
                ):
                    path.unlink(missing_ok=True)
                    self.db.execute(
                        "DELETE FROM sightings WHERE digest=?", (row["digest"],)
                    )
                    self.db.execute(
                        "DELETE FROM assets WHERE digest=?", (row["digest"],)
                    )
                    total -= row["size"]
            if scan_files:
                known = {
                    row[0] + row[1]
                    for row in self.db.execute("SELECT digest, suffix FROM assets")
                }
                for path in self.images.iterdir():
                    if path.is_file() and path.name not in known:
                        path.unlink()

    def attach_followup_caption(
        self, scope, sender_id, caption, *, window_sec=FOLLOWUP_CAPTION_WINDOW
    ):
        """Attach an immediate follow-up text message to captionless images by the same sender."""
        clean = sanitize_caption(caption)
        if not clean or not sender_id or window_sec <= 0:
            return 0
        cutoff = time.time() - window_sec
        with self.lock, self.db:
            rows = self.db.execute(
                """SELECT id, caption FROM sightings
                WHERE scope=? AND sender_id=? AND origin='当前消息' AND is_bot=0 AND created>=?
                ORDER BY created DESC, position DESC LIMIT 3""",
                (scope, str(sender_id), cutoff),
            ).fetchall()
            updated = 0
            for row in rows:
                if not (row["caption"] or "").strip():
                    self.db.execute(
                        "UPDATE sightings SET caption=? WHERE id=?",
                        (clean, row["id"]),
                    )
                    updated += 1
                else:
                    break
            return updated

    def list_page(
        self,
        scope,
        *,
        limit=10,
        sender_id="",
        message_id="",
        before="",
        sender="",
        query="",
        dedupe=True,
    ):
        """List or search authorized sightings with optional spam collapsing."""
        bounded_limit = max(1, min(int(limit), 20))
        with self.lock:
            clauses = ["s.scope=?", "s.created>=?"]
            params = [scope, time.time() - self.retention]
            for key, value in (
                ("s.sender_id", sender_id),
                ("s.message_id", message_id),
            ):
                if value:
                    clauses.append(key + "=?")
                    params.append(value)
            sender_text = (sender or "").strip().lower()
            if sender_text:
                pattern = f"%{_escape_like(sender_text)}%"
                clauses.append(
                    "(LOWER(s.sender_name) LIKE ? ESCAPE '\\' OR LOWER(s.sender_id) LIKE ? ESCAPE '\\')"
                )
                params.extend([pattern, pattern])
            if before:
                cursor = self.db.execute(
                    "SELECT created, position FROM sightings WHERE scope=? AND id=?",
                    (scope, before),
                ).fetchone()
                if cursor is None:
                    return [], None
                # Newest message first; images within one message keep their order.
                clauses.append("(s.created, -s.position, s.id) < (?, ?, ?)")
                params.extend([cursor["created"], -cursor["position"], before])
            tokens = _tokenize_query(query)
            base_sql = (
                "SELECT s.id, s.message_id, s.sender_id, s.sender_name, s.origin,"
                " s.sent_at, s.created, s.position, s.digest, s.is_bot, s.caption, a.frames"
                " FROM sightings s JOIN assets a ON a.digest = s.digest WHERE "
                + " AND ".join(clauses)
                + " ORDER BY s.created DESC, s.position, s.id DESC LIMIT ?"
            )

            if tokens:
                rows = self.db.execute(
                    base_sql, [*params, SEARCH_SCAN_LIMIT]
                ).fetchall()
                if dedupe:
                    candidates, _ = _collapse_consecutive(rows)
                else:
                    candidates = [public_row(row) for row in rows]
                scored = []
                for idx, item in enumerate(candidates):
                    haystack = f"{item.get('caption', '')} {item.get('sender_name', '')}".lower()
                    hits = sum(1 for token in tokens if token in haystack)
                    if hits:
                        scored.append((hits, idx, item))
                scored.sort(key=lambda entry: (-entry[0], entry[1]))
                return [item for _, _, item in scored[:bounded_limit]], None

            if not dedupe:
                rows = self.db.execute(base_sql, [*params, bounded_limit]).fetchall()
                items = [public_row(row) for row in rows]
                return items, items[-1]["id"] if items else None

            fetch_limit = min(SEARCH_SCAN_LIMIT, max(bounded_limit * 10, 100))
            rows = self.db.execute(base_sql, [*params, fetch_limit]).fetchall()
            return _collapse_consecutive(rows, limit=bounded_limit)

    def recent(
        self,
        scope,
        *,
        limit=10,
        sender_id="",
        message_id="",
        before="",
        sender="",
        query="",
        dedupe=False,
    ):
        items, _ = self.list_page(
            scope,
            limit=limit,
            sender_id=sender_id,
            message_id=message_id,
            before=before,
            sender=sender,
            query=query,
            dedupe=dedupe,
        )
        return items

    def preview_grid(self, scope, image_ids, *, thumb_edge=GRID_THUMB_EDGE):
        """Build a bounded low-res labeled thumbnail grid for captionless selection."""
        ordered_ids = list(dict.fromkeys(str(i) for i in image_ids if i))[
            :MAX_GRID_IMAGES
        ]
        if not ordered_ids:
            return None
        cutoff = time.time() - self.retention
        blobs = []
        with self.lock:
            for image_id in ordered_ids:
                row = self.db.execute(
                    """SELECT s.id, s.digest, a.suffix, a.frames FROM sightings s
                    JOIN assets a ON a.digest=s.digest
                    WHERE s.scope=? AND s.id=? AND s.created>=?""",
                    (scope, image_id, cutoff),
                ).fetchone()
                if row is None:
                    continue
                path = self.images / (row["digest"] + row["suffix"])
                try:
                    blobs.append((row["id"], row["frames"] > 1, path.read_bytes()))
                except OSError:
                    continue

        edge = max(64, min(int(thumb_edge), 512))
        thumbs = []
        included_ids = []
        for image_id, is_animated, data in blobs:
            try:
                with Image.open(io.BytesIO(data)) as img:
                    img.seek(0)
                    # Shrink before RGBA/EXIF expansion so memory stays bounded.
                    img.thumbnail((edge, edge), Image.Resampling.LANCZOS)
                    rgba = ImageOps.exif_transpose(img).convert("RGBA")
                    background = Image.new("RGB", rgba.size, "white")
                    background.paste(rgba, mask=rgba.getchannel("A"))
                included_ids.append(image_id)
                tag = (
                    f"#{len(included_ids)} GIF"
                    if is_animated
                    else f"#{len(included_ids)}"
                )
                thumbs.append((tag, background))
            except (OSError, ValueError):
                continue

        if not thumbs:
            return None

        cols = max(1, min(3, math.ceil(math.sqrt(len(thumbs)))))
        rows = math.ceil(len(thumbs) / cols)
        cell_w = max(frame.width for _, frame in thumbs)
        cell_h = max(frame.height for _, frame in thumbs)
        slot_w = max(cell_w, GRID_MIN_SLOT_WIDTH)
        slot_h = GRID_HEADER_HEIGHT + cell_h
        sheet_w = cols * slot_w + (cols + 1) * GRID_PADDING
        sheet_h = rows * slot_h + (rows + 1) * GRID_PADDING

        sheet = Image.new("RGB", (sheet_w, sheet_h), GRID_BG_COLOR)
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.load_default(size=13)
        except TypeError:
            font = ImageFont.load_default()

        for pos, (label, frame) in enumerate(thumbs):
            row_idx, col_idx = divmod(pos, cols)
            slot_x = GRID_PADDING + col_idx * (slot_w + GRID_PADDING)
            slot_y = GRID_PADDING + row_idx * (slot_h + GRID_PADDING)
            draw.rectangle(
                [slot_x, slot_y, slot_x + slot_w - 1, slot_y + GRID_HEADER_HEIGHT - 1],
                fill="white",
            )
            draw.text((slot_x + 4, slot_y + 2), label, fill=GRID_LABEL_COLOR, font=font)
            paste_x = slot_x + (slot_w - frame.width) // 2
            paste_y = slot_y + GRID_HEADER_HEIGHT + (cell_h - frame.height) // 2
            sheet.paste(frame, (paste_x, paste_y))

        output = io.BytesIO()
        sheet.save(output, format="JPEG", quality=80)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return included_ids, encoded, cols, rows

    def by_message(self, scope, message_ids):
        """Map message IDs to the images each message carried itself, in order."""
        message_ids = list(message_ids)
        with self.lock:
            rows = self.db.execute(
                f"""SELECT id, message_id FROM sightings
                WHERE scope=? AND created>=? AND origin != ?
                AND message_id IN ({",".join("?" * len(message_ids))})
                ORDER BY created, position""",
                (scope, time.time() - self.retention, "引用", *message_ids),
            ).fetchall()
        result = {}
        for row in rows:
            result.setdefault(row["message_id"], []).append(row["id"])
        return result

    def preview(self, scope, image_id, *, frame_count=None):
        """Load only a currently authorized sighting, returning a bounded preview."""
        with self.lock:
            row = self.db.execute(
                """SELECT s.*, a.suffix, a.frames FROM sightings s JOIN assets a ON a.digest=s.digest
                WHERE s.scope=? AND s.id=? AND s.created>=?""",
                (scope, image_id, time.time() - self.retention),
            ).fetchone()
            if row is None:
                raise LookupError(
                    "图片不存在、已过期或不属于当前会话，请重新查询图片列表。"
                )
            try:
                data = (self.images / (row["digest"] + row["suffix"])).read_bytes()
            except FileNotFoundError:
                raise LookupError("缓存文件已被清理，请重新发送图片。") from None

        sheet_result = None
        if row["frames"] > 1 and self.animated_contact_sheet:
            count = (
                self.animated_frame_count
                if frame_count is None
                else max(1, min(int(frame_count), MAX_ANIMATED_FRAMES))
            )
            if count > 1:
                try:
                    sheet_result = _render_animated_contact_sheet_jpeg(
                        data, count, self.animated_cell_max_edge
                    )
                except (OSError, ValueError):
                    sheet_result = None

        if sheet_result is not None:
            rendered, meta = sheet_result
        else:
            rendered, meta = _render_single_frame_jpeg(data), None

        info = public_row(
            {
                key: row[key]
                for key in (
                    "id",
                    "message_id",
                    "sender_id",
                    "sender_name",
                    "origin",
                    "sent_at",
                    "is_bot",
                    "caption",
                    "frames",
                )
            }
        )
        if meta is not None:
            info["total_frames"] = meta["total_frames"]
            info["sampled_frames"] = meta["sampled_frames"]
            info["grid"] = f"{meta['cols']}x{meta['rows']}"
            if meta["scanned_frames"] < meta["total_frames"]:
                info["scanned_frames"] = meta["scanned_frames"]
                info["preview"] = (
                    f"动图多帧网格预览（前 {meta['scanned_frames']}/{meta['total_frames']} 帧中"
                    f"等间隔采样 {meta['sampled_frames']} 帧，{meta['cols']}×{meta['rows']} 网格，"
                    "每格上方 #K 为原始帧号；长边最多 2048px）"
                )
            else:
                info["preview"] = (
                    f"动图多帧网格预览（共 {meta['total_frames']} 帧，等间隔采样 "
                    f"{meta['sampled_frames']} 帧，{meta['cols']}×{meta['rows']} 网格，"
                    "每格上方 #K 为原始帧号；长边最多 2048px）"
                )
        else:
            info["preview"] = (
                "缩略预览，长边最多 2048px；动图仅首帧"
                if row["frames"] > 1
                else "预览，长边最多 2048px"
            )
        return info, base64.b64encode(rendered).decode("ascii")

    def close(self):
        with self.lock:
            self.db.close()

    def bind_scope(self, old, new):
        """Bind messages received before the first conversation was created."""
        if old == new:
            return
        with self.lock, self.db:
            for table in ("sightings", "authors"):
                self.db.execute(
                    f"UPDATE OR IGNORE {table} SET scope=? WHERE scope=?", (new, old)
                )
                self.db.execute(f"DELETE FROM {table} WHERE scope=?", (old,))

    def remember_author(
        self,
        scope,
        aliases,
        message_id,
        sender_id,
        sender_name,
        timestamp,
        is_bot=False,
    ):
        """Persist verified platform identifiers; never infer authors from text."""
        now = time.time()
        with self.lock, self.db:
            for alias in dict.fromkeys(str(a) for a in aliases if a):
                self.db.execute(
                    "INSERT OR REPLACE INTO authors VALUES (?,?,?,?,?,?,?,?)",
                    (
                        scope,
                        alias[:512],
                        str(message_id),
                        str(sender_id),
                        str(sender_name)[:120],
                        timestamp or now,
                        int(is_bot),
                        now,
                    ),
                )
            self.db.execute(
                "DELETE FROM authors WHERE created<?", (now - self.retention,)
            )
            self.db.execute(
                "DELETE FROM authors WHERE rowid NOT IN "
                "(SELECT rowid FROM authors ORDER BY created DESC LIMIT ?)",
                (self.max_entries,),
            )

    def find_author(self, scope, aliases):
        with self.lock:
            for alias in aliases:
                if not alias:
                    continue
                row = self.db.execute(
                    "SELECT * FROM authors WHERE scope=? AND alias=? AND created>=?",
                    (scope, str(alias), time.time() - self.retention),
                ).fetchone()
                if row:
                    return SimpleNamespace(
                        original_message_id=row["message_id"],
                        sender_id=row["sender_id"],
                        sender_name=row["sender_name"],
                        timestamp=row["sent_at"],
                        is_bot=bool(row["is_bot"]),
                    )
        return None
