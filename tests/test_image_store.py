import asyncio
import base64
import io
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from data.plugins.astrbot_plugin_preserve_atbot.image_extraction import Candidate
from data.plugins.astrbot_plugin_preserve_atbot.image_store import (
    ImageStore,
    PublicResolver,
    read_source,
    validate_url,
)
from PIL import Image

CANDIDATE = Candidate("unused", "m1", "当前消息", "u1", "张三", 100)


@pytest.fixture
def cache(tmp_path):
    store = ImageStore(tmp_path)
    yield store
    store.close()


def test_scope_dedup_preview_and_restart(cache, png_bytes):
    first = cache.store("bot1/group1", CANDIDATE, png_bytes)
    assert first == cache.store("bot1/group1", CANDIDATE, png_bytes)
    second = cache.store("bot2/group1", CANDIDATE, png_bytes)
    assert first != second
    assert len(list(cache.images.iterdir())) == 1
    with pytest.raises(LookupError):
        cache.preview("bot1/group1", second)
    with pytest.raises(LookupError):
        cache.preview("bot2/group2", second)
    info, encoded = cache.preview("bot1/group1", first)
    assert info["id"] == first
    assert Image.open(io.BytesIO(base64.b64decode(encoded))).size == (32, 24)
    reopened = ImageStore(cache.root)
    assert reopened.recent("bot1/group1")[0]["id"] == first
    reopened.close()


def test_expiration_cannot_be_bypassed_by_known_id(cache, png_bytes, monkeypatch):
    monkeypatch.setattr(
        "data.plugins.astrbot_plugin_preserve_atbot.image_store.time.time",
        lambda: 1_000_000,
    )
    image_id = cache.store("scope", CANDIDATE, png_bytes)
    monkeypatch.setattr(
        "data.plugins.astrbot_plugin_preserve_atbot.image_store.time.time",
        lambda: 2_000_000,
    )
    assert cache.recent("scope") == []
    with pytest.raises(LookupError):
        cache.preview("scope", image_id)
    cache.prune()
    assert list(cache.images.iterdir()) == []


def test_byte_budget_evicts_oldest_asset(tmp_path, png_bytes, monkeypatch):
    output = io.BytesIO()
    Image.new("RGB", (32, 24), "blue").save(output, format="PNG")
    other = output.getvalue()
    cache = ImageStore(tmp_path, max_bytes=max(len(png_bytes), len(other)))
    monkeypatch.setattr(
        "data.plugins.astrbot_plugin_preserve_atbot.image_store.time.time", lambda: 1000
    )
    first = cache.store("scope", CANDIDATE, png_bytes)
    monkeypatch.setattr(
        "data.plugins.astrbot_plugin_preserve_atbot.image_store.time.time", lambda: 1001
    )
    second = cache.store("scope", replace(CANDIDATE, message_id="m2"), other)
    with pytest.raises(LookupError):
        cache.preview("scope", first)
    assert cache.recent("scope")[0]["id"] == second
    assert (
        sum(path.stat().st_size for path in cache.images.iterdir()) <= cache.max_bytes
    )
    cache.close()


def test_invalid_image_and_missing_file(cache, png_bytes):
    with pytest.raises(OSError):
        cache.store("scope", CANDIDATE, b"<html>not an image</html>")
    image_id = cache.store("scope", CANDIDATE, png_bytes)
    next(cache.images.iterdir()).unlink()
    with pytest.raises(LookupError, match="清理"):
        cache.preview("scope", image_id)
    cache.prune()
    assert cache.recent("scope") == []


def test_concurrent_admission_and_filters(cache, png_bytes):
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(
            pool.map(lambda _: cache.store("scope", CANDIDATE, png_bytes), range(12))
        )
    assert len(set(ids)) == 1
    assert cache.recent("scope", sender_id="other") == []
    assert cache.recent("scope", message_id="m1")[0]["id"] == ids[0]
    assert cache.recent("scope", before="not-owned") == []


def test_pagination_with_equal_timestamps(cache, png_bytes, monkeypatch):
    monkeypatch.setattr(
        "data.plugins.astrbot_plugin_preserve_atbot.image_store.time.time", lambda: 1000
    )
    ids = {
        cache.store("scope", replace(CANDIDATE, message_id=str(i)), png_bytes)
        for i in range(5)
    }
    first = cache.recent("scope", limit=2)
    second = cache.recent("scope", limit=3, before=first[-1]["id"])
    assert {row["id"] for row in first + second} == ids


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/a",
        "http://10.0.0.1/a",
        "http://[::1]/a",
        "http://169.254.169.254/a",
        "http://user:password@example.org/a",
        "file:///a",
        "https://example.org:8080/a",
        "http://[::ffff:127.0.0.1]/a",
        "http://224.0.0.1/a",
        "http://[ff02::1]/a",
        "http://[fec0::1]/a",
    ],
)
def test_unsafe_urls(url):
    with pytest.raises(ValueError):
        validate_url(url)


async def test_dns_resolution_checks_actual_connector_addresses(monkeypatch):
    resolver = PublicResolver()

    async def unsafe(*args):
        return [{"host": "127.0.0.1"}]

    monkeypatch.setattr(resolver.resolver, "resolve", unsafe)
    with pytest.raises(ValueError):
        await resolver.resolve("gchat.qpic.cn", 443)
    await resolver.close()


class Response:
    def __init__(self, data=b"", status=200, headers=None):
        self.status = status
        self.headers = headers or {}
        self.content_length = None
        self.content = self
        self.data = data

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    async def iter_chunked(self, size):
        yield self.data


async def test_redirect_to_private_address_is_not_requested():
    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return Response(status=302, headers={"Location": "http://127.0.0.1/secret"})

    with pytest.raises(ValueError):
        await read_source(
            NS(get=get), "https://gchat.qpic.cn/a", local_allowed=False, max_bytes=1024
        )
    assert len(calls) == 1


async def test_stream_limit_and_local_sources(tmp_path, png_bytes):
    session = NS(get=lambda *args, **kwargs: Response(b"a" * 11))
    with pytest.raises(ValueError, match="size"):
        await read_source(
            session, "https://gchat.qpic.cn/a", local_allowed=False, max_bytes=10
        )
    path = tmp_path / "图.png"
    path.write_bytes(png_bytes)
    assert (
        await read_source(None, path.as_uri(), local_allowed=True, max_bytes=1024)
        == png_bytes
    )
    with pytest.raises(ValueError):
        await read_source(None, str(path), local_allowed=False, max_bytes=1024)
    with pytest.raises(ValueError):
        await read_source(
            None,
            "base64://" + base64.b64encode(png_bytes).decode(),
            local_allowed=True,
            max_bytes=10,
        )


async def test_total_download_deadline():
    class SlowResponse(Response):
        async def iter_chunked(self, size):
            await asyncio.sleep(10)
            yield b"x"

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            read_source(
                NS(get=lambda *args, **kwargs: SlowResponse()),
                "https://gchat.qpic.cn/a",
                local_allowed=False,
                max_bytes=10,
            ),
            timeout=0.01,
        )


async def test_http_compression_is_disabled_before_body_read():
    def get(url, **kwargs):
        assert kwargs["auto_decompress"] is False
        assert kwargs["headers"]["Accept-Encoding"] == "identity"
        return Response(headers={"Content-Encoding": "gzip"})

    with pytest.raises(ValueError, match="compressed"):
        await read_source(
            NS(get=get), "https://gchat.qpic.cn/a", local_allowed=False, max_bytes=10
        )


def test_admission_does_not_scan_directory_but_maintenance_does(cache, png_bytes):
    orphan = cache.images / "orphan.part"
    orphan.write_bytes(b"interrupted write")
    cache.store("scope", CANDIDATE, png_bytes)
    assert orphan.exists()
    cache.prune()
    assert not orphan.exists()


def test_large_preview_is_resized_before_rgba_copy(cache, monkeypatch):
    output = io.BytesIO()
    Image.new("RGB", (4000, 3000), "blue").save(output, format="JPEG")
    image_id = cache.store("scope", CANDIDATE, output.getvalue())
    original = Image.Image.convert

    def convert(image, mode=None, *args, **kwargs):
        if mode == "RGBA":
            assert max(image.size) <= 2048
        return original(image, mode, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "convert", convert)
    _, encoded = cache.preview("scope", image_id)
    assert Image.open(io.BytesIO(base64.b64decode(encoded))).size == (2048, 1536)


def test_bot_attribution_is_stored_and_exposed_only_when_true(cache, png_bytes):
    user = cache.store("s", CANDIDATE, png_bytes)
    bot = cache.store("s", replace(CANDIDATE, message_id="m2", is_bot=True), png_bytes)
    flags = {row["id"]: row.get("sender_is_bot") for row in cache.recent("s")}
    assert flags == {user: None, bot: True}
    assert cache.preview("s", bot)[0]["sender_is_bot"] is True
    assert "sender_is_bot" not in cache.preview("s", user)[0]


def test_listing_follows_arrival_and_position(cache, png_bytes):
    now = time.time()
    later = cache.store("s", replace(CANDIDATE, message_id="m2"), png_bytes, seen=now)
    second = cache.store("s", CANDIDATE, png_bytes, seen=now - 1, position=1)
    first = cache.store("s", replace(CANDIDATE, origin="引用"), png_bytes, seen=now - 1)
    assert [row["id"] for row in cache.recent("s")] == [later, first, second]
    assert [row["id"] for row in cache.recent("s", before=first)] == [second]


def test_history_lookup_returns_only_own_images(cache, png_bytes):
    own = cache.store("s", CANDIDATE, png_bytes)
    cache.store("s", replace(CANDIDATE, origin="引用"), png_bytes)
    assert cache.by_message("s", ["m1", "m2"]) == {"m1": [own]}
    assert cache.by_message("other", ["m1"]) == {}


def test_existing_index_gains_position_column(tmp_path, png_bytes):
    import sqlite3

    db = sqlite3.connect(tmp_path / "index.sqlite3")
    db.execute("""CREATE TABLE sightings (
        id TEXT PRIMARY KEY, scope TEXT NOT NULL, message_id TEXT NOT NULL,
        sender_id TEXT NOT NULL, sender_name TEXT NOT NULL,
        origin TEXT NOT NULL, sent_at REAL NOT NULL, created REAL NOT NULL,
        digest TEXT NOT NULL, is_bot INTEGER NOT NULL DEFAULT 0,
        UNIQUE(scope, message_id, origin, digest))""")
    db.close()
    cache = ImageStore(tmp_path)
    image_id = cache.store("s", CANDIDATE, png_bytes, position=2)
    assert cache.recent("s")[0]["id"] == image_id
    cache.close()


def test_author_aliases_are_scoped_expire_and_bind_only_unbound_messages(tmp_path):
    store = ImageStore(tmp_path)
    try:
        store.remember_author(
            "unbound", ["native", "index"], "native", "101", "Alice", 100
        )
        assert store.find_author("other", ["index"]) is None
        store.bind_scope("unbound", "first-branch")
        author = store.find_author("first-branch", ["index"])
        assert author.sender_id == "101" and author.original_message_id == "native"
        assert store.find_author("unbound", ["index"]) is None
        assert store.find_author("second-branch", ["index"]) is None
        store.db.execute("UPDATE authors SET created=0")
        store.db.commit()
        assert store.find_author("first-branch", ["index"]) is None
        store.max_entries = 3
        for i in range(5):
            store.remember_author("scope", [str(i)], str(i), "bot", "Bot", 100, True)
        assert store.db.execute("SELECT COUNT(*) FROM authors").fetchone()[0] == 3
        assert store.find_author("scope", ["4"]).is_bot
    finally:
        store.close()


def _solid_png(color, size=(32, 24), mode="RGB"):
    output = io.BytesIO()
    Image.new(mode, size, color).save(output, format="PNG")
    return output.getvalue()


def test_existing_index_gains_caption_column(tmp_path, png_bytes):
    import sqlite3

    db = sqlite3.connect(tmp_path / "index.sqlite3")
    db.execute("""CREATE TABLE sightings (
        id TEXT PRIMARY KEY, scope TEXT NOT NULL, message_id TEXT NOT NULL,
        sender_id TEXT NOT NULL, sender_name TEXT NOT NULL,
        origin TEXT NOT NULL, sent_at REAL NOT NULL, created REAL NOT NULL,
        digest TEXT NOT NULL, is_bot INTEGER NOT NULL DEFAULT 0,
        position INTEGER NOT NULL DEFAULT 0,
        UNIQUE(scope, message_id, origin, digest))""")
    db.close()
    cache = ImageStore(tmp_path)
    try:
        image_id = cache.store(
            "s", replace(CANDIDATE, caption="升级后的配文"), png_bytes
        )
        row = cache.recent("s")[0]
        assert row["id"] == image_id and row["caption"] == "升级后的配文"
    finally:
        cache.close()


def test_search_by_query_fuzzy_sender_animated_and_readable_time(cache, png_bytes):
    gif_buf = io.BytesIO()
    Image.new("RGB", (24, 24), "red").save(
        gif_buf,
        format="GIF",
        save_all=True,
        append_images=[Image.new("RGB", (24, 24), "blue")],
    )
    err_id = cache.store(
        "s",
        replace(
            CANDIDATE,
            message_id="m1",
            sender_id="1001",
            sender_name="张三_dev",
            timestamp=1700000000,
            caption="Redis 连接超时报错截图",
        ),
        png_bytes,
    )
    gif_id = cache.store(
        "s",
        replace(
            CANDIDATE,
            message_id="m2",
            sender_id="1002",
            sender_name="李四",
            timestamp=1700000060,
            caption="搞笑猫咪表情包",
        ),
        gif_buf.getvalue(),
    )

    by_query, cursor = cache.list_page("s", query="报错截图")
    assert [row["id"] for row in by_query] == [err_id]
    assert cursor is None
    assert "animated" not in by_query[0]
    assert ":" in by_query[0]["sent_at"] and "-" in by_query[0]["sent_at"]

    by_alnum, _ = cache.list_page("s", query="redis")
    assert [row["id"] for row in by_alnum] == [err_id]

    by_nick, _ = cache.list_page("s", sender="张三_")
    assert [row["id"] for row in by_nick] == [err_id]
    # Escaped wildcard must not match arbitrary names.
    assert cache.list_page("s", sender="张三%")[0] == []

    by_gif, _ = cache.list_page("s", query="猫咪")
    assert [row["id"] for row in by_gif] == [gif_id]
    assert by_gif[0]["animated"] is True

    assert cache.list_page("s", query="完全不存在的关键词")[0] == []


def test_followup_caption_attaches_only_to_recent_captionless_own_images(
    cache, png_bytes, monkeypatch
):
    now = 1_700_000_000.0
    monkeypatch.setattr(
        "data.plugins.astrbot_plugin_preserve_atbot.image_store.time.time",
        lambda: now,
    )
    captioned = cache.store(
        "s",
        replace(CANDIDATE, message_id="m1", caption="已有说明"),
        png_bytes,
        seen=now,
    )
    bare1 = cache.store(
        "s", replace(CANDIDATE, message_id="m2"), png_bytes, seen=now + 1
    )
    bare2 = cache.store(
        "s", replace(CANDIDATE, message_id="m3"), png_bytes, seen=now + 2
    )
    quoted = cache.store(
        "s",
        replace(CANDIDATE, message_id="m4", origin="引用"),
        png_bytes,
        seen=now + 3,
    )
    other_user = cache.store(
        "s",
        replace(CANDIDATE, message_id="m5", sender_id="u2"),
        png_bytes,
        seen=now + 4,
    )
    monkeypatch.setattr(
        "data.plugins.astrbot_plugin_preserve_atbot.image_store.time.time",
        lambda: now + 10,
    )
    updated = cache.attach_followup_caption("s", "u1", "紧跟着补充的说明")
    assert updated == 2
    rows = {row["id"]: row for row in cache.recent("s", limit=10)}
    assert rows[captioned]["caption"] == "已有说明"
    assert rows[bare1]["caption"] == "紧跟着补充的说明"
    assert rows[bare2]["caption"] == "紧跟着补充的说明"
    assert "caption" not in rows[quoted]
    assert "caption" not in rows[other_user]


def test_consecutive_spam_collapse_and_pagination_cursor(cache, monkeypatch):
    now = 1_700_000_000.0
    monkeypatch.setattr(
        "data.plugins.astrbot_plugin_preserve_atbot.image_store.time.time",
        lambda: now,
    )
    sticker = _solid_png("red")
    shot = _solid_png("blue")
    older = _solid_png("green")

    old_id = cache.store("s", replace(CANDIDATE, message_id="m0"), older, seen=now)
    shot_id = cache.store("s", replace(CANDIDATE, message_id="m1"), shot, seen=now + 1)
    for idx in range(3):
        cache.store(
            "s",
            replace(CANDIDATE, message_id=f"spam_{idx}"),
            sticker,
            seen=now + 10 + idx,
        )

    page1, cursor1 = cache.list_page("s", limit=1, dedupe=True)
    assert len(page1) == 1 and page1[0]["repeat_count"] == 3
    page2, cursor2 = cache.list_page("s", limit=2, before=cursor1, dedupe=True)
    assert [row["id"] for row in page2] == [shot_id, old_id]
    assert all("repeat_count" not in row for row in page2)
    assert cache.list_page("s", limit=2, before=cursor2, dedupe=True)[0] == []


def test_preview_grid_enforces_scope_resizes_before_rgba_and_renders_jpeg(
    cache, monkeypatch
):
    red_big = _solid_png("red", size=(1600, 1200))
    transparent = _solid_png((0, 0, 255, 0), size=(64, 64), mode="RGBA")
    first = cache.store("s1", replace(CANDIDATE, message_id="m1"), red_big)
    second = cache.store("s1", replace(CANDIDATE, message_id="m2"), transparent)
    other_scope = cache.store("s2", replace(CANDIDATE, message_id="m3"), red_big)

    original = Image.Image.convert

    def checked_convert(image, mode=None, *args, **kwargs):
        if mode == "RGBA":
            assert max(image.size) <= 320
        return original(image, mode, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "convert", checked_convert)
    included, encoded, cols, rows = cache.preview_grid(
        "s1", [first, other_scope, second]
    )
    assert included == [first, second]
    assert (cols, rows) == (2, 1)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as sheet:
        assert sheet.format == "JPEG"
        colors = [
            rgb for _, rgb in sheet.getcolors(maxcolors=sheet.width * sheet.height)
        ]
        assert any(r > 200 and g < 60 and b < 60 for r, g, b in colors)
        assert any(min(rgb) > 235 for rgb in colors)


def _make_animated_bytes(colors, *, size=(64, 48), fmt="GIF", transparent=False):
    frames = []
    for color in colors:
        if transparent:
            frame = Image.new("RGBA", size, (0, 0, 0, 0))
            cx0, cy0 = size[0] // 4, size[1] // 4
            cx1, cy1 = size[0] - cx0, size[1] - cy0
            for x in range(cx0, cx1):
                for y in range(cy0, cy1):
                    frame.putpixel((x, y), (*color, 255))
        else:
            frame = Image.new("RGB", size, color)
        frames.append(frame)
    output = io.BytesIO()
    save_kwargs = {"format": fmt, "save_all": True, "append_images": frames[1:]}
    if fmt == "GIF" and transparent:
        save_kwargs["disposal"] = 2
    frames[0].save(output, **save_kwargs)
    return output.getvalue()


def test_animated_contact_sheet_samples_gif_webp_and_apng(cache, png_bytes):
    static_id = cache.store("scope", CANDIDATE, png_bytes)
    gif_data = _make_animated_bytes([(255, 0, 0), (0, 255, 0), (0, 0, 255)])
    gif_id = cache.store("scope", replace(CANDIDATE, message_id="m2"), gif_data)

    rows = {row["id"]: row for row in cache.recent("scope")}
    assert "animated" not in rows[static_id]
    assert rows[gif_id]["animated"] is True

    info, encoded = cache.preview("scope", gif_id)
    assert info["animated"] is True
    assert info["total_frames"] == 3
    assert info["sampled_frames"] == 3
    assert info["grid"] == "2x2"
    assert "网格预览" in info["preview"]
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as sheet:
        assert sheet.format == "JPEG"
        assert max(sheet.size) <= 2048
        colors = [
            rgb for _, rgb in sheet.getcolors(maxcolors=sheet.width * sheet.height)
        ]
        assert any(r > 200 and g < 60 and b < 60 for r, g, b in colors)
        assert any(g > 200 and r < 60 and b < 60 for r, g, b in colors)
        assert any(b > 200 and r < 60 and g < 60 for r, g, b in colors)

    webp_data = _make_animated_bytes(
        [(255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)], fmt="WEBP"
    )
    webp_id = cache.store("scope", replace(CANDIDATE, message_id="m3"), webp_data)
    webp_info, _ = cache.preview("scope", webp_id, frame_count=2)
    assert webp_info["total_frames"] == 4
    assert webp_info["sampled_frames"] == 2
    assert webp_info["grid"] == "2x1"

    apng_data = _make_animated_bytes([(255, 0, 0), (0, 255, 0), (0, 0, 255)], fmt="PNG")
    apng_id = cache.store("scope", replace(CANDIDATE, message_id="m4"), apng_data)
    apng_info, _ = cache.preview("scope", apng_id)
    assert apng_info["animated"] is True
    assert apng_info["total_frames"] == 3
    assert apng_info["sampled_frames"] == 3


def test_animated_frame_count_override_and_disabled_fallback(tmp_path):
    gif_data = _make_animated_bytes(
        [(255, 0, 0)] + [(0, i * 20, 255) for i in range(1, 12)], size=(40, 30)
    )
    enabled = ImageStore(tmp_path / "on", animated_frame_count=8)
    try:
        image_id = enabled.store("scope", CANDIDATE, gif_data)
        default_info, _ = enabled.preview("scope", image_id)
        assert default_info["sampled_frames"] == 8
        assert default_info["grid"] == "4x2"

        first_only_info, first_only_b64 = enabled.preview(
            "scope", image_id, frame_count=1
        )
        assert "首帧" in first_only_info["preview"]
        assert "grid" not in first_only_info
        with Image.open(io.BytesIO(base64.b64decode(first_only_b64))) as first_frame:
            assert first_frame.size == (40, 30)
            assert first_frame.getpixel((20, 15))[0] > 200
    finally:
        enabled.close()

    disabled = ImageStore(tmp_path / "off", animated_contact_sheet=False)
    try:
        image_id = disabled.store("scope", CANDIDATE, gif_data)
        info, _ = disabled.preview("scope", image_id, frame_count=6)
        assert "首帧" in info["preview"]
        assert "grid" not in info
    finally:
        disabled.close()


def test_animated_transparent_frames_flatten_to_white(cache):
    gif_data = _make_animated_bytes(
        [(220, 20, 20), (20, 20, 220)], size=(48, 48), transparent=True
    )
    image_id = cache.store("scope", CANDIDATE, gif_data)
    _, encoded = cache.preview("scope", image_id)
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as sheet:
        # Outer background and transparent borders stay bright, not black.
        assert min(sheet.getpixel((10, 30))) > 200


def test_animated_preview_resizes_frames_before_rgba_and_caps_sheet(
    tmp_path, monkeypatch
):
    webp_data = _make_animated_bytes(
        [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)],
        size=(1200, 900),
        fmt="WEBP",
    )
    store = ImageStore(tmp_path, animated_frame_count=16, animated_cell_max_edge=640)
    try:
        image_id = store.store("scope", CANDIDATE, webp_data)
        original = Image.Image.convert

        def checked_convert(image, mode=None, *args, **kwargs):
            if mode == "RGBA":
                assert max(image.size) <= 640
            return original(image, mode, *args, **kwargs)

        monkeypatch.setattr(Image.Image, "convert", checked_convert)
        _, encoded = store.preview("scope", image_id)
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as sheet:
            assert max(sheet.size) <= 2048
    finally:
        store.close()


def test_animated_scan_budget_bounds_excessive_frames(cache, monkeypatch):
    from data.plugins.astrbot_plugin_preserve_atbot import image_store

    gif_data = _make_animated_bytes(
        [(i * 10 % 256, 0, 255 - i * 10 % 256) for i in range(12)]
    )
    image_id = cache.store("scope", CANDIDATE, gif_data)
    monkeypatch.setattr(image_store, "MAX_ANIMATED_SCAN_FRAMES", 5)
    info, _ = cache.preview("scope", image_id, frame_count=4)
    assert info["total_frames"] == 12
    assert info["scanned_frames"] == 5
    assert info["sampled_frames"] == 4
    assert "前 5/12 帧" in info["preview"]
