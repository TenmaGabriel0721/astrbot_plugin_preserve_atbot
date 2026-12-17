import asyncio
import io
import json
import threading
from types import SimpleNamespace as NS

import pytest
from mcp.types import ImageContent
from PIL import Image


class Event:
    def __init__(
        self,
        chain=(),
        raw=None,
        *,
        platform="qq_official",
        platform_id="bot1",
        scope="qq_official:group:g1",
        message_id="m1",
        group_id="",
        self_id="bot",
        quote=None,
    ):
        self.platform = platform
        self.platform_id = platform_id
        self.unified_msg_origin = scope
        self.group_id = group_id
        self.self_id = self_id
        self.quote = quote
        self.message_obj = NS(
            message=list(chain),
            raw_message=NS(raw_data=raw or {}),
            message_id=message_id,
            timestamp=100,
        )
        self.extras = {}

    def get_platform_name(self):
        return self.platform

    def get_platform_id(self):
        return self.platform_id

    def get_messages(self):
        return self.message_obj.message

    def get_group_id(self):
        return self.group_id

    def get_self_id(self):
        return self.self_id

    def get_sender_id(self):
        return "u1"

    def get_sender_name(self):
        return "张三"

    def get_extra(self, key):
        return self.extras.get(key)

    def set_extra(self, key, value):
        self.extras[key] = value


class Context:
    def __init__(self, modalities=()):
        self.provider = NS(provider_config={"modalities": list(modalities)})

    def get_using_provider(self, umo=None):
        return self.provider

    def get_provider_by_id(self, provider_id):
        return self.provider


def scope_of(event):
    platform, group = event.get_platform_id(), event.get_group_id()
    if group:
        return f"{platform}|group:{group}"
    return f"{platform}|private:{event.unified_msg_origin}"


def make_service(module, root, settings=None):
    # main.py looks up the quoted message; tests state it per event.
    return module.ImageCacheService(
        Context(),
        settings or {},
        root,
        scope_of=scope_of,
        allowed=lambda event: True,
        find_quote=lambda event: event.quote,
    )


@pytest.fixture
async def plugin(image_module, tmp_path):
    instance = make_service(image_module, tmp_path / "image_cache")
    await instance.initialize()
    yield instance
    await instance.terminate()


async def test_capture_without_wakeup_and_repeated_view(
    plugin, tmp_path, png_bytes, image_module
):
    path = tmp_path / "image.png"
    path.write_bytes(png_bytes)
    event = Event([NS(type="Image", file=str(path))])
    await plugin.capture(event)
    state = event.get_extra(image_module.EVENT_KEY)
    ids = [image["id"] for image in state["images"]]
    assert len(ids) == 1 and state["failed"] == 0
    await plugin.capture(event)
    listed = json.loads(await plugin.list_images(event))
    assert len(listed["images"]) == 1
    # Original framework temporary file may disappear; plugin retains its own bytes.
    path.unlink()
    for _ in range(2):
        result = await plugin.view_images(event, ids)
        assert not result.isError
        assert any(isinstance(item, ImageContent) for item in result.content)


async def test_qq_forward_url_to_cache_to_model(
    plugin, image_module, png_bytes, monkeypatch
):
    seen = []

    async def download(session, ref, **kwargs):
        seen.append(ref)
        assert not kwargs["local_allowed"]
        return png_bytes

    monkeypatch.setattr(image_module, "read_source", download)
    event = Event(
        raw={
            "msg_elements": [
                {"id": "forward-child", "content": "https://gchat.qpic.cn/a?sig=xyz"}
            ]
        }
    )
    await plugin.capture(event)
    image_id = event.get_extra(image_module.EVENT_KEY)["images"][0]["id"]
    result = await plugin.view_images(event, [image_id])
    assert seen == ["https://gchat.qpic.cn/a?sig=xyz"]
    assert json.loads(result.content[0].text)["message_id"] == "forward-child"
    assert isinstance(result.content[1], ImageContent)
    assert "xyz" not in await plugin.list_images(event)


async def test_tools_enforce_platform_and_conversation(plugin, png_bytes):
    from data.plugins.astrbot_plugin_preserve_atbot.image_extraction import Candidate

    event = Event()
    image_id = plugin.cache.store(
        plugin.scope_of(event), Candidate("unused", "m1", "当前消息"), png_bytes
    )
    for other in (
        Event(scope="other"),
        Event(platform_id="bot2"),
        Event(platform="telegram"),
    ):
        assert (await plugin.view_images(other, [image_id])).isError
        assert image_id not in await plugin.list_images(other)
    assert (await plugin.view_images(event, [image_id] * 4)).isError
    assert (await plugin.view_images(event, "not-a-list")).isError


async def test_request_only_adds_metadata_and_retains_current_images(
    plugin, image_module, png_bytes
):
    from data.plugins.astrbot_plugin_preserve_atbot.image_extraction import Candidate

    event = Event()
    plugin.cache.store(
        plugin.scope_of(event), Candidate("unused", "m1", "当前消息"), png_bytes
    )
    previous = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": image_module.VIEW_MARKER + "old.jpg']"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64,OWN"},
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,OTHER"},
                },
            ],
        }
    ]
    request = NS(
        contexts=previous,
        extra_user_content_parts=[],
        image_urls=["current.png"],
        prompt="看看刚才那张",
    )
    await plugin.prepare_request(event, request)
    assert request.image_urls == ["current.png"]
    assert request.prompt == "看看刚才那张"
    # 之前收录的图片不再作为“最近图片”附到不带图的新消息上
    assert request.extra_user_content_parts == []
    assert "OWN" not in str(request.contexts) and "OTHER" in str(request.contexts)
    assert "OWN" in str(previous)  # No in-place mutation of shared history.


async def test_agent_done_drops_only_owned_visuals(plugin, image_module):
    models = image_module.test_models

    def image(label):
        if hasattr(models, "ImageURLPart"):
            return models.ImageURLPart(
                image_url=models.ImageURLPart.ImageURL(url=label)
            )
        return NS(type="image_url", image_url=NS(url=label))

    parts = [
        models.TextPart(text="用户问题"),
        models.TextPart(text=image_module.INDEX_PREFIX + "index"),
        models.TextPart(text=image_module.VIEW_MARKER + "cached.jpg']"),
        image("OWN"),
        models.TextPart(text="[Image from tool 'other', path='x']"),
        image("OTHER"),
    ]
    if hasattr(models, "Message"):
        message = models.Message(role="user", content=parts)
    else:
        message = NS(role="user", content=parts)
    await plugin.drop_previews(Event(), NS(messages=[message]))
    urls = [part.image_url.url for part in message.content if part.type == "image_url"]
    assert urls == ["OTHER"]
    assert not any(
        part.type == "text" and part.text.startswith(image_module.INDEX_PREFIX)
        for part in message.content
    )


async def test_download_failure_is_visible_without_leaking_signed_url(
    plugin, image_module, monkeypatch, caplog
):
    async def failed(*args, **kwargs):
        raise ValueError("https://gchat.qpic.cn/a?secret=value")

    monkeypatch.setattr(image_module, "read_source", failed)
    event = Event(raw={"content": "https://gchat.qpic.cn/a?secret=value"})
    request = NS(contexts=[], extra_user_content_parts=[], image_urls=[])
    await plugin.prepare_request(event, request)
    note = next(
        part
        for part in request.extra_user_content_parts
        if part.text.startswith(image_module.MESSAGE_PREFIX)
    )
    payload = json.loads(note.text.removeprefix(image_module.MESSAGE_PREFIX))
    assert payload["缓存失败数"] == 1 and payload["状态"] == "缓存失败"
    assert "secret=value" not in caplog.text and "secret=value" not in note.text


async def test_animated_preview_is_explicit(plugin, image_module, tmp_path):
    from data.plugins.astrbot_plugin_preserve_atbot.image_extraction import Candidate

    output = io.BytesIO()
    first = Image.new("RGB", (20, 20), "red")
    second = Image.new("RGB", (20, 20), "blue")
    third = Image.new("RGB", (20, 20), "green")
    first.save(output, format="GIF", save_all=True, append_images=[second, third])
    event = Event()
    image_id = plugin.cache.store(
        plugin.scope_of(event), Candidate("unused", "m1", "当前消息"), output.getvalue()
    )
    listed = json.loads(await plugin.list_images(event))["images"]
    assert listed[0]["animated"] is True

    result = await plugin.view_images(event, [image_id])
    assert not result.isError
    info = json.loads(result.content[0].text)
    assert info["animated"] is True
    assert info["total_frames"] == 3 and info["sampled_frames"] == 3
    assert "网格预览" in info["preview"]

    first_only = await plugin.view_images(event, [image_id], frame_count=1)
    assert not first_only.isError
    assert "首帧" in first_only.content[0].text

    assert (await plugin.view_images(event, [image_id], frame_count=True)).isError
    assert (await plugin.view_images(event, [image_id], frame_count="bad")).isError

    disabled = make_service(
        image_module,
        tmp_path / "disabled_sheet",
        {"animated_contact_sheet": False},
    )
    await disabled.initialize()
    try:
        disabled_id = disabled.cache.store(
            disabled.scope_of(event),
            Candidate("unused", "m1", "当前消息"),
            output.getvalue(),
        )
        fallback = await disabled.view_images(event, [disabled_id])
        assert not fallback.isError and "首帧" in fallback.content[0].text
    finally:
        await disabled.terminate()


async def test_webhook_forward_is_cached(plugin, image_module, png_bytes, monkeypatch):
    async def download(*args, **kwargs):
        return png_bytes

    monkeypatch.setattr(image_module, "read_source", download)
    event = Event(
        raw={"msg_elements": [{"content": "https://gchat.qpic.cn/a"}]},
        platform="qq_official_webhook",
    )
    await plugin.capture(event)
    assert len(event.get_extra(image_module.EVENT_KEY)["images"]) == 1
    assert image_module.has_image_candidate(event)
    assert not image_module.has_image_candidate(Event(platform="telegram"))


def test_capture_filter_leaves_plain_chat_asleep(image_module):
    has_image = image_module.has_image_candidate
    assert not has_image(Event([NS(type="Plain", text="hi")]))
    assert has_image(Event([NS(type="Image", file="a.png")]))
    assert has_image(Event([NS(type="Reply", chain=[NS(type="Image", file="a.png")])]))


async def test_capture_fault_does_not_escape_to_pipeline(
    plugin, image_module, monkeypatch
):
    def malformed(*args, **kwargs):
        raise ValueError("payload with secrets")

    monkeypatch.setattr(image_module, "collect_images", malformed)
    event = Event()
    await plugin.capture(event)
    assert event.get_extra(image_module.EVENT_KEY) == {"images": [], "failed": 1}


async def test_busy_groups_have_bounded_pending_downloads(
    plugin, image_module, monkeypatch
):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def download(*args, **kwargs):
        entered.set()
        await release.wait()
        raise ValueError("test failure")

    monkeypatch.setattr(image_module, "read_source", download)
    raw = {"content": " ".join(f"https://gchat.qpic.cn/{i}" for i in range(20))}
    events = [Event(raw=raw, message_id=str(i)) for i in range(5)]
    tasks = [asyncio.create_task(plugin.capture(event)) for event in events]
    await entered.wait()
    assert len(plugin.download_tasks) == 64
    release.set()
    await asyncio.gather(*tasks)
    assert not plugin.download_tasks
    assert (
        sum(event.get_extra(image_module.EVENT_KEY)["failed"] for event in events)
        == 100
    )


async def test_shutdown_drains_worker_before_closing_database(
    image_module, monkeypatch, tmp_path
):
    plugin = make_service(image_module, tmp_path)
    await plugin.initialize()
    started = threading.Event()
    release = threading.Event()
    completed = threading.Event()
    close = plugin.cache.close

    def work():
        started.set()
        release.wait(5)
        completed.set()

    def checked_close():
        assert completed.is_set()
        close()

    monkeypatch.setattr(plugin.cache, "close", checked_close)
    task = asyncio.create_task(plugin._run_io(work))
    await asyncio.to_thread(started.wait, 5)
    task.cancel()
    terminating = asyncio.create_task(plugin.terminate())
    await asyncio.sleep(0)
    assert not terminating.done()
    release.set()
    await asyncio.gather(task, return_exceptions=True)
    await terminating
    assert not plugin.io_tasks


async def test_native_images_are_not_viewed_again(
    plugin, image_module, png_bytes, tmp_path
):
    path = tmp_path / "image.png"
    path.write_bytes(png_bytes)
    event = Event([NS(type="Image", file=str(path))])
    request = NS(contexts=[], extra_user_content_parts=[], image_urls=[str(path)])
    await plugin.prepare_request(event, request)
    note = json.loads(
        request.extra_user_content_parts[0].text.removeprefix(
            image_module.MESSAGE_PREFIX
        )
    )
    assert note["状态"] == "随附"
    assert note["图片"][0]["随附序号"] == 1
    later = NS(contexts=[], extra_user_content_parts=[], image_urls=[])
    await plugin.prepare_request(Event(message_id="m2"), later)
    assert later.extra_user_content_parts == []


async def test_view_refuses_text_only_model(plugin, png_bytes):
    from data.plugins.astrbot_plugin_preserve_atbot.image_extraction import Candidate

    event = Event()
    image_id = plugin.cache.store(
        plugin.scope_of(event), Candidate("unused", "m1", "当前消息"), png_bytes
    )
    plugin.context = Context(["text"])
    result = await plugin.view_images(event, [image_id])
    assert result.isError and "未启用图片输入" in result.content[0].text
    plugin.context = Context(["text", "image"])
    assert not (await plugin.view_images(event, image_id)).isError
    assert not (await plugin.view_images(event, json.dumps([image_id]))).isError


async def test_isolated_group_sessions_share_images(plugin, png_bytes):
    from data.plugins.astrbot_plugin_preserve_atbot.image_extraction import Candidate

    alice = Event(scope="qq_official:GroupMessage:u1_g1", group_id="g1")
    bob = Event(scope="qq_official:GroupMessage:u2_g1", group_id="g1")
    image_id = plugin.cache.store(
        plugin.scope_of(alice), Candidate("unused", "m1", "当前消息"), png_bytes
    )
    assert not (await plugin.view_images(bob, [image_id])).isError
    assert (await plugin.view_images(Event(group_id="g2"), [image_id])).isError


async def test_request_waits_for_earlier_downloads(
    plugin, image_module, png_bytes, monkeypatch
):
    release = asyncio.Event()

    async def download(*args, **kwargs):
        await release.wait()
        return png_bytes

    monkeypatch.setattr(image_module, "read_source", download)
    sent = Event(raw={"content": "https://gchat.qpic.cn/a"}, message_id="m1")
    capture = asyncio.create_task(plugin.capture(sent))
    while not plugin.download_tasks:
        await asyncio.sleep(0)
    request = NS(contexts=[], extra_user_content_parts=[], image_urls=[])
    asking = asyncio.create_task(
        plugin.prepare_request(Event(message_id="m2"), request)
    )
    await asyncio.sleep(0)
    assert not asking.done()
    release.set()
    await asyncio.gather(capture, asking)
    # 等待结束后再查询群聊记录，才能拿到刚收录图片的编号
    (image,) = sent.get_extra(image_module.EVENT_KEY)["images"]
    found = await plugin.message_images(plugin.scope_of(sent), ["m1"])
    assert found == {"m1": [image["id"]]}


BOT_QUOTE = NS(
    original_message_id="bot-msg",
    sender_id="bot",
    sender_name="云云",
    timestamp=90,
    is_bot=True,
)


def request_parts(request, module):
    """Return the message note; the old recent-image index must never appear."""
    note = None
    for part in request.extra_user_content_parts:
        assert not part.text.startswith(module.INDEX_PREFIX)
        if part.text.startswith(module.MESSAGE_PREFIX):
            note = json.loads(part.text.removeprefix(module.MESSAGE_PREFIX))
    return note


async def test_quoted_bot_images_are_attributed_to_the_bot(
    plugin, image_module, tmp_path, png_bytes
):
    path = tmp_path / "drawn.png"
    path.write_bytes(png_bytes)
    reply = NS(type="Reply", id="bot-msg", chain=[NS(type="Image", file=str(path))])
    event = Event(
        [reply, NS(type="Plain", text="这张图什么意思")],
        message_id="m2",
        quote=BOT_QUOTE,
    )
    request = NS(contexts=[], extra_user_content_parts=[], image_urls=[str(path)])
    await plugin.prepare_request(event, request)
    note = request_parts(request, image_module)
    assert note["引用对象"] == "自己"
    (image,) = note["图片"]
    assert image["自己"] is True and image["引用作者"] == "云云(bot)"
    assert image["随附序号"] == 1
    listed = json.loads(await plugin.list_images(event))["images"]
    assert listed[0]["sender_is_bot"] is True
    viewed = await plugin.view_images(event, [image["id"]])
    assert json.loads(viewed.content[0].text)["sender_is_bot"] is True
    # A user's own image keeps no bot flag, and quoting a user adds no note.
    user_reply = NS(type="Reply", id="u-msg", sender_id="u2", chain=[])
    other = NS(contexts=[], extra_user_content_parts=[], image_urls=[])
    await plugin.prepare_request(Event([user_reply], message_id="m3"), other)
    assert other.extra_user_content_parts == []


async def test_qq_official_quoted_bot_images_keep_stored_attribution(
    plugin, image_module, png_bytes, monkeypatch
):
    async def download(*args, **kwargs):
        return png_bytes

    monkeypatch.setattr(image_module, "read_source", download)

    def quote(url):
        return {
            "message_type": 103,
            "msg_elements": [
                {"attachments": [{"content_type": "image/png", "url": url}]}
            ],
        }

    event = Event(
        raw=quote("gchat.qpic.cn/b"),
        self_id="qq_official",
        group_id="g1",
        quote=BOT_QUOTE,
    )
    request = NS(contexts=[], extra_user_content_parts=[], image_urls=[])
    await plugin.prepare_request(event, request)
    note = request_parts(request, image_module)
    assert note["引用对象"] == "自己"
    (image,) = note["图片"]
    assert image["自己"] is True and "随附序号" not in image
    assert note["状态"] == "未附"
    # The flag is stored, so it survives a different self_id on later events.
    later = Event(self_id="1234", group_id="g1", message_id="m9")
    listed = json.loads(await plugin.list_images(later))["images"][0]
    assert listed["sender_is_bot"] and listed["message_id"] == "bot-msg"

    other = Event(raw=quote("gchat.qpic.cn/c"), group_id="g2", message_id="m2")
    request = NS(contexts=[], extra_user_content_parts=[], image_urls=[])
    await plugin.prepare_request(other, request)
    note = request_parts(request, image_module)
    assert "引用对象" not in note
    assert "自己" not in note["图片"][0]


async def test_quote_images_follow_request_order_and_quoted_author(
    plugin, image_module, tmp_path
):
    # After PreProcess the chain holds local files, the QQ adapter puts the quote
    # first, and the quoted raw element carries no ID.
    paths = {}
    for name, color in (("quoted", "blue"), ("own", "red")):
        paths[name] = str(tmp_path / f"{name}.png")
        Image.new("RGB", (8, 8), color).save(paths[name])
    chain = [
        NS(type="Reply", id="q1", chain=[NS(type="Image", file=paths["quoted"])]),
        NS(type="Plain", text="这两张谁发的"),
        NS(type="Image", file=paths["own"]),
    ]
    raw = {
        "id": "m1",
        "message_type": 103,
        "attachments": [{"content_type": "image/png", "url": "gchat.qpic.cn/own"}],
        "msg_elements": [
            {"attachments": [{"content_type": "image/png", "url": "gchat.qpic.cn/q"}]}
        ],
    }
    author = NS(
        original_message_id="orig-q",
        sender_id="u2",
        sender_name="李四",
        timestamp=50,
        is_bot=False,
    )
    event = Event(chain, raw, quote=author)
    # AstrBot attaches the message's own images before quoted ones.
    request = NS(
        contexts=[],
        extra_user_content_parts=[],
        image_urls=[paths["own"], paths["quoted"]],
    )
    await plugin.prepare_request(event, request)
    note = request_parts(request, image_module)
    own, quoted = note["图片"]
    assert (own["随附序号"], own["作者"]) == (1, "张三(u1)")
    assert (quoted["随附序号"], quoted["引用作者"]) == (2, "李四(u2)")
    listed = json.loads(await plugin.list_images(event, message_id="orig-q"))
    assert [row["id"] for row in listed["images"]] == [quoted["id"]]

    # One image AstrBot could not attach shifts the rest, so no position is given.
    misaligned = NS(contexts=[], extra_user_content_parts=[], image_urls=[paths["own"]])
    await plugin.prepare_request(event, misaligned)
    note = request_parts(misaligned, image_module)
    assert note["状态"] == "附图错位"
    assert all("随附序号" not in image for image in note["图片"])


async def test_recent_images_follow_arrival_not_download_speed(
    plugin, image_module, monkeypatch
):
    release = asyncio.Event()

    async def download(session, ref, **kwargs):
        if ref.endswith("slow"):
            await release.wait()
        output = io.BytesIO()
        Image.new("RGB", (8, 8), (len(ref), 0, 0)).save(output, format="PNG")
        return output.getvalue()

    monkeypatch.setattr(image_module, "read_source", download)
    first = Event(
        raw={"content": "https://gchat.qpic.cn/slow https://gchat.qpic.cn/b"},
        message_id="m1",
    )
    capture = asyncio.create_task(plugin.capture(first))
    while len(plugin.download_tasks) < 2:
        await asyncio.sleep(0)
    second = Event(raw={"content": "https://gchat.qpic.cn/c"}, message_id="m2")
    await plugin.capture(second)
    release.set()
    await capture

    def ids(event):
        return [
            image["id"] for image in event.get_extra(image_module.EVENT_KEY)["images"]
        ]

    page = json.loads(await plugin.list_images(second, limit=2))
    rest = json.loads(await plugin.list_images(second, before=page["next_before"]))
    assert [row["id"] for row in page["images"] + rest["images"]] == ids(second) + ids(
        first
    )
    # 本条只说明自己的图片，较早消息的图片不再附带
    request = NS(contexts=[], extra_user_content_parts=[], image_urls=[])
    await plugin.prepare_request(second, request)
    note = request_parts(request, image_module)
    assert [image["id"] for image in note["图片"]] == ids(second)
    assert not any(i in request.extra_user_content_parts[0].text for i in ids(first))


def test_compact_note_keeps_unknown_quote_author_and_failure_status(image_module):
    images = [
        {
            "id": "img_quoted",
            "origin": "引用",
            "sender_id": "",
            "sender_name": "",
            "附图序号": 2,
        }
    ]
    note = json.loads(
        image_module.message_note(images, 2, 1, failed=1).removeprefix(
            image_module.MESSAGE_PREFIX
        )
    )
    assert note == {
        "状态": "附图错位",
        "图片": [{"id": "img_quoted", "引用作者": "未知"}],
        "缓存失败数": 1,
    }
    assert images[0]["附图序号"] == 2
    failed = json.loads(
        image_module.message_note([], 0, 0, failed=2, quotes_bot=True).removeprefix(
            image_module.MESSAGE_PREFIX
        )
    )
    assert failed == {
        "状态": "缓存失败",
        "图片": [],
        "缓存失败数": 2,
        "引用对象": "自己",
    }


def test_compact_note_omits_repeated_rules_without_losing_identity(image_module):
    image = {
        "id": "img_41fb3ddc0bf04cb5",
        "origin": "当前消息",
        "sender_id": "2936169201",
        "sender_name": "饰乐",
        "sent_at": "12-07 00:54",
    }
    text = image_module.message_note([image], 0, 0)
    note = json.loads(text.removeprefix(image_module.MESSAGE_PREFIX))
    assert note["图片"] == [
        {"id": image["id"], "作者": "饰乐(2936169201)", "时间": "12-07 00:54"}
    ]
    assert note["状态"] == "未附"
    assert image_module.IMAGE_RULES not in text
    assert len(text) < 140


async def test_image_rules_are_once_per_request_even_without_current_images(
    plugin, image_module
):
    event = Event(message_id="m-new")
    historical_note = image_module.message_note(
        [{"id": "img_old", "origin": "引用", "sender_id": "u2", "sender_name": "李四"}],
        0,
        0,
    )
    contexts = [{"role": "user", "content": historical_note} for _ in range(3)]
    request = NS(contexts=contexts, extra_user_content_parts=[], image_urls=[])
    await plugin.prepare_request(event, request)
    await plugin.prepare_request(event, request)
    rules = [
        part
        for part in request.extra_user_content_parts
        if part.text == image_module.IMAGE_RULES
    ]
    assert len(rules) == 1 and rules[0]._no_save is True
    assert len(request.contexts) == 3
    plain = NS(contexts=[], extra_user_content_parts=[], image_urls=[])
    await plugin.prepare_request(Event(message_id="plain"), plain)
    assert plain.extra_user_content_parts == []


async def test_list_search_followup_caption_and_unmatched_query(
    plugin, tmp_path, png_bytes
):
    img_path = tmp_path / "shot.png"
    img_path.write_bytes(png_bytes)
    await plugin.capture(Event([NS(type="Image", file=str(img_path))], message_id="m1"))
    # Slash commands and replies must not overwrite or attach as follow-up captions.
    await plugin.capture(Event([NS(type="Plain", text="/help")], message_id="m_cmd"))
    await plugin.capture(
        Event(
            [NS(type="Reply", id="other"), NS(type="Plain", text="回复别人")],
            message_id="m_reply",
        )
    )
    await plugin.capture(
        Event([NS(type="Plain", text="这是数据库连接报错")], message_id="m2")
    )

    matched = json.loads(
        await plugin.list_images(Event(), query="连接报错", sender="张三")
    )
    assert len(matched["images"]) == 1
    assert matched["images"][0]["caption"] == "这是数据库连接报错"
    assert matched["next_before"] is None

    missed = json.loads(await plugin.list_images(Event(), query="不存在的词"))
    assert missed["images"] == []
    assert "没有找到匹配" in missed["note"]


async def test_list_preview_grid_and_agent_done_cleanup(plugin, image_module, tmp_path):
    red = tmp_path / "red.png"
    blue = tmp_path / "blue.png"
    Image.new("RGB", (40, 30), "red").save(red)
    Image.new("RGB", (40, 30), "blue").save(blue)
    await plugin.capture(Event([NS(type="Image", file=str(red))], message_id="m1"))
    await plugin.capture(Event([NS(type="Image", file=str(blue))], message_id="m2"))

    result = await plugin.list_images(Event(), preview=True)
    assert isinstance(result.content[1], ImageContent)
    assert result.content[1].mimeType == "image/jpeg"
    payload = json.loads(result.content[0].text)
    assert payload["preview_grid"] == "2x1"
    assert [row["slot"] for row in payload["images"]] == ["#1", "#2"]

    # Text-only model gracefully falls back to JSON text list without image error.
    plugin.context = Context(["text"])
    text_only = json.loads(await plugin.list_images(Event(), preview=True))
    assert "未启用图片输入" in text_only["preview_note"]

    # on_agent_done strips list preview contact sheets while preserving other tools' images.
    models = image_module.test_models

    def image(label):
        if hasattr(models, "ImageURLPart"):
            return models.ImageURLPart(
                image_url=models.ImageURLPart.ImageURL(url=label)
            )
        return NS(type="image_url", image_url=NS(url=label))

    parts = [
        models.TextPart(text=image_module.LIST_PREVIEW_MARKER + "grid.jpg']"),
        image("GRID"),
        models.TextPart(text="[Image from tool 'other', path='keep.png']"),
        image("OTHER"),
    ]
    message = (
        models.Message(role="user", content=parts)
        if hasattr(models, "Message")
        else NS(role="user", content=parts)
    )
    await plugin.drop_previews(Event(), NS(messages=[message]))
    urls = [part.image_url.url for part in message.content if part.type == "image_url"]
    assert urls == ["OTHER"]
    assert any(
        "缩略图目录已移出历史" in part.text
        for part in message.content
        if part.type == "text"
    )
