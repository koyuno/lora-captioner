"""The engine: guides, captioning, saved settings, training configs."""

import pytest
import yaml

import captioner as cap
from conftest import GOOD, FakeClient


def test_built_in_guides_and_their_leave_out_words():
    assert cap.builtin_guides() == ["flux2", "natural", "tags"]  # guides/README.md isn't a guide
    flux2 = cap.leave_out_terms(cap.load_guide("flux2"))
    assert {"painterly", "low poly", "brushstrokes", "stylized", "detailed"} <= set(flux2)
    assert not any("guesses" in term for term in flux2)  # bullets without a colon aren't word lists
    tags = cap.leave_out_terms(cap.load_guide("tags"))
    assert {"masterpiece", "low poly", "depth of field"} <= set(tags)
    assert "art style" not in tags  # only the words after the last colon
    assert cap.leave_out_terms(cap.load_guide("natural"))


def test_leave_out_lists_without_a_label_but_not_sentences():
    guide = ("## Leave out\n\n- watercolor, oil painting, 3D render, dreamy\n"
             "- Guesses about names, places or story.\n- Words like epic\n\n## Examples\n\nA dog.")
    assert cap.leave_out_terms(guide) == ["watercolor", "oil painting", "3d render", "dreamy"]
    assert "places or story" not in cap.leave_out_terms(cap.load_guide("natural"))


def test_find_terms_matches_spaces_and_hyphens_but_not_parts_of_words():
    terms = ["low poly", "3d render", "stylized"]
    assert cap.find_terms("A low-poly helmet next to a 3D render", terms) == ["low poly", "3d render"]
    assert cap.find_terms("An unstylized drawing", terms) == []


def test_flag_captions(tmp_path):
    (tmp_path / "a.txt").write_text("[trigger], A painterly tower.")
    (tmp_path / "b.txt").write_text("[trigger], A tower.")
    assert cap.flag_captions(tmp_path, ["painterly"]) == {"a.txt": ["painterly"]}


def test_guides_by_name_or_path(tmp_path):
    own = tmp_path / "mine.md"
    own.write_text("# Mine\n\nDescribe the shoes.")
    assert cap.load_guide(str(own)).startswith("# Mine")
    assert cap.guide_title(cap.load_guide("flux2")) == "FLUX.2 style captions"
    with pytest.raises(cap.CaptionError, match="Built-in guides: flux2, natural, tags"):
        cap.load_guide("flx2")


def test_presets_round_trip_keeps_awkward_values(tmp_path):
    settings = cap.Settings(
        folder='C:\\Users\\me\\My "best" set', base_model="anime", learns="character", guide="my-guides/ü.md",
        instruction='Say "hi"\nthen stop', model="qwen3.8:27b", trigger="",
    )
    cap.save_presets("my set", {"my set": settings, "plain": cap.Settings(folder="/x")})
    last, presets = cap.load_presets()
    assert last == "my set" and presets["my set"] == settings and presets["plain"].folder == "/x"


def test_presets_edge_cases(tmp_path):
    assert cap.load_presets() == ("", {})
    cap.PRESETS_FILE.write_text('last = "gone"\n[presets.a]\nfolder = "/a"\nunknown = "ignored"\n')
    assert cap.load_presets() == ("a", {"a": cap.Settings(folder="/a")})
    cap.PRESETS_FILE.write_text("this is = = not toml")
    with pytest.raises(cap.CaptionError, match="delete the file to start over"):
        cap.load_presets()


def test_settings_instructions_combine_lora_type_and_own_text():
    settings = cap.Settings(learns="character", instruction="Mention the time of day.")
    assert settings.instructions().startswith("Don't describe the character's face")
    assert settings.instructions().endswith("Mention the time of day.")
    assert cap.Settings().instructions() == ""


def test_output_folder_and_trigger():
    assert cap.output_dir_for(cap.Path("/data/odysseus")) == cap.Path("/data/odysseus_captioned")
    assert cap.trigger_prefix("tsk, ") == "tsk, " and cap.trigger_prefix("") == ""
    assert cap.suggest_trigger("odysseus") == "0dy55eus"
    assert cap.suggest_trigger("My Style!") == "mystyl3"
    assert cap.suggest_trigger("rhythm") == "rhythm_x"


def test_context_window_only_grows_for_long_guides():
    assert cap.context_options(cap.build_system_prompt(cap.load_guide("flux2"))) == {}
    long_prompt = "rule " * 20000
    assert cap.context_options(long_prompt)["num_ctx"] >= len(long_prompt) // 3


def test_caption_folder(images):
    client = FakeClient(caption=lambda n, messages: "A painterly tower." if n == 1 else GOOD)
    out = cap.output_dir_for(images)
    result = cap.caption_folder(client, images, out, model="qwen2.5vl:7b", guide=cap.load_guide("flux2"),
                                instruction="Mention the sky.", progress=False)
    assert (result.captioned, result.skipped, result.failed) == (3, 0, [])
    assert sorted(p.name for p in out.iterdir()) == ["a.png", "a.txt", "b.jpg", "b.txt", "c.txt", "c.webp"]
    assert (out / "b.txt").read_text() == f"[trigger], {GOOD}"
    assert result.flagged == {"a.txt": ["painterly"]}
    system = client.calls[0].messages[0]["content"]
    assert "<guide>" in system and "<extra_instructions>\nMention the sky.\n</extra_instructions>" in system
    again = cap.caption_folder(client, images, out, model="m", guide="g", progress=False)
    assert (again.captioned, again.skipped) == (0, 3)
    only = cap.caption_folder(client, images, out, model="m", guide="g", overwrite=True, only={"b.jpg"}, progress=False)
    assert only.captioned == 1


def test_caption_folder_keeps_going_after_a_failure(images):
    client = FakeClient(caption=lambda n, m: RuntimeError("boom") if n == 1 else GOOD)
    result = cap.caption_folder(client, images, images.parent / "out", model="m", guide="g", progress=False)
    assert result.failed == [("a.png", "boom")] and result.captioned == 2


def test_check_model_explains_what_to_do():
    client = FakeClient()
    assert cap.check_model(client, "qwen3.8:27b") is True
    assert cap.check_model(client, "qwen2.5vl:7b") is False
    with pytest.raises(cap.CaptionError, match="ollama pull nope"):
        cap.check_model(client, "nope")
    with pytest.raises(cap.CaptionError, match="can't read images"):
        cap.check_model(client, "qwen:latest")
    with pytest.raises(cap.CaptionError, match="Can't reach Ollama"):
        cap.check_model(FakeClient(up=False), "qwen2.5vl:7b")


def test_vision_models_biggest_first():
    assert [name for name, _ in cap.vision_models(FakeClient())] == ["qwen3.8:27b", "qwen2.5vl:7b"]


def test_convert_guideline():
    guide = "# Lumen\n\nShort captions.\n\n## Write\n\n- Subject first.\n\n## Leave out\n\n- Style: anime\n\n## Examples\n\nA dog."
    client = FakeClient(converted=f"```markdown\n{guide}\n```")
    html_page = "<html><body><p>Captions: subject first.</p><script>x()</script></body></html>"
    assert cap.convert_guideline(client, "m", html_page) == guide + "\n"
    sent = client.calls[0].messages[1]["content"]
    assert "subject first" in sent and "<script>" not in sent and "x()" not in sent
    with pytest.raises(cap.CaptionError):
        cap.convert_guideline(FakeClient(converted="Sure! Here are some tips."), "m", "text")


def test_save_my_guide():
    path = cap.save_my_guide("Lumen XL Guide!", "# Lumen")
    assert path == cap.MY_GUIDES_DIR / "lumen-xl-guide.md" and path.read_text() == "# Lumen"
    assert cap.my_guides() == [path]


def test_ai_toolkit_config(tmp_path):
    out = tmp_path / 'my "set"\\captioned'
    out.mkdir()
    for i in range(8):
        (out / f"{i}.txt").write_text(f"[trigger], Wide Shot of tower {i}. It is tall.")
    path = cap.make_ai_toolkit_config(out, "odysseus", "0dy55eus", "[trigger], ")
    assert path == tmp_path / "odysseus_ai-toolkit.yaml"
    config = yaml.safe_load(path.read_text())
    process = config["config"]["process"][0]
    assert config["config"]["name"] == "odysseus_lora_v1" and config["meta"]["name"] == "[name]"
    assert process["trigger_word"] == "0dy55eus"
    assert process["datasets"][0]["folder_path"] == str(out)
    prompts = [s["prompt"] for s in process["sample"]["samples"]]
    assert len(prompts) == 6 and all(p.startswith("0dy55eus, Wide Shot of tower") and p.endswith(".") for p in prompts)
    assert process["training_folder"] == "/path/to/ai-toolkit/output"
