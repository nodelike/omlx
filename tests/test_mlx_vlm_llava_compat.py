# SPDX-License-Identifier: Apache-2.0

import json

import mlx.core as mx
import pytest
from mlx_vlm.models.llava.processing_llava import LlavaProcessor
from mlx_vlm.utils import prepare_inputs
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    CLIPImageProcessor,
    PreTrainedTokenizerFast,
    SiglipImageProcessor,
)
from transformers.processing_utils import ImagesKwargs, ProcessingKwargs, TextKwargs

from omlx.patches import mlx_vlm_llava_compat as compat
from omlx.utils import model_loading


def _unpatched_llava_call():
    call = LlavaProcessor.__call__
    while getattr(call, "_omlx_llava_compat", False) and hasattr(call, "__wrapped__"):
        call = call.__wrapped__
    return call


@pytest.fixture
def patched_llava(monkeypatch):
    monkeypatch.setattr(LlavaProcessor, "__call__", _unpatched_llava_call())
    compat.apply_mlx_vlm_llava_compat_patch()


def _make_tokenizer(
    *,
    padding_side: str = "right",
    tokenizer_cls=PreTrainedTokenizerFast,
) -> PreTrainedTokenizerFast:
    vocab = {
        "<unk>": 0,
        "<pad>": 1,
        "<image>": 2,
        "Describe": 3,
        "this": 4,
        "image": 5,
    }
    raw = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw.pre_tokenizer = Whitespace()
    tokenizer = tokenizer_cls(
        tokenizer_object=raw,
        unk_token="<unk>",
        pad_token="<pad>",
        padding_side=padding_side,
    )
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    return tokenizer


def _make_processor(
    image_processor_cls,
    *,
    patch_size: int = 14,
    vision_feature_select_strategy: str = "default",
    num_additional_image_tokens: int = 0,
    padding_side: str = "right",
) -> LlavaProcessor:
    return LlavaProcessor(
        image_processor=image_processor_cls(),
        tokenizer=_make_tokenizer(padding_side=padding_side),
        patch_size=patch_size,
        vision_feature_select_strategy=vision_feature_select_strategy,
        num_additional_image_tokens=num_additional_image_tokens,
    )


@pytest.mark.parametrize(
    ("image_processor_cls", "strategy", "expected_image_tokens"),
    [
        (CLIPImageProcessor, "default", 255),
        (SiglipImageProcessor, "full", 256),
    ],
)
def test_llava_prepare_inputs_splits_padding_from_image_kwargs(
    tmp_path,
    monkeypatch,
    image_processor_cls,
    strategy,
    expected_image_tokens,
):
    monkeypatch.setattr(LlavaProcessor, "__call__", _unpatched_llava_call())
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llava"}))
    model_loading.maybe_apply_pre_load_patches(str(tmp_path), for_vlm=True)

    processor = _make_processor(
        image_processor_cls,
        patch_size=14,
        vision_feature_select_strategy=strategy,
    )
    image = Image.new("RGB", (32, 32), color=(128, 64, 32))

    inputs = prepare_inputs(
        processor,
        images=[image],
        prompts=["<image> Describe this"],
    )

    assert isinstance(inputs["pixel_values"], mx.array)
    assert inputs["pixel_values"].shape == (1, 3, 224, 224)
    expected_ids = [2] * expected_image_tokens + [3, 4]
    assert inputs["input_ids"].tolist() == [expected_ids]
    assert inputs["attention_mask"].tolist() == [[1] * len(expected_ids)]


def test_llava_processor_preserves_batch_padding_for_tokenizer(patched_llava):
    processor = _make_processor(
        SiglipImageProcessor,
        patch_size=14,
        vision_feature_select_strategy="full",
        padding_side="left",
    )
    images = [
        Image.new("RGB", (32, 32), color=(10, 20, 30)),
        Image.new("RGB", (48, 32), color=(40, 50, 60)),
    ]

    inputs = processor(
        images=images,
        text=["<image> Describe", "<image> Describe this image"],
        padding=True,
        return_tensors="mlx",
    )

    assert isinstance(inputs["input_ids"], mx.array)
    assert isinstance(inputs["attention_mask"], mx.array)
    assert inputs["pixel_values"].shape == (2, 3, 224, 224)
    assert inputs["input_ids"].tolist() == [
        [1, 1] + [2] * 256 + [3],
        [2] * 256 + [3, 4, 5],
    ]
    assert inputs["attention_mask"].tolist() == [
        [0, 0] + [1] * 257,
        [1] * 259,
    ]


def test_llava_processor_routes_image_and_text_kwargs_separately(patched_llava):
    processor = _make_processor(
        CLIPImageProcessor,
        patch_size=14,
        vision_feature_select_strategy="full",
    )
    image = Image.new("RGB", (28, 28), color=(90, 80, 70))

    inputs = processor(
        images=[image],
        text=["<image> Describe this image"],
        do_resize=False,
        do_center_crop=False,
        padding=True,
        truncation=True,
        max_length=5,
        return_tensors="mlx",
    )

    assert inputs["pixel_values"].shape == (1, 3, 28, 28)
    assert inputs["input_ids"].tolist() == [[2, 2, 2, 2, 3]]
    assert inputs["attention_mask"].tolist() == [[1, 1, 1, 1, 1]]


def test_llava_processor_handles_single_modality_and_empty_inputs(patched_llava):
    processor = _make_processor(
        CLIPImageProcessor,
        patch_size=14,
        vision_feature_select_strategy="default",
    )
    image = Image.new("RGB", (32, 32), color=(12, 34, 56))

    text_only = processor(text="Describe this", padding=True, return_tensors="mlx")
    assert "pixel_values" not in text_only
    assert text_only["input_ids"].tolist() == [[3, 4]]

    image_only = processor(images=[image], padding=True, return_tensors="mlx")
    assert "input_ids" not in image_only
    assert image_only["pixel_values"].shape == (1, 3, 224, 224)

    empty_images = processor(
        images=[],
        text="<image> Describe this",
        padding=True,
        return_tensors="mlx",
    )
    assert empty_images["pixel_values"].shape == (0,)
    assert empty_images["input_ids"].tolist() == [[2, 3, 4]]
    assert empty_images["attention_mask"].tolist() == [[1, 1, 1]]

    with pytest.raises(ValueError, match="at least one"):
        processor()


def test_llava_processor_strips_processor_only_text_kwargs(patched_llava):
    class StrictTokenizer(PreTrainedTokenizerFast):
        def __call__(self, *args, **kwargs):
            forbidden = {
                "return_mm_token_type_ids",
                "return_text_replacement_offsets",
                "sanitize_control_tokens",
            }
            unexpected = forbidden.intersection(kwargs)
            if unexpected:
                raise TypeError(f"Unexpected tokenizer kwargs: {sorted(unexpected)}")
            return super().__call__(*args, **kwargs)

    processor = LlavaProcessor(
        image_processor=CLIPImageProcessor(),
        tokenizer=_make_tokenizer(tokenizer_cls=StrictTokenizer),
        patch_size=14,
        vision_feature_select_strategy="default",
    )
    image = Image.new("RGB", (32, 32), color=(12, 34, 56))

    inputs = processor(
        images=[image],
        text=["<image> Describe this"],
        padding=True,
        return_mm_token_type_ids=True,
        return_text_replacement_offsets=True,
        sanitize_control_tokens=True,
        return_tensors="mlx",
    )

    assert inputs["pixel_values"].shape == (1, 3, 224, 224)
    assert inputs["input_ids"].tolist() == [[2] * 255 + [3, 4]]
    assert inputs["attention_mask"].tolist() == [[1] * 257]


def test_llava_processor_preserves_subclass_valid_processor_kwargs(patched_llava):
    class CustomImagesKwargs(ImagesKwargs, total=False):
        zero_pixels: bool

    class CustomTextKwargs(TextKwargs, total=False):
        append_token_id: int

    class CustomLlavaKwargs(ProcessingKwargs, total=False):
        images_kwargs: CustomImagesKwargs
        text_kwargs: CustomTextKwargs
        _defaults = {}

    class CustomImageProcessor(CLIPImageProcessor):
        def __call__(self, images, *args, zero_pixels: bool = False, **kwargs):
            output = super().__call__(images, *args, **kwargs)
            if zero_pixels:
                output["pixel_values"] = [pv * 0 for pv in output["pixel_values"]]
            return output

    class CustomTokenizer(PreTrainedTokenizerFast):
        def __call__(self, *args, append_token_id: int | None = None, **kwargs):
            output = super().__call__(*args, **kwargs)
            if append_token_id is not None:
                output["input_ids"] = [
                    row + [append_token_id] for row in output["input_ids"]
                ]
                output["attention_mask"] = [
                    row + [1] for row in output["attention_mask"]
                ]
            return output

    class CustomLlavaProcessor(LlavaProcessor):
        valid_processor_kwargs = CustomLlavaKwargs

    processor = CustomLlavaProcessor(
        image_processor=CustomImageProcessor(),
        tokenizer=_make_tokenizer(tokenizer_cls=CustomTokenizer),
        patch_size=14,
        vision_feature_select_strategy="default",
    )
    image = Image.new("RGB", (32, 32), color=(128, 64, 32))

    inputs = processor(
        images=[image],
        text=["<image> Describe"],
        padding=True,
        zero_pixels=True,
        append_token_id=4,
        return_tensors="mlx",
    )

    assert inputs["pixel_values"].shape == (1, 3, 224, 224)
    assert mx.all(inputs["pixel_values"] == 0).item() is True
    assert inputs["input_ids"].tolist() == [[2] * 255 + [3, 4]]
    assert inputs["attention_mask"].tolist() == [[1] * 257]


def test_llava_compat_patch_is_idempotent_and_wired_for_vlm_only(tmp_path, monkeypatch):
    monkeypatch.setattr(LlavaProcessor, "__call__", _unpatched_llava_call())
    processor = _make_processor(
        CLIPImageProcessor,
        patch_size=14,
        vision_feature_select_strategy="default",
    )
    image = Image.new("RGB", (32, 32), color=(128, 64, 32))

    llava_dir = tmp_path / "llava"
    llava_dir.mkdir()
    (llava_dir / "config.json").write_text(json.dumps({"model_type": "llava"}))
    model_loading.maybe_apply_pre_load_patches(str(llava_dir), for_vlm=False)
    with pytest.raises(ValueError, match="unexpected keyword argument 'padding'"):
        prepare_inputs(processor, images=[image], prompts=["<image> Describe this"])

    qwen_dir = tmp_path / "qwen"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(json.dumps({"model_type": "qwen2_vl"}))
    model_loading.maybe_apply_pre_load_patches(str(qwen_dir), for_vlm=True)
    with pytest.raises(ValueError, match="unexpected keyword argument 'padding'"):
        prepare_inputs(processor, images=[image], prompts=["<image> Describe this"])

    model_loading.maybe_apply_pre_load_patches(str(llava_dir), for_vlm=True)
    patched_call = LlavaProcessor.__call__
    inputs = prepare_inputs(
        processor,
        images=[image],
        prompts=["<image> Describe this"],
    )
    assert inputs["pixel_values"].shape == (1, 3, 224, 224)
    assert inputs["input_ids"].tolist() == [[2] * 255 + [3, 4]]

    assert compat.apply_mlx_vlm_llava_compat_patch() is False
    model_loading.maybe_apply_pre_load_patches(str(llava_dir), for_vlm=True)
    assert LlavaProcessor.__call__ is patched_call
