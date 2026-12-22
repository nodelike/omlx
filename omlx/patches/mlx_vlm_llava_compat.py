# SPDX-License-Identifier: Apache-2.0
# Adapted from Blaizzy/mlx-vlm (`mlx_vlm/models/llava/processing_llava.py`),
# licensed under the MIT License (Copyright 2025 Prince Canuma).
"""Split image and text kwargs in mlx-vlm's LLaVA processor for transformers 5.x."""

from __future__ import annotations

from functools import wraps

from mlx_vlm.models.base import to_mlx
from mlx_vlm.models.llava.processing_llava import LlavaProcessor
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import get_image_size, to_numpy_array

_PROCESSOR_ONLY_TEXT_KWARGS = (
    "return_tensors",
    "return_mm_token_type_ids",
    "return_text_replacement_offsets",
    "sanitize_control_tokens",
)


def apply_mlx_vlm_llava_compat_patch() -> bool:
    """Route LLaVA processor kwargs by modality instead of forwarding all kwargs."""
    original = LlavaProcessor.__call__
    if getattr(original, "_omlx_llava_compat", False):
        return False

    @wraps(original)
    def _llava_processor_call(
        self,
        images=None,
        text=None,
        **kwargs,
    ) -> BatchFeature:
        if images is None and text is None:
            raise ValueError("You have to specify at least one of `images` or `text`.")

        # mlx-vlm forwards raw **kwargs to both sub-processors; transformers 5.x
        # validates image kwargs strictly against ImagesKwargs and rejects padding.
        kwargs.pop("return_tensors", None)
        merged_kwargs = self._merge_kwargs(
            self.valid_processor_kwargs,
            tokenizer_init_kwargs=getattr(self.tokenizer, "init_kwargs", None),
            **kwargs,
        )
        images_kwargs = merged_kwargs["images_kwargs"]
        text_kwargs = merged_kwargs["text_kwargs"]
        images_kwargs.pop("return_tensors", None)
        for key in _PROCESSOR_ONLY_TEXT_KWARGS:
            text_kwargs.pop(key, None)

        if images is not None:
            image_inputs = self.image_processor(images, **images_kwargs)
        else:
            image_inputs = {}

        if text is None:
            return BatchFeature(data=to_mlx(image_inputs))

        if isinstance(text, str):
            text = [text]
        elif not isinstance(text, list) or not all(isinstance(t, str) for t in text):
            raise TypeError(
                "Invalid input text. Please provide a string, or a list of strings"
            )

        prompt_strings = text
        pixel_values = image_inputs.get("pixel_values")
        if pixel_values is not None and len(pixel_values) > 0:
            height, width = get_image_size(to_numpy_array(pixel_values[0]))
            num_image_tokens = (height // self.patch_size) * (
                width // self.patch_size
            ) + self.num_additional_image_tokens
            if self.vision_feature_select_strategy == "default":
                num_image_tokens -= 1

            prompt_strings = [
                sample.replace(self.image_token, self.image_token * num_image_tokens)
                for sample in text
            ]

        text_inputs = self.tokenizer(prompt_strings, **text_kwargs, return_tensors=None)

        return BatchFeature(data=to_mlx({**text_inputs, **image_inputs}))

    _llava_processor_call._omlx_llava_compat = True
    LlavaProcessor.__call__ = _llava_processor_call
    return True
