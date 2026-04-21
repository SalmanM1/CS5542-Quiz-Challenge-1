"""Data-to-prompt mapping for the E-Commerce Product Image Generation pipeline.

Each product metadata record is converted into two prompt variants so we can
benchmark them against each other:

  1. NAIVE      - just the product title (mimics a "title-only" catalog prompt).
  2. STRUCTURED - subject + attributes + view + a short, dense block of
     product-photography style tags. Paired with a negative prompt that
     suppresses the most common e-commerce failure modes
     (watermarks, text, hands, cluttered backgrounds, multiple items).

The structured template is deliberately *short* so the full prompt stays under
CLIP's 77-token window, keeping the CLIPScore alignment metric fair across
both strategies. (The Pet Health sister project hit the 77-token ceiling with
longer tags, which we wanted to avoid here.)

The structured prompt + negative prompt together satisfy the assignment's
"control mechanism" requirement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


SUBJECT_TEMPLATE = "a {color} {title}"
ATTR_TEMPLATE = "{attributes}, {material}"
STYLE_TEMPLATE = (
    "product photography, white seamless background, studio softbox lighting, "
    "{view}, sharp focus, clean shadows, catalog shot"
)

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, text, watermark, logo, signature, "
    "extra objects, cluttered background, hands, people, mannequin, "
    "multiple products, cartoon, painting, illustration, jpeg artifacts"
)


@dataclass
class PromptPair:
    """A full prompt + matching negative prompt."""

    prompt: str
    negative_prompt: str
    strategy: str


def build_naive_prompt(product: Dict) -> PromptPair:
    """Return a title-only prompt.

    This mimics the "just paste the product title" baseline many real-world
    catalog tools fall into. No color, no material, no view, no style, no
    negative prompt.
    """

    prompt = f"a {product['title']}"
    return PromptPair(prompt=prompt, negative_prompt="", strategy="naive")


def build_structured_prompt(product: Dict) -> PromptPair:
    """Compose a structured prompt from the product metadata record.

    Structure (in order, comma-separated):
      1. Subject    : color + title
      2. Attributes : key attributes + material
      3. Style      : product-photography style + view + lighting

    The paired negative prompt suppresses watermarks, text, hands,
    cluttered backgrounds, and "more than one product" -- the common
    ways a naive prompt ruins an otherwise good product photo.
    """

    subject = SUBJECT_TEMPLATE.format(
        color=product["color"], title=product["title"]
    )
    attrs = ATTR_TEMPLATE.format(
        attributes=product["attributes"], material=product["material"]
    )
    style = STYLE_TEMPLATE.format(view=product["view"])
    prompt = f"{subject}, {attrs}, {style}"
    return PromptPair(
        prompt=prompt,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
        strategy="structured",
    )


def build_prompts(product: Dict) -> Dict[str, PromptPair]:
    """Return both prompt variants for a product."""

    return {
        "naive": build_naive_prompt(product),
        "structured": build_structured_prompt(product),
    }
