# E-Commerce Product Diffusion - Evaluation Report

All images are **AI-generated product renders**. They are illustrative examples, not photographs of real inventory items.

## Aggregate metrics (averaged across products)

| strategy | prompt_alignment | consistency | diversity | visual_quality | n_products |
|---|---:|---:|---:|---:|---:|
| naive | 0.3184 | 0.8469 | 0.1531 | 0.2304 | 5 |
| structured | 0.3032 | 0.8793 | 0.1207 | 0.2448 | 5 |

## Per-product metrics

| product | strategy | prompt_alignment | consistency | diversity | visual_quality |
|---|---|---:|---:|---:|---:|
| P1 red and white low-top running sneaker (footwear / athletic) | naive | 0.2924 | 0.7953 | 0.2047 | 0.1992 |
| P1 red and white low-top running sneaker (footwear / athletic) | structured | 0.2868 | 0.8415 | 0.1585 | 0.2230 |
| P2 black leather crossbody handbag (accessories / bags) | naive | 0.3203 | 0.8830 | 0.1170 | 0.2237 |
| P2 black leather crossbody handbag (accessories / bags) | structured | 0.3080 | 0.9200 | 0.0800 | 0.2375 |
| P3 matte black ceramic coffee mug (home / kitchenware) | naive | 0.3362 | 0.8761 | 0.1239 | 0.2647 |
| P3 matte black ceramic coffee mug (home / kitchenware) | structured | 0.3171 | 0.9270 | 0.0730 | 0.2675 |
| P4 natural oak and brushed brass modern desk lamp (home / lighting) | naive | 0.3480 | 0.9036 | 0.0964 | 0.2390 |
| P4 natural oak and brushed brass modern desk lamp (home / lighting) | structured | 0.2965 | 0.9119 | 0.0881 | 0.2534 |
| P5 pearl white wireless earbuds with charging case (electronics / audio) | naive | 0.2953 | 0.7768 | 0.2232 | 0.2255 |
| P5 pearl white wireless earbuds with charging case (electronics / audio) | structured | 0.3077 | 0.7962 | 0.2038 | 0.2424 |

## Interpretation guide
- **prompt_alignment**: CLIP cosine similarity between each generated image and its text prompt. Higher is better (subject fidelity).
- **consistency**: mean pairwise CLIP similarity between samples of the same product/strategy. Higher means the controller produces stable product shots - directly measures the 'consistency for the same product' requirement.
- **diversity**: 1 - consistency. Needed so the catalog does not look mechanically identical; too high means the product identity drifts.
- **visual_quality**: CLIP similarity to a generic 'professional product photo, white background, studio lighting' reference prompt - a cheap no-reference quality proxy tuned for e-commerce aesthetics.
