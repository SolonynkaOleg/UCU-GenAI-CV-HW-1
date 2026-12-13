"""Fixed-seed, class-specific diversity diagnostics (not semantic quality scores)."""
import torch
from .fast_training import sample_generator, write_json
from .plotting import save_image_grid


def save_diversity_diagnostics(generator, output_dir, seed=2026, per_class=10):
    from pathlib import Path
    output_dir = Path(output_dir)
    labels = torch.arange(generator.num_classes).repeat_interleave(per_class) if generator.conditional else None
    count = generator.num_classes * per_class if labels is not None else 100
    images = sample_generator(generator, count, seed, labels)
    pixels = ((images + 1) / 2).flatten(1)
    result = {"seed": seed, "samples": count, "scale": "[0,1] pixels",
              "warning": "Pixel diversity is not class accuracy, perceptual quality, or proof of mode coverage."}
    if labels is not None:
        per_label = {str(i): float(torch.pdist(pixels[labels == i], p=1).mean() / pixels.shape[1])
                     for i in range(generator.num_classes)}
        result.update(within_class_pairwise_l1=per_label,
                      mean_within_class_l1=sum(per_label.values()) / len(per_label),
                      min_within_class_l1=min(per_label.values()))
    result["pairwise_l1"] = float(torch.pdist(pixels, p=1).mean() / pixels.shape[1])
    write_json(output_dir / "diversity_diagnostics.json", result)
    save_image_grid(images, output_dir / "fresh_samples.png", per_class,
                    "Fresh noise; one class per row" if labels is not None else "Fresh noise", labels)
    return result
