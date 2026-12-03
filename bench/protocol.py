"""What a model must implement to be scored by the bench. Details and conventions: bench/README.md."""

from typing import Protocol

import torch


class ImaginationModel(Protocol):
    def generate(self, labels: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        """I1: one image per essence (class id) in `labels`; repeated labels must give different images."""

    def swap_class(
        self, images: torch.Tensor, labels: torch.Tensor, new_labels: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        """I2: redraw each real image as class `new_labels`, keeping its style."""

    def swap_style(
        self,
        images: torch.Tensor,
        labels: torch.Tensor,
        attribute: str,
        delta: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """I2 (morpho-mnist only): change Morpho-MNIST `attribute` ("thickness" px | "slant" rad) by `delta`, keep class."""
