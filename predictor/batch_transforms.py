"""Apply the image shuffle and tensor augmentations to a whole batch."""

import torch
import torch.nn.functional as F

if __package__:
    from .image_shuffler import SEED, PIL_Shuffler
else:
    from image_shuffler import SEED, PIL_Shuffler


class BatchImageTransforms:
    def __init__(
        self,
        grid_size: int,
        device: str | torch.device,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        seed: int = SEED,
        increment_seed: bool = False,
        second_pass_grid_size: int = 1,
    ):
        if not isinstance(second_pass_grid_size, int) or second_pass_grid_size <= 0:
            raise ValueError("second_pass_grid_size must be a positive integer.")
        self.grid_size = grid_size
        self.second_pass_grid_size = second_pass_grid_size
        self.device = torch.device(device)
        self.shuffler = PIL_Shuffler(
            grid_size,
            seed=seed,
            increment_seed=increment_seed,
        )
        self.second_pass_shuffler = (
            PIL_Shuffler(
                second_pass_grid_size,
                seed=seed + 1,
                increment_seed=increment_seed,
            )
            if second_pass_grid_size > 1
            else None
        )
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.mean = torch.tensor(mean, device=self.device)[None, :, None, None]
        self.std = torch.tensor(std, device=self.device)[None, :, None, None]

    @staticmethod
    def _tile_overlap_mask(
        pixel_mask: torch.Tensor,
        grid_size: int,
    ) -> torch.Tensor:
        height, width = pixel_mask.shape[-2:]
        if height % grid_size or width % grid_size:
            raise ValueError(
                f"Image dimensions must be divisible by grid size {grid_size}."
            )
        tile_height = height // grid_size
        tile_width = width // grid_size
        return (
            F.max_pool2d(
                pixel_mask,
                kernel_size=(tile_height, tile_width),
                stride=(tile_height, tile_width),
            )
            .flatten(1)
            .bool()
        )

    def _augment(
        self,
        images: torch.Tensor,
        protected_pixel_masks: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch = images.shape[0]
        flip = torch.rand(
            batch, device=self.device, generator=self.generator
        ) < 0.5
        images = torch.where(flip[:, None, None, None], images.flip(-1), images)
        if protected_pixel_masks is not None:
            protected_pixel_masks = torch.where(
                flip[:, None, None, None],
                protected_pixel_masks.flip(-1),
                protected_pixel_masks,
            )

        angles = (
            torch.rand(batch, device=self.device, generator=self.generator) * 20.0
            - 10.0
        )
        radians = torch.deg2rad(angles)
        cosines = torch.cos(radians)
        sines = torch.sin(radians)
        theta = torch.zeros((batch, 2, 3), device=self.device)
        theta[:, 0, 0] = cosines
        theta[:, 0, 1] = sines
        theta[:, 1, 0] = -sines
        theta[:, 1, 1] = cosines
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        images = F.grid_sample(
            images,
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        )
        if protected_pixel_masks is not None:
            protected_pixel_masks = F.grid_sample(
                protected_pixel_masks,
                grid,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            )

        brightness = 0.8 + 0.4 * torch.rand(
            batch, device=self.device, generator=self.generator
        )
        contrast = 0.8 + 0.4 * torch.rand(
            batch, device=self.device, generator=self.generator
        )
        brightness = brightness[:, None, None, None]
        contrast = contrast[:, None, None, None]

        def adjust_brightness(tensor: torch.Tensor) -> torch.Tensor:
            return (tensor * brightness).clamp(0.0, 1.0)

        def adjust_contrast(tensor: torch.Tensor) -> torch.Tensor:
            grayscale = (
                tensor[:, 0:1] * 0.2989
                + tensor[:, 1:2] * 0.5870
                + tensor[:, 2:3] * 0.1140
            )
            grayscale_mean = grayscale.mean(dim=(-2, -1), keepdim=True)
            return (
                (tensor - grayscale_mean) * contrast + grayscale_mean
            ).clamp(0.0, 1.0)

        brightness_first = (
            torch.rand(batch, device=self.device, generator=self.generator) < 0.5
        )[:, None, None, None]
        bright_then_contrast = adjust_contrast(adjust_brightness(images))
        contrast_then_bright = adjust_brightness(adjust_contrast(images))
        images = torch.where(
            brightness_first, bright_then_contrast, contrast_then_bright
        )
        return images, protected_pixel_masks

    def __call__(
        self,
        images: torch.Tensor,
        augment: bool = False,
        protected_pixel_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        images = images.to(dtype=torch.float32).div_(255.0)
        if protected_pixel_masks is not None:
            protected_pixel_masks = protected_pixel_masks.to(
                device=self.device,
                dtype=torch.float32,
                non_blocking=True,
            )
            if protected_pixel_masks.ndim == 3:
                protected_pixel_masks = protected_pixel_masks.unsqueeze(1)
            if (
                protected_pixel_masks.ndim != 4
                or protected_pixel_masks.shape[0] != images.shape[0]
                or protected_pixel_masks.shape[1] != 1
                or protected_pixel_masks.shape[-2:] != images.shape[-2:]
            ):
                raise ValueError(
                    "Protected pixel masks must have shape (batch, 1, height, width)."
                )
        if self.second_pass_shuffler is not None and protected_pixel_masks is None:
            raise ValueError(
                "The second shuffle pass requires protected feature masks."
            )
        if augment:
            images, protected_pixel_masks = self._augment(
                images,
                protected_pixel_masks,
            )

        protected_tiles = None
        if protected_pixel_masks is not None:
            protected_tiles = self._tile_overlap_mask(
                protected_pixel_masks,
                self.grid_size,
            )

        shuffled = self.shuffler(images, protected_tiles=protected_tiles)
        if shuffled is None:
            height, width = images.shape[-2:]
            message = (
                f"Image dimensions h={height} and w={width} must both be "
                f"divisible by grid size g={self.grid_size}."
            )
            print(f"Error: {message}")
            raise ValueError(message)
        if self.second_pass_shuffler is not None:
            if protected_pixel_masks is None:
                raise ValueError(
                    "The second shuffle pass requires protected feature masks."
                )
            feature_tiles = self._tile_overlap_mask(
                protected_pixel_masks,
                self.second_pass_grid_size,
            )
            shuffled = self.second_pass_shuffler(
                shuffled,
                protected_tiles=~feature_tiles,
            )
            if shuffled is None:
                raise ValueError(
                    "Image dimensions must be divisible by the second-pass grid size."
                )
        images = shuffled
        return (images - self.mean) / self.std
