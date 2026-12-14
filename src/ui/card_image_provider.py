import os
from typing import Optional

import pygame

RANK_NAMES = {
    "TWO": "2", "THREE": "3", "FOUR": "4", "FIVE": "5", "SIX": "6",
    "SEVEN": "7", "EIGHT": "8", "NINE": "9", "TEN": "10",
    "J": "J", "Q": "Q", "K": "K", "A": "A",
}

# The deck uses four colours; each colour stands for one suit.
SUIT_NAMES = {"GREEN": "clubs", "BLACK": "spades", "BLUE": "hearts", "RED": "diamonds"}


class CardImageProvider:
    """Loads, scales and caches the card images in assets/simpleCards."""

    def __init__(self, assets_root: str, card_size: tuple[int, int]) -> None:
        self.assets_root = assets_root
        self.card_size = card_size
        self.card_cache: dict[str, pygame.Surface] = {}
        self.card_back = self._load(os.path.join(assets_root, "back", "back_light.png"))

    def get_surface(self, card, face_up: bool) -> Optional[pygame.Surface]:
        if not face_up:
            return self.card_back

        key = self._card_asset_key(card)
        if not key:
            return None
        if key not in self.card_cache:
            surface = self._load(os.path.join(self.assets_root, "face", f"{key}.png"))
            if surface is None:
                return None
            self.card_cache[key] = surface
        return self.card_cache[key]

    def _load(self, path: str) -> Optional[pygame.Surface]:
        if not os.path.exists(path):
            return None
        try:
            image = pygame.image.load(path).convert_alpha()
        except pygame.error:
            return None
        return pygame.transform.smoothscale(image, self.card_size)

    @staticmethod
    def _card_asset_key(card) -> Optional[str]:
        if card is None:
            return None
        rank = RANK_NAMES.get(str(getattr(card.value, "name", card.value)))
        suit = SUIT_NAMES.get(str(getattr(card.suit, "name", card.suit)))
        if rank is None or suit is None:
            return None
        return f"{suit}_{rank}"
