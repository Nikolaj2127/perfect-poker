from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import os

import pygame

from src.classes.cards.suit import Suit
from src.classes.game.gameState import GameState
from src.classes.new_game_step_based import Game
from src.classes.player.player import Player
from src.ui.card_image_provider import CardImageProvider


SCREEN_WIDTH = 1440
SCREEN_HEIGHT = 900
TABLE_RECT = pygame.Rect(130, 110, 1180, 620)
TABLE_CENTER = TABLE_RECT.center
CARD_SIZE = (72, 104)
PLAYER_CARD_SPACING = 78
BUTTON_HEIGHT = 46
BUTTON_GAP = 12

BG_TOP = (11, 26, 40)
BG_BOTTOM = (6, 14, 24)
TABLE_EDGE = (22, 112, 72)
TABLE_INNER = (20, 84, 56)
TABLE_SHADOW = (7, 30, 22)
PANEL = (17, 28, 44)
PANEL_EDGE = (51, 72, 104)
TEXT = (241, 245, 249)
MUTED = (170, 184, 197)
GOLD = (235, 194, 74)
RED = (236, 88, 88)
GREEN = (88, 211, 140)
BLUE = (86, 151, 255)
CARD_FACE = (248, 249, 252)
CARD_BACK = (31, 57, 97)
CARD_BORDER = (29, 41, 59)

SUIT_COLORS = {
    Suit.GREEN: (82, 196, 127),
    Suit.BLACK: (228, 230, 236),
    Suit.BLUE: (92, 156, 255),
    Suit.RED: (240, 109, 109),
}

Action = tuple[int, int]

ACTION_MAP: list[Action] = [
(0, 0),      # 0 = check
(1, 0),      # 1 = call
(2, -1),     # 2 = bet 33% pot (resolved at runtime)
(3, -1),     # 3 = bet 50% pot (resolved at runtime)
(4, -1),     # 4 = bet 66% pot (resolved at runtime)
(5, -1),     # 5 = bet 100% pot (resolved at runtime)
(6, -1),     # 6 = raise 2x (resolved at runtime)
(7, -1),     # 7 = raise 3x (resolved at runtime)
(8, -1),     # 8 = raise 5x (resolved at runtime)
(9, -1),     # 9 = all-in (resolved at runtime)
(10, 0),     # 10 = fold
]

@dataclass
class Button:
    label: str
    rect: pygame.Rect
    action: Callable[[], None]


def value_label(card) -> str:
    return getattr(card.value, "name", str(card.value))


def suit_label(card) -> str:
    return getattr(card.suit, "name", str(card.suit))


def street_label(state: Optional[GameState]) -> str:
    if state is None:
        return "No hand"
    return state.name.title()

class PokerUIAI:
    def __init__(self, game: Optional[Game] = None) -> None:
        pygame.init()
        pygame.display.set_caption("Perfect Poker")

        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.SysFont("georgia", 34, bold=True)
        self.font_large = pygame.font.SysFont("georgia", 22, bold=True)
        self.font_body = pygame.font.SysFont("arial", 18)
        self.font_small = pygame.font.SysFont("arial", 14)

        assets_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "assets", "simpleCards")
        )
        self.card_images = CardImageProvider(assets_root, CARD_SIZE)

        self.buttons: List[Button] = []

        self.game = game or Game()
    
    def _current_pot_total(self) -> int:
        return sum(player.current_bet or 0 for player in self.game.players)

    def draw_background(self) -> None:
        for y in range(SCREEN_HEIGHT):
            ratio = y / max(1, SCREEN_HEIGHT - 1)
            color = tuple(
                int(BG_TOP[i] * (1 - ratio) + BG_BOTTOM[i] * ratio)
                for i in range(3)
            )
            pygame.draw.line(self.screen, color, (0, y), (SCREEN_WIDTH, y))

    def draw_panel(self, rect: pygame.Rect, color, border_color, radius: int = 18) -> None:
        pygame.draw.rect(self.screen, border_color, rect.inflate(8, 8), border_radius=radius)
        pygame.draw.rect(self.screen, color, rect, border_radius=radius)

    def draw_text(self, text: str, font, color, pos, centered: bool = False) -> None:
        surface = font.render(text, True, color)
        rect = surface.get_rect()
        if centered:
            rect.center = pos
        else:
            rect.topleft = pos
        self.screen.blit(surface, rect)

    def draw_card(self, card, center, face_up: bool = True) -> None:
        rect = pygame.Rect(0, 0, CARD_SIZE[0], CARD_SIZE[1])
        rect.center = center
        surface = self.card_images.get_surface(card, face_up)
        if surface is None:
            self._draw_card_fallback(card, rect, face_up)
            return

        self.screen.blit(surface, rect)

    def _draw_card_fallback(self, card, rect: pygame.Rect, face_up: bool) -> None:
        pygame.draw.rect(self.screen, CARD_BORDER, rect.inflate(6, 6), border_radius=12)
        if face_up:
            pygame.draw.rect(self.screen, CARD_FACE, rect, border_radius=10)
            accent = SUIT_COLORS.get(card.suit, TEXT)
            pygame.draw.rect(self.screen, accent, rect.inflate(-8, -8), width=2, border_radius=8)
            self.draw_text(value_label(card), self.font_large, accent, (rect.x + 10, rect.y + 8))
            self.draw_text(suit_label(card), self.font_small, accent, (rect.x + 10, rect.bottom - 24))
        else:
            pygame.draw.rect(self.screen, CARD_BACK, rect, border_radius=10)
            pygame.draw.circle(self.screen, (59, 92, 154), rect.center, 18)
            pygame.draw.circle(self.screen, (118, 153, 222), rect.center, 9)

    def player_anchor(self, index: int) -> tuple[int, int]:
        points = [
            (TABLE_RECT.centerx, TABLE_RECT.top + 28),
            (TABLE_RECT.right - 62, TABLE_RECT.centery - 140),
            (TABLE_RECT.centerx, TABLE_RECT.bottom - 78),
            (TABLE_RECT.left + 62, TABLE_RECT.centery - 140),
        ]
        return points[index % len(points)]

    def draw_player(self, player: Player, index: int) -> None:
        anchor_x, anchor_y = self.player_anchor(index)
        bubble = pygame.Rect(0, 0, 230, 124)
        if index == 0:
            bubble.midtop = (anchor_x, anchor_y)
        elif index == 1:
            bubble.midleft = (anchor_x, anchor_y)
        elif index == 2:
            bubble.midbottom = (anchor_x, anchor_y)
        else:
            bubble.midright = (anchor_x, anchor_y)

        is_current = player == self.game.current_player and self.game.hand_active
        outline = GOLD if is_current else PANEL_EDGE
        fill = (24, 40, 59) if player.has_folded else PANEL
        if player.is_all_in:
            fill = (40, 42, 73)

        self.draw_panel(bubble, fill, outline)
        self.draw_text(player.name, self.font_large, TEXT, (bubble.x + 14, bubble.y + 10))
        self.draw_text(f"Stack: {player.stack}", self.font_body, MUTED, (bubble.x + 14, bubble.y + 42))
        self.draw_text(f"Bet: {player.current_bet}", self.font_body, MUTED, (bubble.x + 14, bubble.y + 64))

        position_name = getattr(player.position, "name", "")
        status_bits = [position_name] if position_name else []
        if player.has_folded:
            status_bits.append("FOLDED")
        if player.is_all_in:
            status_bits.append("ALL-IN")
        status = "  ".join(status_bits) if status_bits else ""
        if status:
            self.draw_text(status, self.font_small, GOLD, (bubble.x + 14, bubble.y + 88))

        show_hole_cards = not player.has_folded
        for card_index, card in enumerate(player.cards[:2]):
            offset = card_index * PLAYER_CARD_SPACING
            card_center = (bubble.centerx - 42 + offset, bubble.bottom + 28 if index in (0, 2) else bubble.top - 22)
            self.draw_card(card, card_center, face_up=show_hole_cards)

    def draw_table(self) -> None:
        self.draw_background()

        pygame.draw.ellipse(self.screen, TABLE_SHADOW, TABLE_RECT.inflate(38, 34))
        pygame.draw.ellipse(self.screen, TABLE_EDGE, TABLE_RECT.inflate(20, 16))
        pygame.draw.ellipse(self.screen, TABLE_INNER, TABLE_RECT)

        pygame.draw.ellipse(self.screen, (33, 126, 86), TABLE_RECT.inflate(-60, -58), width=4)

        title = self.font_title.render("Perfect Poker", True, TEXT)
        self.screen.blit(title, (32, 24))
        self.draw_text(f"Hand {self.game.hand_number}", self.font_body, MUTED, (32, 66))
        self.draw_text(f"Street: {street_label(self.game.state)}", self.font_body, MUTED, (190, 66))
        self.draw_text(f"Pot: {self._current_pot_total()}", self.font_body, GOLD, (350, 66))
        self.draw_text(f"To call: {self.game.to_call}", self.font_body, GOLD, (470, 66))

        board_y = TABLE_CENTER[1] - 100
        board_cards = self.game.cards_on_table or []
        if board_cards:
            start_x = TABLE_CENTER[0] - (len(board_cards) - 1) * 52
            for index, card in enumerate(board_cards):
                self.draw_card(card, (start_x + index * 104, board_y), face_up=True)

        self.draw_text("Board", self.font_small, MUTED, (TABLE_CENTER[0] - 18, board_y - 72), centered=True)

        for index, player in enumerate(self.game.players):
            self.draw_player(player, index)

        bottom_panel = pygame.Rect(22, SCREEN_HEIGHT - 120, SCREEN_WIDTH - 44, 94)
        self.draw_panel(bottom_panel, PANEL, PANEL_EDGE, radius=16)
        self.draw_text(self.game.message, self.font_body, TEXT, (42, SCREEN_HEIGHT - 104))

        if self.game.current_player is not None:
            self.draw_text(
                f"Acting: {self.game.current_player.name}",
                self.font_large,
                GREEN,
                (42, SCREEN_HEIGHT - 74),
            )

        for button in self.buttons:
            hover = button.rect.collidepoint(pygame.mouse.get_pos())
            fill = (42, 58, 86) if not hover else (63, 86, 125)
            pygame.draw.rect(self.screen, fill, button.rect, border_radius=12)
            pygame.draw.rect(self.screen, PANEL_EDGE, button.rect, width=2, border_radius=12)
            self.draw_text(button.label, self.font_body, TEXT, button.rect.center, centered=True)

        if self.game.round_complete:
            winners_text = ", ".join(player.name for player in self.game.winners) if self.game.winners else "No winners"
            overlay = pygame.Rect(0, 0, 500, 90)
            overlay.center = (TABLE_CENTER[0], 82)
            self.draw_panel(overlay, (12, 24, 42), GOLD, radius=18)
            self.draw_text("Hand complete", self.font_large, GOLD, (overlay.centerx, overlay.y + 14), centered=True)
            self.draw_text(winners_text, self.font_body, TEXT, (overlay.centerx, overlay.y + 48), centered=True)

        pygame.display.flip()
