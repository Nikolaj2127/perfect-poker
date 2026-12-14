from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import os

import pygame

from src.classes.cards.suit import Suit
from src.classes.game.gameState import GameState
from src.classes.game.game_status import GameStatus
from src.classes.new_game_step_based import Game
from src.classes.player.player import Player
from src.ui.card_image_provider import CardImageProvider
from src.ml_training.env import PokerEnv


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


@dataclass
class Button:
    label: str
    rect: pygame.Rect
    action: Callable[[], None]
    enabled: bool = True


def value_label(card) -> str:
    return getattr(card.value, "name", str(card.value))


def suit_label(card) -> str:
    return getattr(card.suit, "name", str(card.suit))


def street_label(state: Optional[GameState]) -> str:
    if state is None:
        return "No hand"
    return state.name.title()

class PokerUI:
    def __init__(self) -> None:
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
        self.new_round_button = Button(
            "New Round",
            pygame.Rect(0, 0, 180, 52),
            self.start_new_round,
        )
        self.pending_action = None

        self.game = Game()
        from src.ml_training.opponents import OpponentManager
        self.game.opponent_manager = OpponentManager()
        for p in self.game.players:
            if p.type == "ai":
                p.profile = "recent"

        self._build_buttons()

    def _build_buttons(self) -> None:
        base_y = SCREEN_HEIGHT - 82
        x = 28
        specs = [
            ("Fold", self.fold_current_player, 92),
            ("Check / Call", self.check_or_call, 138),
            ("Bet 33%", lambda: self.bet_current_player(2), 106),
            ("Bet 50%", lambda: self.bet_current_player(3), 106),
            ("Bet 66%", lambda: self.bet_current_player(4), 106),
            ("Bet Pot", lambda: self.bet_current_player(5), 106),
            ("Raise 2x", lambda: self.raise_current_player(6), 106),
            ("Raise 3x", lambda: self.raise_current_player(7), 106),
            ("Raise 5x", lambda: self.raise_current_player(8), 106),
            ("All-In", self.all_in_current_player, 102),
        ]

        self.buttons = []
        for label, action, width in specs:
            rect = pygame.Rect(x, base_y, width, BUTTON_HEIGHT)
            self.buttons.append(Button(label, rect, action))
            x += width + BUTTON_GAP
    
    def _legal_action_mask(self) -> List[int]:
        if self.game.current_player is None:
            return [0] * 11
        try:
            _, legal = PokerEnv.extract_state(self.game, self.game.current_player)
            return [int(v) for v in legal]
        except Exception as e:
            print(f"Error getting legal actions: {e}")
            return [0] * 11

    def fold_current_player(self) -> None:
        self.pending_action = (10, 0)

    def check_or_call(self) -> None:
        legal = self._legal_action_mask()
        if legal[0]:
            self.pending_action = (0, 0)
        elif legal[1]:
            self.pending_action = (1, 0)

    def bet_current_player(self, action_idx: int) -> None:
        self.pending_action = (action_idx, -1)

    def raise_current_player(self, action_idx: int) -> None:
        self.pending_action = (action_idx, -1)

    def all_in_current_player(self) -> None:
        self.pending_action = (9, -1)

    def _current_pot_total(self) -> int:
        return sum(player.current_bet or 0 for player in self.game.players)

    def _game_is_over(self) -> bool:
        return self.game.status in {GameStatus.GAME_WON, GameStatus.GAME_OVER}

    def _hand_is_complete(self) -> bool:
        return self.game.status in {
            GameStatus.HAND_WON,
            GameStatus.HAND_LOST,
            GameStatus.GAME_WON,
            GameStatus.GAME_OVER,
        }

    def _showdown_player_names(self) -> set[str]:
        info = getattr(self.game, "last_showdown_display_info", None) or []
        return {name for name, _hand_name, _is_winner in info}

    def start_new_round(self) -> None:
        self.game.start_hand()
        self.pending_action = None


    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return

        if self._hand_is_complete() and self.new_round_button.enabled and self.new_round_button.rect.collidepoint(event.pos):
            self.new_round_button.action()
            return
        
        if self.game.current_player is None or self.game.current_player.type != "player":
            return

        for button in self.buttons:
            if button.enabled and button.rect.collidepoint(event.pos):
                button.action()
                return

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
            # Side seats grow inwards from the table edge so they stay on screen.
            bubble.midright = (anchor_x, anchor_y)
        elif index == 2:
            bubble.midbottom = (anchor_x, anchor_y)
        else:
            bubble.midleft = (anchor_x, anchor_y)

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

        showdown_players = self._showdown_player_names()
        show_hole_cards = (
            player.type == "player"
            and not player.has_folded
        ) or (
            self._hand_is_complete() and player.name in showdown_players
        )
        for card_index, card in enumerate(player.cards[:2]):
            offset = card_index * PLAYER_CARD_SPACING
            card_center = (bubble.centerx - 42 + offset, bubble.bottom + 28 if index in (0, 2) else bubble.top - CARD_SIZE[1] // 2 - 6)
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

        legal = self._legal_action_mask()
        action_enabled = {
            "Fold": bool(legal[10]),
            "Check / Call": bool(legal[0] or legal[1]),
            "Bet 33%": bool(legal[2]),
            "Bet 50%": bool(legal[3]),
            "Bet 66%": bool(legal[4]),
            "Bet Pot": bool(legal[5]),
            "Raise 2x": bool(legal[6]),
            "Raise 3x": bool(legal[7]),
            "Raise 5x": bool(legal[8]),
            "All-In": bool(legal[9]),
        }

        for button in self.buttons:
            button.enabled = action_enabled.get(button.label, True)
            hover = button.rect.collidepoint(pygame.mouse.get_pos())
            if not button.enabled:
                fill = (32, 40, 56)
                text_color = MUTED
                border_color = (34, 46, 66)
            else:
                fill = (42, 58, 86) if not hover else (63, 86, 125)
                text_color = TEXT
                border_color = PANEL_EDGE
            pygame.draw.rect(self.screen, fill, button.rect, border_radius=12)
            pygame.draw.rect(self.screen, border_color, button.rect, width=2, border_radius=12)
            self.draw_text(button.label, self.font_body, text_color, button.rect.center, centered=True)

        if self._hand_is_complete():
            winner_text = ", ".join(player.name for player in self.game.winners)
            if not winner_text:
                winner_text = self.game.last_message or self.game.message or "Game over"

            overlay = pygame.Rect(0, 0, 560, 170)
            overlay.center = (TABLE_CENTER[0], 92)
            self.draw_panel(overlay, (12, 24, 42), GOLD, radius=18)
            title = "Game Over" if self._game_is_over() else "Hand Complete"
            self.draw_text(title, self.font_large, GOLD, (overlay.centerx, overlay.y + 14), centered=True)
            self.draw_text(winner_text, self.font_body, TEXT, (overlay.centerx, overlay.y + 52), centered=True)

            self.new_round_button.rect.center = (overlay.centerx, overlay.bottom - 42)
            self.new_round_button.enabled = True
            pygame.draw.rect(self.screen, (42, 58, 86), self.new_round_button.rect, border_radius=12)
            pygame.draw.rect(self.screen, PANEL_EDGE, self.new_round_button.rect, width=2, border_radius=12)
            self.draw_text(self.new_round_button.label, self.font_body, TEXT, self.new_round_button.rect.center, centered=True)

        pygame.display.flip()

    def run(self) -> None:
        self.draw_table()
        self.clock.tick(60)
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_f:
                        self.fold_current_player()
                    elif event.key == pygame.K_c:
                        self.check_or_call()
                    elif event.key == pygame.K_a:
                        self.all_in_current_player()
                    elif event.key == pygame.K_r:
                        self.raise_current_player(20)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self.handle_event(event)

            if self._hand_is_complete():
                self.draw_table()
                self.clock.tick(60)
                continue

            action = self.pending_action
            self.pending_action = None
            done, _, status = self.game.play_step(action, auto_start_next_hand=False)

            if done and self.game.status in {GameStatus.HAND_WON, GameStatus.HAND_LOST}:
                # Keep the showdown board visible until the user starts the next round.
                self.game.hand_active = False

            self.draw_table()
            self.clock.tick(60)


        pygame.quit()


def run_ui() -> None:
    ui = PokerUI()
    status = ui.run()
    print(status)