from enum import Enum, auto

class GameStatus(Enum):
    AWAITING_ACTION = auto()
    STREET_ADVANCED = auto()
    GAME_WON = auto()
    GAME_OVER = auto()
    HAND_WON = auto()
    HAND_LOST = auto()
    ILLEGAL_MOVE = auto()
