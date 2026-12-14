from enum import IntEnum


class GameState(IntEnum):
    PREFLOP = 1
    FLOP = 2
    TURN = 3
    RIVER = 4