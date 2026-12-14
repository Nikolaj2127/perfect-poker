from src.classes.player.playerPostion import PlayerPostion
from src.classes.player.player import Player

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


def _stub_bet(self, bet, to_call, big_blind_value):
    needed = bet - (self.current_bet or 0)
    if needed <= 0:
        return 0
    amount = min(needed, self.stack)
    self.stack -= amount
    self.current_bet = (self.current_bet or 0) + amount
    if self.stack == 0:
        self.is_all_in = True
    return amount


class TestPostBlinds:
    def test_post_blinds_heads_up_posts_sb_and_bb(self, monkeypatch):
        monkeypatch.setattr(Player, "bet", _stub_bet)
        players = make_players(2, types=["player", "ai"])
        game = make_game(monkeypatch, players=players)
        game.dealer_index = 0
        game.update_positions()

        game.post_blinds()

        assert players[0].position == PlayerPostion.SB
        assert players[1].position == PlayerPostion.BB
        assert players[0].current_bet == 10
        assert players[1].current_bet == 20
        assert players[0].stack == 490
        assert players[1].stack == 480
        assert game.to_call == 20

    def test_post_blinds_three_players_posts_only_blinds(self, monkeypatch):
        monkeypatch.setattr(Player, "bet", _stub_bet)
        players = make_players(3)
        game = make_game(monkeypatch, players=players)
        game.dealer_index = 0
        game.update_positions()

        game.post_blinds()

        assert players[0].current_bet == 0
        assert players[1].current_bet == 10
        assert players[2].current_bet == 20
        assert game.to_call == 20
