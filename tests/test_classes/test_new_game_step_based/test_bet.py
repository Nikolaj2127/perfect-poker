from src.classes.player.player import Player

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


def _stub_bet(self, bet, to_call, big_blind_value):
    amount = min(max(bet - (self.current_bet or 0), 0), self.stack)
    self.current_bet = (self.current_bet or 0) + amount
    self.stack -= amount
    return amount


class TestBet:
    def test_bet_updates_to_call_from_player_bet_result(self, monkeypatch):
        monkeypatch.setattr(Player, "bet", _stub_bet)
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.to_call = 20

        game.bet(players[0], 30)

        assert players[0].current_bet == 30
        assert players[0].stack == 470
        assert game.to_call == 30
