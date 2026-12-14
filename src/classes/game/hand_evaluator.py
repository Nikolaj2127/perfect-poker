from itertools import combinations


VALUE_NAME_TO_RANK = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}

HAND_RANK_NAMES = {
    8: "Straight Flush",
    7: "Four of a Kind",
    6: "Full House",
    5: "Flush",
    4: "Straight",
    3: "Three of a Kind",
    2: "Two Pair",
    1: "One Pair",
    0: "High Card",
}


def _to_rank(value):
    if value is None:
        raise ValueError("Card value cannot be None")

    if isinstance(value, int):
        return int(value)

    if hasattr(value, "value") and isinstance(value.value, int):
        return int(value.value)

    if hasattr(value, "name"):
        key = str(value.name).upper()
        if key in VALUE_NAME_TO_RANK:
            return VALUE_NAME_TO_RANK[key]

    key = str(value).upper()
    if key in VALUE_NAME_TO_RANK:
        return VALUE_NAME_TO_RANK[key]

    raise ValueError(f"Unsupported card value: {value}")


def _to_suit_key(suit):
    if hasattr(suit, "name"):
        return str(suit.name)
    return str(suit)


def _straight_high(unique_ranks_desc):
    if len(unique_ranks_desc) < 5:
        return None

    ranks = sorted(unique_ranks_desc, reverse=True)

    # Wheel straight: A-2-3-4-5
    if 14 in ranks:
        ranks.append(1)

    run = 1
    best_high = None
    for i in range(1, len(ranks)):
        if ranks[i - 1] - 1 == ranks[i]:
            run += 1
            if run >= 5:
                best_high = ranks[i - 4]
                break
        elif ranks[i - 1] != ranks[i]:
            run = 1

    return best_high


def evaluate_five_card_hand(cards):
    if len(cards) != 5:
        raise ValueError("evaluate_five_card_hand expects exactly 5 cards")

    ranks = [_to_rank(card.value) for card in cards]
    suits = [_to_suit_key(card.suit) for card in cards]

    counts = {}
    for rank in ranks:
        counts[rank] = counts.get(rank, 0) + 1

    distinct_ranks_desc = sorted(counts.keys(), reverse=True)
    straight_high = _straight_high(distinct_ranks_desc)
    is_flush = len(set(suits)) == 1

    # Straight Flush
    if is_flush and straight_high is not None:
        return (8, straight_high)

    count_groups = sorted(((count, rank) for rank, count in counts.items()), reverse=True)

    # Four of a Kind
    if count_groups[0][0] == 4:
        quad_rank = count_groups[0][1]
        kicker = max(rank for rank in ranks if rank != quad_rank)
        return (7, quad_rank, kicker)

    # Full House
    if count_groups[0][0] == 3 and count_groups[1][0] == 2:
        return (6, count_groups[0][1], count_groups[1][1])

    # Flush
    if is_flush:
        return (5,) + tuple(sorted(ranks, reverse=True))

    # Straight
    if straight_high is not None:
        return (4, straight_high)

    # Three of a Kind
    if count_groups[0][0] == 3:
        trips_rank = count_groups[0][1]
        kickers = sorted((rank for rank in ranks if rank != trips_rank), reverse=True)
        return (3, trips_rank, kickers[0], kickers[1])

    # Two Pair
    if count_groups[0][0] == 2 and count_groups[1][0] == 2:
        pair_ranks = sorted((rank for rank, count in counts.items() if count == 2), reverse=True)
        kicker = max(rank for rank, count in counts.items() if count == 1)
        return (2, pair_ranks[0], pair_ranks[1], kicker)

    # One Pair
    if count_groups[0][0] == 2:
        pair_rank = count_groups[0][1]
        kickers = sorted((rank for rank in ranks if rank != pair_rank), reverse=True)
        return (1, pair_rank, kickers[0], kickers[1], kickers[2])

    # High Card
    return (0,) + tuple(sorted(ranks, reverse=True))


def evaluate_best_hand(cards):
    if len(cards) < 5:
        raise ValueError("evaluate_best_hand expects at least 5 cards")

    best_score = None
    for combo in combinations(cards, 5):
        score = evaluate_five_card_hand(combo)
        if best_score is None or score > best_score:
            best_score = score

    return best_score


def hand_rank_name(score):
    return HAND_RANK_NAMES.get(score[0], "Unknown")
