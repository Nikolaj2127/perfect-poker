def calculate_icm(stacks: list[float], payouts: list[float]) -> list[float]:
    """
    Computes Independent Chip Model (ICM) expected payout for each player.
    
    Uses the Malmuth-Harville formula, calculating recursively up to the depth
    of the payouts array.
    """
    n = len(stacks)
    equities = [0.0] * n
    total_chips = sum(stacks)
    
    if total_chips <= 0:
        return equities
        
    # Pad payouts to ensure it has an entry for every possible placement if needed
    payouts = payouts + [0.0] * max(0, n - len(payouts))
    
    def _icm_recursive(remaining_indices, depth, current_prob):
        # Stop if we have distributed all meaningful payouts
        if depth >= len(payouts) or payouts[depth] == 0.0 or not remaining_indices:
            return
            
        current_total = sum(stacks[i] for i in remaining_indices)
        if current_total <= 0:
            return
            
        for i in remaining_indices:
            prob_first = stacks[i] / current_total
            if prob_first > 0:
                # Add to this player's expected value for this payout tier
                equities[i] += current_prob * prob_first * payouts[depth]
                
                # Recurse for the next place
                next_indices = [x for x in remaining_indices if x != i]
                _icm_recursive(next_indices, depth + 1, current_prob * prob_first)
                
    # Only calculate for players with chips
    player_indices = [i for i, s in enumerate(stacks) if s > 0]
    
    # Run recursive ICM calculation
    _icm_recursive(player_indices, 0, 1.0)
    
    return equities
