def calculate_premium(exposure, rate_class):
    """
    Calculates the insurance premium based on exposure and rate class.
    
    Args:
        exposure (float): The exposure amount.
        rate_class (str): The classification of the risk ('A', 'B', or 'C').
        
    Returns:
        float: The calculated premium.
    """
    base_rate = 100
    
    multiplier = 1.0
    if rate_class == 'A':
        multiplier = 0.8
    elif rate_class == 'B':
        multiplier = 1.0
    elif rate_class == 'C':
        multiplier = 1.5
    else:
        raise ValueError(f"Unknown rate class: {rate_class}")
        
    premium = exposure * base_rate * multiplier
    return premium

def main():
    print("Running Premium Calculation Simulation...")
    
    policies = [
        (1000, 'A'),
        (2000, 'B'),
        (1500, 'C'),
    ]
    
    total_premium = 0
    for exposure, rate_class in policies:
        prem = calculate_premium(exposure, rate_class)
        print(f"Policy (Exp={exposure}, Class={rate_class}): Premium = ${prem:.2f}")
        total_premium += prem
        
    print(f"\nTotal Premium: ${total_premium:.2f}")

if __name__ == "__main__":
    main()
