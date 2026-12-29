from langsmith import traceable


@traceable(run_type="tool")
def get_product_price(product_name: str) -> float:
    """
    Simulated tool function to get the price of a product.
    In a real-world scenario, this could query a database or an API.
    """
    print("  ->>>  Looking up price for product:", product_name)
    # Simulated product prices
    product_prices = {
        "laptop": 999.23,
        "smartphone": 699.69,
        "headphones": 199.789,
        "monitor": 299.589,
    }
    return product_prices.get(product_name.lower(), 0.0)


@traceable(run_type="tool")
def apply_discount(price: float, discount_tier: str) -> float:
    """
    Simulated tool function to apply a discount to a price.
    Bronze: 5% discount, Silver: 10% discount, Gold: 15% discount
    """
    print("  ->>>  Applying discount tier:", discount_tier)
    discount_mapping = {"bronze": 5, "silver": 10, "gold": 15}
    discount_percentage = discount_mapping.get(discount_tier.lower(), 0)
    return price * (1 - discount_percentage / 100)


# Maps the tool name returned by the model to the Python function to run
TOOLS_DICT = {
    "get_product_price": get_product_price,
    "apply_discount": apply_discount,
}
