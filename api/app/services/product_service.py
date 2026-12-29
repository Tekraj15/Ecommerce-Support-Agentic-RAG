from api.utils.mock_data import PRODUCTS

def get_product_stock(product_name: str) -> dict:
    """Stock for a product. Mock products are keyed by display name (e.g. "Laptop Pro")."""
    product = PRODUCTS.get(product_name, {})
    return {
        "stock": product.get("stock", "Not found"),
        "restock_date": product.get("restock_date", "N/A"),
    }
