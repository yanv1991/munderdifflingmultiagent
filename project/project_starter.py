import pandas as pd
import numpy as np
import os
import time
import dotenv
import ast
import difflib
import json
import re
from sqlalchemy.sql import text
from datetime import datetime, timedelta
from typing import Dict, List, Union
from sqlalchemy import create_engine, Engine
from smolagents import OpenAIServerModel, ToolCallingAgent, tool

# Create an SQLite database
db_engine = create_engine("sqlite:///munder_difflin.db")

# List containing the different kinds of papers 
paper_supplies = [
    # Paper Types (priced per sheet unless specified)
    {"item_name": "A4 paper",                         "category": "paper",        "unit_price": 0.05},
    {"item_name": "Letter-sized paper",              "category": "paper",        "unit_price": 0.06},
    {"item_name": "Cardstock",                        "category": "paper",        "unit_price": 0.15},
    {"item_name": "Colored paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Glossy paper",                     "category": "paper",        "unit_price": 0.20},
    {"item_name": "Matte paper",                      "category": "paper",        "unit_price": 0.18},
    {"item_name": "Recycled paper",                   "category": "paper",        "unit_price": 0.08},
    {"item_name": "Eco-friendly paper",               "category": "paper",        "unit_price": 0.12},
    {"item_name": "Poster paper",                     "category": "paper",        "unit_price": 0.25},
    {"item_name": "Banner paper",                     "category": "paper",        "unit_price": 0.30},
    {"item_name": "Kraft paper",                      "category": "paper",        "unit_price": 0.10},
    {"item_name": "Construction paper",               "category": "paper",        "unit_price": 0.07},
    {"item_name": "Wrapping paper",                   "category": "paper",        "unit_price": 0.15},
    {"item_name": "Glitter paper",                    "category": "paper",        "unit_price": 0.22},
    {"item_name": "Decorative paper",                 "category": "paper",        "unit_price": 0.18},
    {"item_name": "Letterhead paper",                 "category": "paper",        "unit_price": 0.12},
    {"item_name": "Legal-size paper",                 "category": "paper",        "unit_price": 0.08},
    {"item_name": "Crepe paper",                      "category": "paper",        "unit_price": 0.05},
    {"item_name": "Photo paper",                      "category": "paper",        "unit_price": 0.25},
    {"item_name": "Uncoated paper",                   "category": "paper",        "unit_price": 0.06},
    {"item_name": "Butcher paper",                    "category": "paper",        "unit_price": 0.10},
    {"item_name": "Heavyweight paper",                "category": "paper",        "unit_price": 0.20},
    {"item_name": "Standard copy paper",              "category": "paper",        "unit_price": 0.04},
    {"item_name": "Bright-colored paper",             "category": "paper",        "unit_price": 0.12},
    {"item_name": "Patterned paper",                  "category": "paper",        "unit_price": 0.15},

    # Product Types (priced per unit)
    {"item_name": "Paper plates",                     "category": "product",      "unit_price": 0.10},  # per plate
    {"item_name": "Paper cups",                       "category": "product",      "unit_price": 0.08},  # per cup
    {"item_name": "Paper napkins",                    "category": "product",      "unit_price": 0.02},  # per napkin
    {"item_name": "Disposable cups",                  "category": "product",      "unit_price": 0.10},  # per cup
    {"item_name": "Table covers",                     "category": "product",      "unit_price": 1.50},  # per cover
    {"item_name": "Envelopes",                        "category": "product",      "unit_price": 0.05},  # per envelope
    {"item_name": "Sticky notes",                     "category": "product",      "unit_price": 0.03},  # per sheet
    {"item_name": "Notepads",                         "category": "product",      "unit_price": 2.00},  # per pad
    {"item_name": "Invitation cards",                 "category": "product",      "unit_price": 0.50},  # per card
    {"item_name": "Flyers",                           "category": "product",      "unit_price": 0.15},  # per flyer
    {"item_name": "Party streamers",                  "category": "product",      "unit_price": 0.05},  # per roll
    {"item_name": "Decorative adhesive tape (washi tape)", "category": "product", "unit_price": 0.20},  # per roll
    {"item_name": "Paper party bags",                 "category": "product",      "unit_price": 0.25},  # per bag
    {"item_name": "Name tags with lanyards",          "category": "product",      "unit_price": 0.75},  # per tag
    {"item_name": "Presentation folders",             "category": "product",      "unit_price": 0.50},  # per folder

    # Large-format items (priced per unit)
    {"item_name": "Large poster paper (24x36 inches)", "category": "large_format", "unit_price": 1.00},
    {"item_name": "Rolls of banner paper (36-inch width)", "category": "large_format", "unit_price": 2.50},

    # Specialty papers
    {"item_name": "100 lb cover stock",               "category": "specialty",    "unit_price": 0.50},
    {"item_name": "80 lb text paper",                 "category": "specialty",    "unit_price": 0.40},
    {"item_name": "250 gsm cardstock",                "category": "specialty",    "unit_price": 0.30},
    {"item_name": "220 gsm poster paper",             "category": "specialty",    "unit_price": 0.35},
]

# Given below are some utility functions you can use to implement your multi-agent system

def generate_sample_inventory(paper_supplies: list, coverage: float = 0.4, seed: int = 137) -> pd.DataFrame:
    """
    Generate inventory for exactly a specified percentage of items from the full paper supply list.

    This function randomly selects exactly `coverage` × N items from the `paper_supplies` list,
    and assigns each selected item:
    - a random stock quantity between 200 and 800,
    - a minimum stock level between 50 and 150.

    The random seed ensures reproducibility of selection and stock levels.

    Args:
        paper_supplies (list): A list of dictionaries, each representing a paper item with
                               keys 'item_name', 'category', and 'unit_price'.
        coverage (float, optional): Fraction of items to include in the inventory (default is 0.4, or 40%).
        seed (int, optional): Random seed for reproducibility (default is 137).

    Returns:
        pd.DataFrame: A DataFrame with the selected items and assigned inventory values, including:
                      - item_name
                      - category
                      - unit_price
                      - current_stock
                      - min_stock_level
    """
    # Ensure reproducible random output
    np.random.seed(seed)

    # Calculate number of items to include based on coverage
    num_items = int(len(paper_supplies) * coverage)

    # Randomly select item indices without replacement
    selected_indices = np.random.choice(
        range(len(paper_supplies)),
        size=num_items,
        replace=False
    )

    # Extract selected items from paper_supplies list
    selected_items = [paper_supplies[i] for i in selected_indices]

    # Construct inventory records
    inventory = []
    for item in selected_items:
        inventory.append({
            "item_name": item["item_name"],
            "category": item["category"],
            "unit_price": item["unit_price"],
            "current_stock": np.random.randint(200, 800),  # Realistic stock range
            "min_stock_level": np.random.randint(50, 150)  # Reasonable threshold for reordering
        })

    # Return inventory as a pandas DataFrame
    return pd.DataFrame(inventory)

def init_database(db_engine: Engine, seed: int = 137) -> Engine:    
    """
    Set up the Munder Difflin database with all required tables and initial records.

    This function performs the following tasks:
    - Creates the 'transactions' table for logging stock orders and sales
    - Loads customer inquiries from 'quote_requests.csv' into a 'quote_requests' table
    - Loads previous quotes from 'quotes.csv' into a 'quotes' table, extracting useful metadata
    - Generates a random subset of paper inventory using `generate_sample_inventory`
    - Inserts initial financial records including available cash and starting stock levels

    Args:
        db_engine (Engine): A SQLAlchemy engine connected to the SQLite database.
        seed (int, optional): A random seed used to control reproducibility of inventory stock levels.
                              Default is 137.

    Returns:
        Engine: The same SQLAlchemy engine, after initializing all necessary tables and records.

    Raises:
        Exception: If an error occurs during setup, the exception is printed and raised.
    """
    try:
        # ----------------------------
        # 1. Create an empty 'transactions' table schema
        # ----------------------------
        transactions_schema = pd.DataFrame({
            "id": [],
            "item_name": [],
            "transaction_type": [],  # 'stock_orders' or 'sales'
            "units": [],             # Quantity involved
            "price": [],             # Total price for the transaction
            "transaction_date": [],  # ISO-formatted date
        })
        transactions_schema.to_sql("transactions", db_engine, if_exists="replace", index=False)

        # Set a consistent starting date
        initial_date = datetime(2025, 1, 1).isoformat()

        # ----------------------------
        # 2. Load and initialize 'quote_requests' table
        # ----------------------------
        quote_requests_df = pd.read_csv("quote_requests.csv")
        quote_requests_df["id"] = range(1, len(quote_requests_df) + 1)
        quote_requests_df.to_sql("quote_requests", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 3. Load and transform 'quotes' table
        # ----------------------------
        quotes_df = pd.read_csv("quotes.csv")
        quotes_df["request_id"] = range(1, len(quotes_df) + 1)
        quotes_df["order_date"] = initial_date

        # Unpack metadata fields (job_type, order_size, event_type) if present
        if "request_metadata" in quotes_df.columns:
            quotes_df["request_metadata"] = quotes_df["request_metadata"].apply(
                lambda x: ast.literal_eval(x) if isinstance(x, str) else x
            )
            quotes_df["job_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("job_type", ""))
            quotes_df["order_size"] = quotes_df["request_metadata"].apply(lambda x: x.get("order_size", ""))
            quotes_df["event_type"] = quotes_df["request_metadata"].apply(lambda x: x.get("event_type", ""))

        # Retain only relevant columns
        quotes_df = quotes_df[[
            "request_id",
            "total_amount",
            "quote_explanation",
            "order_date",
            "job_type",
            "order_size",
            "event_type"
        ]]
        quotes_df.to_sql("quotes", db_engine, if_exists="replace", index=False)

        # ----------------------------
        # 4. Generate inventory and seed stock
        # ----------------------------
        inventory_df = generate_sample_inventory(paper_supplies, seed=seed)

        # Seed initial transactions
        initial_transactions = []

        # Add a starting cash balance via a dummy sales transaction
        initial_transactions.append({
            "item_name": None,
            "transaction_type": "sales",
            "units": None,
            "price": 50000.0,
            "transaction_date": initial_date,
        })

        # Add one stock order transaction per inventory item
        for _, item in inventory_df.iterrows():
            initial_transactions.append({
                "item_name": item["item_name"],
                "transaction_type": "stock_orders",
                "units": item["current_stock"],
                "price": item["current_stock"] * item["unit_price"],
                "transaction_date": initial_date,
            })

        # Commit transactions to database
        pd.DataFrame(initial_transactions).to_sql("transactions", db_engine, if_exists="append", index=False)

        # Save the inventory reference table
        inventory_df.to_sql("inventory", db_engine, if_exists="replace", index=False)

        return db_engine

    except Exception as e:
        print(f"Error initializing database: {e}")
        raise

def create_transaction(
    item_name: str,
    transaction_type: str,
    quantity: int,
    price: float,
    date: Union[str, datetime],
) -> int:
    """
    This function records a transaction of type 'stock_orders' or 'sales' with a specified
    item name, quantity, total price, and transaction date into the 'transactions' table of the database.

    Args:
        item_name (str): The name of the item involved in the transaction.
        transaction_type (str): Either 'stock_orders' or 'sales'.
        quantity (int): Number of units involved in the transaction.
        price (float): Total price of the transaction.
        date (str or datetime): Date of the transaction in ISO 8601 format.

    Returns:
        int: The ID of the newly inserted transaction.

    Raises:
        ValueError: If `transaction_type` is not 'stock_orders' or 'sales'.
        Exception: For other database or execution errors.
    """
    try:
        # Convert datetime to ISO string if necessary
        date_str = date.isoformat() if isinstance(date, datetime) else date

        # Validate transaction type
        if transaction_type not in {"stock_orders", "sales"}:
            raise ValueError("Transaction type must be 'stock_orders' or 'sales'")

        # Prepare transaction record as a single-row DataFrame
        transaction = pd.DataFrame([{
            "item_name": item_name,
            "transaction_type": transaction_type,
            "units": quantity,
            "price": price,
            "transaction_date": date_str,
        }])

        # Insert the record into the database
        transaction.to_sql("transactions", db_engine, if_exists="append", index=False)

        # Fetch and return the ID of the inserted row
        result = pd.read_sql("SELECT last_insert_rowid() as id", db_engine)
        return int(result.iloc[0]["id"])

    except Exception as e:
        print(f"Error creating transaction: {e}")
        raise

def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """
    Retrieve a snapshot of available inventory as of a specific date.

    This function calculates the net quantity of each item by summing 
    all stock orders and subtracting all sales up to and including the given date.

    Only items with positive stock are included in the result.

    Args:
        as_of_date (str): ISO-formatted date string (YYYY-MM-DD) representing the inventory cutoff.

    Returns:
        Dict[str, int]: A dictionary mapping item names to their current stock levels.
    """
    # SQL query to compute stock levels per item as of the given date
    query = """
        SELECT
            item_name,
            SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END) as stock
        FROM transactions
        WHERE item_name IS NOT NULL
        AND transaction_date <= :as_of_date
        GROUP BY item_name
        HAVING stock > 0
    """

    # Execute the query with the date parameter
    result = pd.read_sql(query, db_engine, params={"as_of_date": as_of_date})

    # Convert the result into a dictionary {item_name: stock}
    return dict(zip(result["item_name"], result["stock"]))

def get_stock_level(item_name: str, as_of_date: Union[str, datetime]) -> pd.DataFrame:
    """
    Retrieve the stock level of a specific item as of a given date.

    This function calculates the net stock by summing all 'stock_orders' and 
    subtracting all 'sales' transactions for the specified item up to the given date.

    Args:
        item_name (str): The name of the item to look up.
        as_of_date (str or datetime): The cutoff date (inclusive) for calculating stock.

    Returns:
        pd.DataFrame: A single-row DataFrame with columns 'item_name' and 'current_stock'.
    """
    # Convert date to ISO string format if it's a datetime object
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # SQL query to compute net stock level for the item
    stock_query = """
        SELECT
            item_name,
            COALESCE(SUM(CASE
                WHEN transaction_type = 'stock_orders' THEN units
                WHEN transaction_type = 'sales' THEN -units
                ELSE 0
            END), 0) AS current_stock
        FROM transactions
        WHERE item_name = :item_name
        AND transaction_date <= :as_of_date
    """

    # Execute query and return result as a DataFrame
    return pd.read_sql(
        stock_query,
        db_engine,
        params={"item_name": item_name, "as_of_date": as_of_date},
    )

def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """
    Estimate the supplier delivery date based on the requested order quantity and a starting date.

    Delivery lead time increases with order size:
        - ≤10 units: same day
        - 11–100 units: 1 day
        - 101–1000 units: 4 days
        - >1000 units: 7 days

    Args:
        input_date_str (str): The starting date in ISO format (YYYY-MM-DD).
        quantity (int): The number of units in the order.

    Returns:
        str: Estimated delivery date in ISO format (YYYY-MM-DD).
    """
    # Debug log (comment out in production if needed)
    print(f"FUNC (get_supplier_delivery_date): Calculating for qty {quantity} from date string '{input_date_str}'")

    # Attempt to parse the input date
    try:
        input_date_dt = datetime.fromisoformat(input_date_str.split("T")[0])
    except (ValueError, TypeError):
        # Fallback to current date on format error
        print(f"WARN (get_supplier_delivery_date): Invalid date format '{input_date_str}', using today as base.")
        input_date_dt = datetime.now()

    # Determine delivery delay based on quantity
    if quantity <= 10:
        days = 0
    elif quantity <= 100:
        days = 1
    elif quantity <= 1000:
        days = 4
    else:
        days = 7

    # Add delivery days to the starting date
    delivery_date_dt = input_date_dt + timedelta(days=days)

    # Return formatted delivery date
    return delivery_date_dt.strftime("%Y-%m-%d")

def get_cash_balance(as_of_date: Union[str, datetime]) -> float:
    """
    Calculate the current cash balance as of a specified date.

    The balance is computed by subtracting total stock purchase costs ('stock_orders')
    from total revenue ('sales') recorded in the transactions table up to the given date.

    Args:
        as_of_date (str or datetime): The cutoff date (inclusive) in ISO format or as a datetime object.

    Returns:
        float: Net cash balance as of the given date. Returns 0.0 if no transactions exist or an error occurs.
    """
    try:
        # Convert date to ISO format if it's a datetime object
        if isinstance(as_of_date, datetime):
            as_of_date = as_of_date.isoformat()

        # Query all transactions on or before the specified date
        transactions = pd.read_sql(
            "SELECT * FROM transactions WHERE transaction_date <= :as_of_date",
            db_engine,
            params={"as_of_date": as_of_date},
        )

        # Compute the difference between sales and stock purchases
        if not transactions.empty:
            total_sales = transactions.loc[transactions["transaction_type"] == "sales", "price"].sum()
            total_purchases = transactions.loc[transactions["transaction_type"] == "stock_orders", "price"].sum()
            return float(total_sales - total_purchases)

        return 0.0

    except Exception as e:
        print(f"Error getting cash balance: {e}")
        return 0.0


def generate_financial_report(as_of_date: Union[str, datetime]) -> Dict:
    """
    Generate a complete financial report for the company as of a specific date.

    This includes:
    - Cash balance
    - Inventory valuation
    - Combined asset total
    - Itemized inventory breakdown
    - Top 5 best-selling products

    Args:
        as_of_date (str or datetime): The date (inclusive) for which to generate the report.

    Returns:
        Dict: A dictionary containing the financial report fields:
            - 'as_of_date': The date of the report
            - 'cash_balance': Total cash available
            - 'inventory_value': Total value of inventory
            - 'total_assets': Combined cash and inventory value
            - 'inventory_summary': List of items with stock and valuation details
            - 'top_selling_products': List of top 5 products by revenue
    """
    # Normalize date input
    if isinstance(as_of_date, datetime):
        as_of_date = as_of_date.isoformat()

    # Get current cash balance
    cash = get_cash_balance(as_of_date)

    # Get current inventory snapshot
    inventory_df = pd.read_sql("SELECT * FROM inventory", db_engine)
    inventory_value = 0.0
    inventory_summary = []

    # Compute total inventory value and summary by item
    for _, item in inventory_df.iterrows():
        stock_info = get_stock_level(item["item_name"], as_of_date)
        stock = stock_info["current_stock"].iloc[0]
        item_value = stock * item["unit_price"]
        inventory_value += item_value

        inventory_summary.append({
            "item_name": item["item_name"],
            "stock": stock,
            "unit_price": item["unit_price"],
            "value": item_value,
        })

    # Identify top-selling products by revenue
    top_sales_query = """
        SELECT item_name, SUM(units) as total_units, SUM(price) as total_revenue
        FROM transactions
        WHERE transaction_type = 'sales' AND transaction_date <= :date
        GROUP BY item_name
        ORDER BY total_revenue DESC
        LIMIT 5
    """
    top_sales = pd.read_sql(top_sales_query, db_engine, params={"date": as_of_date})
    top_selling_products = top_sales.to_dict(orient="records")

    return {
        "as_of_date": as_of_date,
        "cash_balance": cash,
        "inventory_value": inventory_value,
        "total_assets": cash + inventory_value,
        "inventory_summary": inventory_summary,
        "top_selling_products": top_selling_products,
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """
    Retrieve a list of historical quotes that match any of the provided search terms.

    The function searches both the original customer request (from `quote_requests`) and
    the explanation for the quote (from `quotes`) for each keyword. Results are sorted by
    most recent order date and limited by the `limit` parameter.

    Args:
        search_terms (List[str]): List of terms to match against customer requests and explanations.
        limit (int, optional): Maximum number of quote records to return. Default is 5.

    Returns:
        List[Dict]: A list of matching quotes, each represented as a dictionary with fields:
            - original_request
            - total_amount
            - quote_explanation
            - job_type
            - order_size
            - event_type
            - order_date
    """
    conditions = []
    params = {}

    # Build SQL WHERE clause using LIKE filters for each search term
    for i, term in enumerate(search_terms):
        param_name = f"term_{i}"
        conditions.append(
            f"(LOWER(qr.response) LIKE :{param_name} OR "
            f"LOWER(q.quote_explanation) LIKE :{param_name})"
        )
        params[param_name] = f"%{term.lower()}%"

    # Combine conditions; fallback to always-true if no terms provided
    where_clause = " AND ".join(conditions) if conditions else "1=1"

    # Final SQL query to join quotes with quote_requests
    query = f"""
        SELECT
            qr.response AS original_request,
            q.total_amount,
            q.quote_explanation,
            q.job_type,
            q.order_size,
            q.event_type,
            q.order_date
        FROM quotes q
        JOIN quote_requests qr ON q.request_id = qr.id
        WHERE {where_clause}
        ORDER BY q.order_date DESC
        LIMIT {limit}
    """

    # Execute parameterized query
    with db_engine.connect() as conn:
        result = conn.execute(text(query), params)
        return [dict(row._mapping) for row in result]

########################
########################
########################
# YOUR MULTI AGENT STARTS HERE
########################
########################
########################


# Set up and load your env parameters and instantiate your model.

dotenv.load_dotenv()

MODEL_ID = "gpt-6-luna"
API_BASE = "https://openai.vocareum.com/v1"

# Business rules. These are assumptions: the project gives no supplier price list
# and no discount table. If restocks cost the full list price, every discounted sale
# that needs a restock would lose money, so we assume a supplier price below it.
# Most past quotes that state a percentage use 10%, so that is the top discount.
SUPPLIER_COST_RATIO = 0.75  # share of the list price that we pay suppliers
BULK_DISCOUNT_TIERS = [(1000, 0.10), (100, 0.05)]  # (minimum units in the order, discount)

# Everyday words that customers use for catalog items, for match_item.
ITEM_SYNONYMS = {
    "printer": "copy", "printing": "copy", "streamer": "streamers", "colorful": "colored",
    "heavy": "heavyweight", "napkin": "napkins", "posters": "poster", "cups": "cup", "plates": "plate",
    "plain": "copy", "cardstocks": "cardstock", "envelope": "envelopes", "flyer": "flyers",
}
UNITS_PER_MEASURE = {"sheet": 1, "item": 1, "ream": 500}
ALL_DATES = "9999-12-31"  # cutoff that includes restocks still on their way

CATALOG = {item["item_name"]: item for item in paper_supplies}

# The shared order record. Quotes are kept here, in code, so that the prices a
# customer is charged are the calculated ones and not numbers retyped by a model.
order_record = {"request_date": None, "checked": {}, "quotes": {}, "refused": {}, "reminded": False}


class NoStopOpenAIServerModel(OpenAIServerModel):
    """OpenAI-compatible model that never sends `stop`, which gpt-6-luna rejects."""

    def _prepare_completion_kwargs(self, *args, **kwargs):
        completion_kwargs = super()._prepare_completion_kwargs(*args, **kwargs)
        completion_kwargs.pop("stop", None)
        return completion_kwargs


def build_model() -> NoStopOpenAIServerModel:
    """Create the course model from the key in the .env file."""
    api_key = os.getenv("UDACITY_OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("UDACITY_OPENAI_API_KEY is not set. Add it to a .env file in this folder.")
    return NoStopOpenAIServerModel(
        model_id=MODEL_ID,
        api_base=API_BASE,
        api_key=api_key,
        extra_body={"reasoning_effort": "none"},
    )


"""Set up tools for your agents to use, these should be methods that combine the database functions above
 and apply criteria to them to ensure that the flow of the system is correct."""


# Helpers shared by the tools (not visible to the agents)

def start_order_record(request_date: str = None) -> None:
    """Clear the shared order record before a new customer request."""
    order_record["request_date"] = request_date
    order_record["checked"] = {}  # item name -> list of (units, can it be delivered in time)
    order_record["quotes"] = {}
    order_record["refused"] = {}  # item name -> reason it cannot be delivered
    order_record["reminded"] = False  # whether the Order Desk was already asked to finish the order


def validate_item(item_name: str) -> None:
    """Raise a helpful error unless `item_name` is an exact catalog name."""
    if item_name not in CATALOG:
        close = difflib.get_close_matches(item_name, CATALOG, n=3, cutoff=0.4)
        raise ValueError(f"'{item_name}' is not an exact catalog name. Closest names: {close or 'none'}.")


def validate_quantity(quantity: int) -> None:
    """Raise unless `quantity` is a positive whole number."""
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity <= 0:
        raise ValueError("Quantity must be a positive whole number of units.")


def convert_to_units(quantity: int, measure: str) -> int:
    """Convert a quantity in the customer's measure to catalog units (one sheet or one item)."""
    validate_quantity(quantity)
    if measure not in UNITS_PER_MEASURE:
        raise ValueError(f"measure must be one of {list(UNITS_PER_MEASURE)} or 'pack'.")
    return quantity * UNITS_PER_MEASURE[measure]


def validate_request_date(request_date: str) -> None:
    """Raise unless the date is YYYY-MM-DD and matches the request being handled."""
    datetime.strptime(request_date, "%Y-%m-%d")
    expected = order_record["request_date"]
    if expected and request_date != expected:
        raise ValueError(f"request_date must be {expected}, the date of this customer request.")


def validate_need_by_date(need_by_date: str) -> None:
    """Raise unless the date is YYYY-MM-DD, or empty when the customer gave none."""
    if need_by_date:
        datetime.strptime(need_by_date, "%Y-%m-%d")


def units_in_stock(item_name: str, as_of_date: str) -> int:
    """Units of an item in stock on a date."""
    return int(get_stock_level(item_name, as_of_date)["current_stock"].iloc[0])


def plan_line(item_name: str, quantity: int, request_date: str, need_by_date: str) -> Dict:
    """Decide how one order line can be filled, without changing any data.

    Units in stock are delivered on the request date. If there are too few, the
    shortfall is ordered from the supplier and the whole line waits for it.

    Returns:
        Dict: status ('in_stock', 'restock' or 'not_possible'), units_to_order and delivery_date.
    """
    shortfall = max(0, quantity - units_in_stock(item_name, request_date))
    delivery_date = get_supplier_delivery_date(request_date, shortfall) if shortfall else request_date
    if need_by_date and delivery_date > need_by_date:
        status = "not_possible"
    else:
        status = "restock" if shortfall else "in_stock"
    return {"status": status, "units_to_order": shortfall, "delivery_date": delivery_date}


def supplier_cost(item_name: str, units: int) -> float:
    """What we pay a supplier for `units` of an item."""
    return round(units * CATALOG[item_name]["unit_price"] * SUPPLIER_COST_RATIO, 2)


def refuse_late_line(item_name: str, quantity: int, delivery_date: str, need_by_date: str) -> str:
    """Remember why a line cannot be filled, and return the reason for the customer."""
    reason = (
        f"{quantity} units could arrive on {delivery_date} at the earliest, "
        f"which is after the requested date of {need_by_date}"
    )
    order_record["refused"][item_name] = reason
    return reason


def deliverable_items() -> Dict[str, List[int]]:
    """Items, with units, that the inventory check found can be delivered in time."""
    return {
        item: [units for units, deliverable in checks if deliverable]
        for item, checks in order_record["checked"].items()
        if any(deliverable for _, deliverable in checks)
    }


def merge_order_lines(items: List[Dict]) -> Dict[str, int]:
    """Validate order lines and add up repeated items, so each is checked against stock once."""
    if not items:
        raise ValueError("Give at least one order line.")
    quantities = {}
    for line in items:
        validate_item(line.get("item_name", ""))
        validate_quantity(line.get("quantity"))
        checked = [units for units, _ in order_record["checked"].get(line["item_name"], [])]
        if line["quantity"] not in checked:
            raise ValueError(
                f"{line['item_name']}: the inventory check covered {checked or 'no'} units, "
                f"not {line['quantity']}. Use the units from the inventory check."
            )
        quantities[line["item_name"]] = quantities.get(line["item_name"], 0) + line["quantity"]
    return quantities


def bulk_discount(total_units: int) -> tuple:
    """Return the discount rate for an order and a sentence that explains it.

    Every quote mentions the bulk discount: the one applied, or where the first one starts.
    """
    for minimum, rate in BULK_DISCOUNT_TIERS:
        if total_units >= minimum:
            return rate, f"{rate:.0%} bulk discount applied, because the order has {minimum:,} units or more"
    minimum, rate = BULK_DISCOUNT_TIERS[-1]
    return 0.0, f"No bulk discount yet. A {rate:.0%} discount starts at {minimum} units in one order"


def buy_from_supplier(item_name: str, units: int, transaction_date: str) -> bool:
    """Record a supplier order if cash covers it. Returns whether it was placed."""
    cost = supplier_cost(item_name, units)
    # ALL_DATES also subtracts top-ups that are on their way but not yet paid for.
    if cost > get_cash_balance(ALL_DATES):
        return False
    create_transaction(item_name, "stock_orders", units, cost, transaction_date)
    return True


def buy_shortfalls(quote: Dict) -> List[str]:
    """Buy the units a quote is short of.

    The shortfall is bought and sold on the request date. The customer is promised
    the supplier's delivery date.
    """
    actions = []
    for line in quote["lines"]:
        item = line["item_name"]
        plan = plan_line(item, line["quantity"], quote["request_date"], quote["need_by_date"])
        units = plan["units_to_order"]
        if units and buy_from_supplier(item, units, quote["request_date"]):
            actions.append(f"{item}: ordered {units} units for this order.")
        elif units:
            actions.append(f"{item}: could not secure {units} units from the supplier.")
    return actions


def buy_top_ups(quote: Dict) -> List[str]:
    """Order enough to bring items back to their minimum level after the sale.

    A top-up is dated on its arrival, so nobody can sell those units before they arrive.
    Items outside the inventory table have no minimum level and are bought per order.
    """
    today = quote["request_date"]
    inventory = pd.read_sql("SELECT item_name, min_stock_level FROM inventory", db_engine)
    minimums = dict(zip(inventory["item_name"], inventory["min_stock_level"]))
    actions = []
    for line in quote["lines"]:
        item = line["item_name"]
        if item not in minimums or units_in_stock(item, today) < line["quantity"]:
            continue
        left_after_sale = units_in_stock(item, ALL_DATES) - line["quantity"]
        units = int(minimums[item]) - left_after_sale
        if units <= 0:
            continue
        arrival = get_supplier_delivery_date(today, units)
        if buy_from_supplier(item, units, arrival):
            actions.append(f"{item}: topped up to its minimum with {units} units, arriving {arrival}.")
    return actions


def get_quote(quote_id: str) -> Dict:
    """Fetch a quote from the shared order record."""
    if quote_id not in order_record["quotes"]:
        raise ValueError(f"Unknown quote '{quote_id}'. Known quotes: {list(order_record['quotes'])}.")
    return order_record["quotes"][quote_id]


# Tools for inventory agent

@tool
def match_item(description: str) -> str:
    """Find the catalog items closest to a customer's wording, best match first.

    An empty result means that the product is not sold.

    Args:
        description: The customer's wording for one item, such as "heavy cardstock (white)".
    """
    def words_of(value):
        words = re.findall(r"[a-z0-9]+", value.lower())
        return {ITEM_SYNONYMS.get(word, word) for word in words}

    # "paper" is in most names, so sharing only that word or a filler word is not a match.
    wanted = words_of(description) - {"paper", "of", "with", "for", "and", "in"}

    def score(name):
        similarity = difflib.SequenceMatcher(None, description.lower(), name.lower()).ratio()
        return len(wanted & words_of(name)) + similarity

    candidates = [name for name in CATALOG if wanted & words_of(name)]
    if not candidates:
        return "No catalog item matches. Report this product as not sold."
    best = sorted(candidates, key=score, reverse=True)[:6]
    return json.dumps([{"item_name": name, "unit_price": CATALOG[name]["unit_price"]} for name in best])


@tool
def list_inventory(request_date: str) -> str:
    """List every item in stock on a date, with its units. Items not listed have no stock.

    Args:
        request_date: Date of the customer request, YYYY-MM-DD.
    """
    validate_request_date(request_date)
    stock = get_all_inventory(request_date)
    return json.dumps({name: int(units) for name, units in stock.items()})


@tool
def check_stock(item_name: str, quantity: int, measure: str, request_date: str, need_by_date: str) -> str:
    """Check whether a quantity of one item can be delivered by the need-by date.

    Args:
        item_name: Exact catalog name.
        quantity: The number the customer wrote, without converting it.
        measure: What the customer counts in: "sheet", "ream", "item" (one plate, roll, card, flyer)
            or "pack" (packets, packs and boxes).
        request_date: Date of the customer request, YYYY-MM-DD.
        need_by_date: Date the customer needs delivery, YYYY-MM-DD, or an empty string if none was given.
    """
    validate_item(item_name)
    validate_request_date(request_date)
    validate_need_by_date(need_by_date)
    if measure == "pack":
        reason = "We sell this item singly and need to know how many are in each pack"
        order_record["refused"][item_name] = reason
        return json.dumps({"item_name": item_name, "status": "not_possible", "reason": reason})
    quantity = convert_to_units(quantity, measure)
    stock = get_stock_level(item_name, request_date)
    plan = plan_line(item_name, quantity, request_date, need_by_date)
    result = {
        "item_name": item_name,
        "units_needed": quantity,
        "units_in_stock": int(stock["current_stock"].iloc[0]),
        **plan,
    }
    deliverable = plan["status"] != "not_possible"
    order_record["checked"].setdefault(item_name, []).append((quantity, deliverable))
    if not deliverable:
        result["reason"] = refuse_late_line(item_name, quantity, plan["delivery_date"], need_by_date)
    return json.dumps(result)


@tool
def get_delivery_date(quantity: int, request_date: str) -> str:
    """Estimate when a new supplier order placed on the request date would arrive.

    Args:
        quantity: Units to order from the supplier.
        request_date: Date the supplier order is placed, YYYY-MM-DD.
    """
    validate_quantity(quantity)
    validate_request_date(request_date)
    return get_supplier_delivery_date(request_date, quantity)


@tool
def check_cash(item_name: str, quantity: int) -> str:
    """Check whether the company can pay for a supplier order. Internal information only.

    Args:
        item_name: Exact catalog name.
        quantity: Units to order from the supplier.
    """
    validate_item(item_name)
    validate_quantity(quantity)
    # ALL_DATES also subtracts top-ups that are on their way but not yet paid for.
    cash = get_cash_balance(ALL_DATES)
    return "Affordable" if supplier_cost(item_name, quantity) <= cash else "Not affordable"


@tool
def order_restock(quote_id: str) -> str:
    """Buy the units that a quote is short of, and top stocked items back up to their minimum level.

    Safe to call for any quote: it buys nothing when nothing is needed, and it works once per quote.

    Args:
        quote_id: The quote id returned by price_order, such as Q1.
    """
    quote = get_quote(quote_id)
    if quote["restocked"]:
        return f"Restocking for {quote_id} was already done."
    quote["restocked"] = True

    # Customer orders come before top-ups in their claim on cash.
    actions = buy_shortfalls(quote) + buy_top_ups(quote)
    return "\n".join(actions) or "No restocking was needed."


# Tools for quoting agent

@tool
def search_past_quotes(search_terms: list[str]) -> str:
    """Find earlier quotes for similar orders, to use as a reference for tone and discount.

    Args:
        search_terms: One to three short keywords, such as an item or event, for example ["cardstock", "ceremony"].
    """
    matches = search_quote_history(search_terms, limit=3)
    if not matches:
        # The starter search needs every term to match, so fall back to one term at a time.
        for term in search_terms:
            matches = search_quote_history([term], limit=3)
            if matches:
                break
    return json.dumps([
        {key: match[key] for key in ("original_request", "total_amount", "quote_explanation", "order_size")}
        for match in matches
    ]) if matches else "No similar quotes found."


@tool
def price_order(items: list[dict], request_date: str, need_by_date: str) -> str:
    """Calculate a quote with the bulk discount and save it under a quote id.

    Lines that cannot be delivered by the need-by date are left out and listed as not_quoted.

    Args:
        items: Order lines, each like {"item_name": "A4 paper", "quantity": 500}, with exact catalog names
            and the units_needed from the inventory check.
        request_date: Date of the customer request, YYYY-MM-DD.
        need_by_date: Date the customer needs delivery, YYYY-MM-DD, or an empty string if none was given.
    """
    validate_request_date(request_date)
    validate_need_by_date(need_by_date)
    lines, not_quoted = [], []
    for item, quantity in merge_order_lines(items).items():
        plan = plan_line(item, quantity, request_date, need_by_date)
        if plan["status"] == "not_possible":
            not_quoted.append({
                "item_name": item,
                "quantity": quantity,
                "reason": refuse_late_line(item, quantity, plan["delivery_date"], need_by_date),
            })
        else:
            lines.append({"item_name": item, "quantity": quantity, "delivery_date": plan["delivery_date"]})

    if not lines:
        return json.dumps({"quote_id": None, "lines": [], "not_quoted": not_quoted})

    total_units = sum(line["quantity"] for line in lines)
    discount, discount_note = bulk_discount(total_units)
    for line in lines:
        line["unit_price"] = CATALOG[line["item_name"]]["unit_price"]
        line["line_total"] = round(line["quantity"] * line["unit_price"] * (1 - discount), 2)

    quote_id = f"Q{len(order_record['quotes']) + 1}"
    order_record["quotes"][quote_id] = {
        "request_date": request_date,
        "need_by_date": need_by_date,
        "lines": lines,
        "discount_note": discount_note,
        "restocked": False,
        "booked": None,
    }
    return json.dumps({
        "quote_id": quote_id,
        "lines": lines,
        "total_units": total_units,
        "list_price_total": round(sum(line["quantity"] * line["unit_price"] for line in lines), 2),
        "bulk_discount": f"{discount:.0%}",
        "discount_note": discount_note,
        "total": round(sum(line["line_total"] for line in lines), 2),
        "not_quoted": not_quoted,
    })


# Tools for ordering agent

@tool
def record_sale(quote_id: str) -> str:
    """Book every line of a quote as a sale at the quoted price, after rechecking stock.

    Args:
        quote_id: The quote id returned by price_order, such as Q1.
    """
    quote = get_quote(quote_id)
    if quote["booked"] is not None:
        return f"{quote_id} is already booked. Do not book it again."
    if any(other["booked"] for other in order_record["quotes"].values()):
        raise ValueError("Another quote for this customer request is already booked.")

    if not quote["restocked"]:
        raise ValueError(f"The inventory agent must restock for {quote_id} before it can be booked.")

    booked, not_booked = [], []
    for line in quote["lines"]:
        if units_in_stock(line["item_name"], quote["request_date"]) < line["quantity"]:
            not_booked.append({"item_name": line["item_name"], "reason": "stock could not be secured"})
            continue
        create_transaction(
            line["item_name"], "sales", line["quantity"], line["line_total"], quote["request_date"]
        )
        booked.append(line)

    if booked:
        quote["booked"] = booked
    return json.dumps({
        "quote_id": quote_id,
        "booked": booked,
        "total_charged": round(sum(line["line_total"] for line in booked), 2),
        "not_booked": not_booked,
    })


@tool
def finance_report(request_date: str) -> str:
    """Summarize cash and stock value after booking. Internal information only.

    Args:
        request_date: Date of the customer request, YYYY-MM-DD.
    """
    validate_request_date(request_date)
    report = generate_financial_report(request_date)
    return json.dumps({
        key: round(float(report[key]), 2) for key in ("cash_balance", "inventory_value", "total_assets")
    })


# Set up your agents and create an orchestration agent that will manage them.

INVENTORY_INSTRUCTIONS = """You are the inventory specialist of the Munder Difflin paper company.

When asked to check an order:
1. Call match_item for each item the customer describes and pick the exact catalog name.
   - Match on the product. Ignore color, and treat a size as covered when the catalog item names no size
     (A3 matte paper is "Matte paper"). Plain printer or copy paper is "A4 paper" when A4 is asked for,
     otherwise "Standard copy paper".
   - If several items fit, choose the closest one yourself and say which. Do not ask the customer.
   - If match_item finds nothing, or only a different product, report the item as "not sold". Do not
     check stock for a substitute.
2. Call check_stock once for each matched item, with the customer's own number and measure. The tool
   converts reams to sheets.
3. Report each line with the customer's wording, exact catalog name, units_needed, status, delivery date
   and any reason.

When asked to restock for a quote id, call order_restock with that id and report the result.
For a general question about what is in stock, call list_inventory.
Use get_delivery_date and check_cash only for questions about a possible supplier order."""

QUOTE_INSTRUCTIONS = """You are the quote specialist of the Munder Difflin paper company.

1. Call search_past_quotes with one to three keywords from the order.
2. Call price_order once, with every line you were given, the request date and the need-by date.
3. Report the quote id, each line with units, unit price and line total, the discount_note, the total,
   the delivery dates and any not_quoted lines with their reasons. Add one or two friendly sentences
   that explain the bulk discount, in the style of the past quotes.

Use only the numbers from price_order. Never calculate or change a price yourself."""

FULFILLMENT_INSTRUCTIONS = """You are the fulfillment specialist of the Munder Difflin paper company.

1. Call record_sale once with the quote id you were given. It rechecks stock itself.
2. Call finance_report to confirm the books after the sale.
3. Report the booked lines, the total charged, the delivery dates and any line that was not booked with its reason.
   Leave the finance figures out of your report.

Report a sale only if record_sale confirms it."""

ORDER_DESK_INSTRUCTIONS = """You run the order desk of the Munder Difflin paper company. You coordinate three
specialists and write the reply to the customer. The specialists cannot see the customer's message or each
other's reports, so put everything they need in the task: items, quantities, request date and need-by date as YYYY-MM-DD.
Give the inventory agent the customer's own quantities and measures, such as "500 reams" or "50 packets".
Give the quote agent the units_needed that the inventory agent reported.

For an order, work through these steps in sequence, one specialist at a time:
1. inventory_agent: check every requested item.
2. quote_agent: price only the lines that are in_stock or restock. Pass exact catalog names and units.
3. inventory_agent: restock for the quote id. Do this for every quote.
4. fulfillment_agent: book the quote id.
5. final_answer: the reply to the customer.

A customer who places an order has accepted our list prices less the bulk discount, so book it without asking.
Customers cannot answer questions. Never ask them to confirm or choose. Book what can be filled and explain the rest.
If no line can be filled, skip steps 2 to 4. If the customer asks only about stock, use step 1 and reply.
If the customer asks only for a quote, use steps 1 and 2 and reply without booking.

The reply is plain text without Markdown. Include each booked item with units, price and delivery date, the total, and the
discount and why it applies, or the quantity at which a discount starts. For each item that was not filled, give the reason and, where possible, the earliest
delivery date. If a size, color or material could not be matched, say so in one
short sentence for the whole order. Never mention cash balances, supplier costs,
margins, stock values, quote ids, internal steps or errors or the names of agents and tools."""


def check_quote_was_made(final_answer: str, memory, agent=None) -> bool:
    """Reject the quote agent's answer if a line can be delivered but no quote was saved."""
    if order_record["quotes"] or not deliverable_items():
        return True
    raise ValueError(f"No quote was saved. Call price_order for: {deliverable_items()}.")


def check_order_was_finished(final_answer: str, memory, agent=None) -> bool:
    """Send the Order Desk back once if lines can be delivered but nothing was booked.

    This happens only once per request, because a customer may want only a quote or stock information.
    """
    booked = any(quote["booked"] for quote in order_record["quotes"].values())
    if booked or order_record["reminded"] or not deliverable_items():
        return True
    order_record["reminded"] = True
    raise ValueError(
        f"Nothing is booked, but these items can be delivered: {deliverable_items()}. If the customer placed "
        "an order, finish the remaining steps. If they asked only for a quote or for stock, answer again."
    )


def build_order_desk(model) -> ToolCallingAgent:
    """Create the three specialists and the Order Desk agent that manages them."""
    # One tool thread keeps database writes in order.
    shared = {"model": model, "max_tool_threads": 1, "verbosity_level": 1}
    inventory_agent = ToolCallingAgent(
        name="inventory_agent",
        description="Matches items to the catalog, checks stock and delivery dates, and restocks for a quote id.",
        tools=[match_item, list_inventory, check_stock, get_delivery_date, check_cash, order_restock],
        instructions=INVENTORY_INSTRUCTIONS,
        max_steps=10,
        **shared,
    )
    quote_agent = ToolCallingAgent(
        name="quote_agent",
        description="Prices order lines with the bulk discount and returns a quote id.",
        tools=[search_past_quotes, price_order],
        instructions=QUOTE_INSTRUCTIONS,
        final_answer_checks=[check_quote_was_made],
        max_steps=6,
        **shared,
    )
    fulfillment_agent = ToolCallingAgent(
        name="fulfillment_agent",
        description="Books the sale for a quote id after rechecking stock.",
        tools=[record_sale, finance_report],
        instructions=FULFILLMENT_INSTRUCTIONS,
        max_steps=6,
        **shared,
    )
    return ToolCallingAgent(
        name="order_desk",
        description="Coordinates the specialists and replies to the customer.",
        tools=[],
        managed_agents=[inventory_agent, quote_agent, fulfillment_agent],
        instructions=ORDER_DESK_INSTRUCTIONS,
        final_answer_checks=[check_order_was_finished],
        max_steps=12,
        **shared,
    )


def booking_summary() -> str:
    """Describe what was booked or refused, and why, straight from the order record."""
    summary = ["Order record"]
    booked_items = set()
    for quote in order_record["quotes"].values():
        if not quote["booked"]:
            continue
        for line in quote["booked"]:
            booked_items.add(line["item_name"])
            summary.append(
                f"- Booked: {line['quantity']} x {line['item_name']}, "
                f"${line['line_total']:.2f}, delivery by {line['delivery_date']}"
            )
        summary.append(f"Total charged: ${sum(line['line_total'] for line in quote['booked']):.2f}")
        summary.append(f"Pricing: {quote['discount_note']}.")
    if not booked_items:
        summary.append("No items were booked.")
    for item, reason in order_record["refused"].items():
        if item not in booked_items:
            summary.append(f"- Not filled: {item}. {reason}.")
    return "\n".join(summary)


def handle_customer_request(order_desk: ToolCallingAgent, request: str, request_date: str) -> str:
    """Run one customer request through the agents and return the text reply.

    The booking summary is added by code, so the customer always sees what was
    really booked even if the model words its reply badly or a call fails.
    """
    start_order_record(request_date)
    try:
        reply = str(order_desk.run(request))
    except Exception as e:
        print(f"ERROR: request could not be completed: {e}")
        reply = "We're sorry, we could not finish processing your request. Our team will follow up with you."
    return f"{reply}\n\n{booking_summary()}"


# Run your test scenarios by writing them here. Make sure to keep track of them.

def run_test_scenarios():
    
    print("Initializing Database...")
    init_database(db_engine)
    try:
        quote_requests_sample = pd.read_csv("quote_requests_sample.csv")
        quote_requests_sample["request_date"] = pd.to_datetime(
            quote_requests_sample["request_date"], format="%m/%d/%y", errors="coerce"
        )
        quote_requests_sample.dropna(subset=["request_date"], inplace=True)
        quote_requests_sample = quote_requests_sample.sort_values("request_date")
    except Exception as e:
        print(f"FATAL: Error loading test data: {e}")
        return

    # Get initial state
    initial_date = quote_requests_sample["request_date"].min().strftime("%Y-%m-%d")
    report = generate_financial_report(initial_date)
    current_cash = report["cash_balance"]
    current_inventory = report["inventory_value"]

    order_desk = build_order_desk(build_model())

    results = []
    for idx, row in quote_requests_sample.iterrows():
        request_date = row["request_date"].strftime("%Y-%m-%d")

        print(f"\n=== Request {idx+1} ===")
        print(f"Context: {row['job']} organizing {row['event']}")
        print(f"Request Date: {request_date}")
        print(f"Cash Balance: ${current_cash:.2f}")
        print(f"Inventory Value: ${current_inventory:.2f}")

        # Process request
        request_with_date = f"{row['request']} (Date of request: {request_date})"

        response = handle_customer_request(order_desk, request_with_date, request_date)

        # Update state
        report = generate_financial_report(request_date)
        current_cash = report["cash_balance"]
        current_inventory = report["inventory_value"]

        print(f"Response: {response}")
        print(f"Updated Cash: ${current_cash:.2f}")
        print(f"Updated Inventory: ${current_inventory:.2f}")

        results.append(
            {
                "request_id": idx + 1,
                "request_date": request_date,
                "cash_balance": current_cash,
                "inventory_value": current_inventory,
                "response": response,
            }
        )

        time.sleep(1)

    # Final report
    final_date = quote_requests_sample["request_date"].max().strftime("%Y-%m-%d")
    final_report = generate_financial_report(final_date)
    print("\n===== FINAL FINANCIAL REPORT =====")
    print(f"Final Cash: ${final_report['cash_balance']:.2f}")
    print(f"Final Inventory: ${final_report['inventory_value']:.2f}")

    # Save results
    pd.DataFrame(results).to_csv("test_results.csv", index=False)
    return results


if __name__ == "__main__":
    results = run_test_scenarios()
