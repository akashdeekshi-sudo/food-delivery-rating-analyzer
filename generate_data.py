"""Generate a synthetic 180-row food delivery ratings dataset (data/delivery_ratings.csv).

Ensures >= 150 rows, exact required columns, realistic correlation between
delivery time and delivery rating, zero personal/confidential data, and
explicit edge cases (praising food while rating delivery 1, and empty comments).
"""

import os
import random
import pandas as pd


RESTAURANTS = [
    ("Spice Garden Kitchen", "North Indian"),
    ("Coastal Curry House", "South Indian"),
    ("Wok & Noodle Express", "Chinese"),
    ("Napoli Brick Oven", "Italian"),
    ("Burger Craft Hub", "Fast Food"),
    ("Royal Biryani Palace", "Biryani"),
]

FOOD_ISSUE_COMMENTS_BY_CUISINE = {
    "North Indian": [
        "The curry was overly salty and lukewarm when it arrived.",
        "Paneer tasted stale and rubbery, definitely not freshly prepared.",
        "Naan was chewy and cold, and the gravy had separated oil on top.",
    ],
    "South Indian": [
        "The dosa arrived soggy and lacked crispness, chutney tasted sour.",
        "Idlis were hard and cold, and sambar tasted watered down.",
        "Uttapam was undercooked in the center and overly greasy.",
    ],
    "Chinese": [
        "Fried rice was burnt at the bottom and had a strong smoky smell.",
        "Noodles were drenched in oil and way too spicy despite mild request.",
        "Manchurian balls were soggy and tasted reheated from an older batch.",
    ],
    "Italian": [
        "Pasta was completely undercooked and the sauce tasted bland.",
        "Pizza crust was burnt along the edges and toppings were sparse.",
        "Garlic bread was rock hard and lasagna arrived lukewarm inside.",
    ],
    "Fast Food": [
        "Burger patty was dry and overcooked, fries were limp and cold.",
        "Crispy chicken strips were soggy and tasted stale.",
        "Wrap filling was cold and bread was torn and chewy.",
    ],
    "Biryani": [
        "Biryani rice was clumpy and under-spiced compared to earlier orders.",
        "Chicken pieces were tough and lukewarm inside the biryani pot.",
        "Biryani arrived overly oily with barely any masala or raita.",
    ],
}

DELIVERY_ISSUE_COMMENTS = [
    "Order arrived 40 minutes past the estimated time without any update.",
    "Took over an hour to reach even though the restaurant is nearby.",
    "Very slow delivery; food sat in transit for way too long.",
    "Delivery was delayed by 35 minutes and arrived at the wrong gate.",
    "Unacceptably long wait time of more than 70 minutes on a weekday.",
    "Food reached nearly cold solely because of the huge delivery delay.",
    "Waited over an hour and the order was left unattended at the lobby.",
    "Late by almost 45 minutes; missed our lunch break waiting for it.",
]

PACKAGING_ISSUE_COMMENTS = [
    "Gravy container lid popped open and leaked all over the bag.",
    "Cardboard box was crushed flat and the meal was squished inside.",
    "Soup cup was poorly sealed and spilled across the other items.",
    "Paper bag tore from the bottom because of condensation and leaks.",
    "Foil wrap was torn and food spilled inside the outer carton.",
    "Drink cup had no tamper seal and leaked inside the delivery bag.",
    "Packaging lacked proper insulation and containers were cracked.",
]

PRICE_ISSUE_COMMENTS = [
    "Portion size was tiny for the high price charged on the menu.",
    "Way too expensive for a basic meal box after extra fees.",
    "Paid a premium price but received barely half a bowl of noodles.",
    "Overpriced combo meal; quantity does not justify the bill amount.",
    "Not worth the cost at all—very small serving for the price.",
]

OTHER_ISSUE_COMMENTS = [
    "One side dish was completely missing from the delivered order.",
    "Received a vegetarian wrap instead of the grilled dish I ordered.",
    "Cutlery and extra sauce packets requested in notes were missing.",
    "Wrong beverage included in the combo order.",
    "Disappointing overall experience.",
]

POSITIVE_COMMENTS = [
    "Piping hot, fresh, and delivered right on time. Great experience!",
    "Delicious food, neat spill-proof packaging, and quick delivery.",
    "Generous portions and authentic flavors. Arrived ahead of schedule.",
    "Everything was packed securely and tasted freshly made.",
    "Fast delivery and great taste. Will definitely order again.",
    "Well-balanced spices and crisp packaging kept everything intact.",
    "Good value for the portion size and super punctual delivery.",
    "Warm, flavorful meal with zero leaks or delays.",
]


def build_dataset(num_rows: int = 180, seed: int = 42) -> pd.DataFrame:
    """Build a deterministic synthetic dataset of food delivery orders."""
    rng = random.Random(seed)
    rows = []

    # Explicit edge-case records at the start/mixed in so they are guaranteed
    edge_cases = [
        {
            "restaurant": "Royal Biryani Palace",
            "cuisine": "Biryani",
            "delivery_minutes": 76,
            "food_rating": 5,
            "delivery_rating": 1,
            "comment": (
                "The biryani tasted amazing and had rich authentic aroma, "
                "but delivery took 76 minutes and arrived way past the promised time."
            ),
        },
        {
            "restaurant": "Napoli Brick Oven",
            "cuisine": "Italian",
            "delivery_minutes": 68,
            "food_rating": 5,
            "delivery_rating": 1,
            "comment": (
                "Absolutely loved the wood-fired pizza flavor and fresh basil, "
                "however the delivery delay of over an hour ruined our dinner schedule."
            ),
        },
        {
            "restaurant": "Spice Garden Kitchen",
            "cuisine": "North Indian",
            "delivery_minutes": 54,
            "food_rating": 2,
            "delivery_rating": 2,
            "comment": "",
        },
        {
            "restaurant": "Burger Craft Hub",
            "cuisine": "Fast Food",
            "delivery_minutes": 62,
            "food_rating": 1,
            "delivery_rating": 2,
            "comment": "",
        },
        {
            "restaurant": "Coastal Curry House",
            "cuisine": "South Indian",
            "delivery_minutes": 24,
            "food_rating": 4,
            "delivery_rating": 5,
            "comment": "",
        },
    ]

    for idx in range(1, num_rows + 1):
        order_id = f"ORD{idx:03d}"

        if idx <= len(edge_cases):
            ec = edge_cases[idx - 1]
            rows.append(
                {
                    "order_id": order_id,
                    "restaurant": ec["restaurant"],
                    "cuisine": ec["cuisine"],
                    "delivery_minutes": ec["delivery_minutes"],
                    "food_rating": ec["food_rating"],
                    "delivery_rating": ec["delivery_rating"],
                    "comment": ec["comment"],
                }
            )
            continue

        restaurant, cuisine = rng.choice(RESTAURANTS)

        # ~35% low-rated orders (rating <= 2), ~65% normal/positive orders (rating 3-5)
        is_low = rng.random() < 0.35

        if is_low:
            issue_type = rng.choices(
                ["Food", "Delivery", "Packaging", "Price", "Other"],
                weights=[0.30, 0.30, 0.20, 0.12, 0.08],
                k=1,
            )[0]

            if issue_type == "Food":
                delivery_minutes = rng.randint(22, 42)
                food_rating = rng.choice([1, 1, 2])
                delivery_rating = rng.choice([3, 4, 5])
                comment = rng.choice(FOOD_ISSUE_COMMENTS_BY_CUISINE[cuisine])
            elif issue_type == "Delivery":
                delivery_minutes = rng.randint(52, 85)
                food_rating = rng.choice([3, 4, 5])
                delivery_rating = rng.choice([1, 1, 2])
                comment = rng.choice(DELIVERY_ISSUE_COMMENTS)
            elif issue_type == "Packaging":
                delivery_minutes = rng.randint(25, 50)
                food_rating = rng.choice([2, 3, 4])
                delivery_rating = rng.choice([1, 2])
                comment = rng.choice(PACKAGING_ISSUE_COMMENTS)
            elif issue_type == "Price":
                delivery_minutes = rng.randint(20, 40)
                food_rating = rng.choice([1, 2])
                delivery_rating = rng.choice([3, 4, 5])
                comment = rng.choice(PRICE_ISSUE_COMMENTS)
            else:
                delivery_minutes = rng.randint(25, 55)
                food_rating = rng.choice([1, 2])
                delivery_rating = rng.choice([2, 3, 4])
                comment = rng.choice(OTHER_ISSUE_COMMENTS)
        else:
            # Moderate to high rated orders (both ratings >= 3)
            delivery_minutes = rng.randint(18, 42)
            food_rating = rng.choices([3, 4, 5], weights=[0.18, 0.37, 0.45], k=1)[0]
            delivery_rating = rng.choices([3, 4, 5], weights=[0.15, 0.35, 0.50], k=1)[0]
            if food_rating == 3 and delivery_rating == 3:
                comment = "Decent meal overall, nothing special but delivered fine."
            else:
                comment = rng.choice(POSITIVE_COMMENTS)

        rows.append(
            {
                "order_id": order_id,
                "restaurant": restaurant,
                "cuisine": cuisine,
                "delivery_minutes": delivery_minutes,
                "food_rating": food_rating,
                "delivery_rating": delivery_rating,
                "comment": comment,
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    os.makedirs("data", exist_ok=True)
    df = build_dataset(num_rows=180, seed=42)
    output_path = os.path.join("data", "delivery_ratings.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")
    low_count = int(((df["food_rating"] <= 2) | (df["delivery_rating"] <= 2)).sum())
    print(f"Success! Created {len(df)} records in {output_path} ({low_count} low-rated orders).")


if __name__ == "__main__":
    main()
