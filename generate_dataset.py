"""
Dataset Generator for Complaint Routing System
Generates 3000 labeled customer complaints across 4 categories
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────
# TEMPLATES PER CATEGORY
# ─────────────────────────────────────────────

BILLING_COMPLAINTS = [
    "I was charged twice for the same order #{order}.",
    "My credit card was billed {amount} but I only ordered {amount2}.",
    "I haven't received my refund of {amount} after {days} days.",
    "There is an unauthorized charge of {amount} on my account.",
    "My invoice #{inv} shows incorrect tax calculation.",
    "I was overcharged by {amount} on my last bill.",
    "The discount coupon was not applied to my bill.",
    "I requested a refund {days} days ago and still haven't received it.",
    "My subscription fee was deducted twice this month.",
    "I see a duplicate payment of {amount} in my transaction history.",
    "My bank statement shows a charge I never authorized.",
    "The billing amount does not match what was quoted.",
    "I need a corrected invoice for my last purchase.",
    "I was charged for a service I already cancelled.",
    "The late payment fee was wrongly applied to my account.",
    "I have been billed for items I never received.",
    "My payment of {amount} was deducted but order wasn't confirmed.",
    "I want a refund for order #{order} which was cancelled.",
    "Why was my account charged {amount} without any notification?",
    "My bill shows charges for services I didn't subscribe to.",
    "I need clarification on the extra fees added to my invoice.",
    "The promo price was not honored and I was charged full price.",
    "My wallet balance was deducted but no order was placed.",
    "There is a billing error on account #{inv}.",
    "I received a bill for {amount} but my plan only costs {amount2}.",
    "Refund for order #{order} has not been processed after {days} days.",
    "My payment failed but the amount was still deducted from my account.",
    "I was charged {amount} for an item listed at {amount2}.",
    "The auto-renewal charged me without prior notice.",
    "I demand an itemized bill for charges on my account.",
]

DELIVERY_COMPLAINTS = [
    "My order #{order} has not been delivered yet after {days} days.",
    "The package was marked delivered but I never received it.",
    "My shipment #{order} is stuck in transit since {days} days.",
    "I received the wrong item in my delivery.",
    "My order arrived damaged. Package was completely broken.",
    "The delivery was supposed to arrive yesterday but hasn't come.",
    "Tracking shows delivered but package is missing.",
    "My order #{order} was shipped to the wrong address.",
    "The courier attempted delivery when I was home but didn't ring.",
    "My delivery has been delayed for {days} days without any update.",
    "I ordered {days} days ago and still no shipping confirmation.",
    "The package was left outside in rain and everything is damaged.",
    "I received only part of my order, items are missing.",
    "The delivery partner is not responding to calls.",
    "My express delivery arrived {days} days late.",
    "The tracking link for order #{order} is not updating.",
    "I was given a wrong tracking number for my shipment.",
    "The parcel was returned to sender without any delivery attempt.",
    "My food delivery order #{order} arrived cold and late.",
    "Driver delivered to wrong building and item is missing.",
    "I need an urgent delivery update for order #{order}.",
    "The estimated delivery date keeps getting pushed further.",
    "My shipment has been stuck at customs for {days} days.",
    "Package showed out for delivery but never arrived.",
    "The delivery box was opened and items were missing.",
    "My order #{order} shows delivered 2 days ago but I got nothing.",
    "The shipping was extremely slow, took {days} days.",
    "Delivery confirmation was sent but I never received the package.",
    "I was home all day but no one attempted delivery.",
    "My order was split into multiple shipments and one is missing.",
]

TECHNICAL_COMPLAINTS = [
    "The app keeps crashing every time I open it on my phone.",
    "I cannot log into my account. Password reset is not working.",
    "The website is showing a 500 internal server error.",
    "My account has been locked and I cannot access it.",
    "The payment gateway is not processing my card.",
    "The mobile app is extremely slow and unresponsive.",
    "I'm getting an error message when trying to checkout.",
    "The OTP for verification is not being received.",
    "The website won't load on any of my browsers.",
    "My saved cart items disappeared after I logged in.",
    "Two-factor authentication is broken and blocking my login.",
    "The search functionality on the app is not working properly.",
    "I cannot update my profile information, it keeps giving errors.",
    "The live chat support feature on your website is offline.",
    "My order history is not showing up in my account dashboard.",
    "The app update broke all notifications on my device.",
    "I'm unable to upload required documents through the portal.",
    "The API integration for our business account is returning errors.",
    "Videos on the platform won't play and just buffer endlessly.",
    "The filter feature on the website is not working correctly.",
    "My account balance is not refreshing after a transaction.",
    "I keep getting logged out every few minutes automatically.",
    "The app is not compatible with the latest iOS update.",
    "Error code 404 appears every time I try to access my orders.",
    "Email verification link is expired and cannot be resent.",
    "The download button for invoices is broken and not working.",
    "Push notifications stopped working after the last app update.",
    "I cannot add a new payment method to my account.",
    "The website throws a JavaScript error when I click checkout.",
    "My account shows incorrect data after the recent system update.",
]

PRODUCT_COMPLAINTS = [
    "The product I received is completely different from the description.",
    "The item quality is very poor and not worth the price.",
    "My product stopped working after just {days} days of use.",
    "The product arrived with a manufacturing defect.",
    "The color of the product is different from what was shown online.",
    "The size of the item does not match what I ordered.",
    "The product packaging was misleading and description was false.",
    "I received a counterfeit/fake product instead of the original.",
    "The product has a broken part and cannot be assembled.",
    "The material quality is extremely low compared to the pictures.",
    "The product is not compatible with what was stated on the listing.",
    "I received an expired product with a past use-by date.",
    "The electronics item is not functioning at all from day one.",
    "The product has a very bad smell and seems damaged.",
    "The item is missing accessories that were listed in the description.",
    "The fabric/material used is very rough and irritating to skin.",
    "The product measurements are completely wrong.",
    "I received a used/refurbished product instead of a new one.",
    "The product does not work as advertised or described.",
    "The item has scratches and dents, clearly not new.",
    "Wrong brand product was sent instead of what I ordered.",
    "The food product had foreign objects inside the package.",
    "My appliance stopped working within the warranty period.",
    "Product safety information was missing from the package.",
    "The product manual is in the wrong language and unreadable.",
    "The product battery drains within {days} hours of full charge.",
    "The item arrived incomplete with parts missing from the box.",
    "Product performance is not at all as described in specifications.",
    "The product seal was broken when I received it.",
    "I want to return a defective product that failed within {days} days.",
]

SENTIMENTS = {
    "angry": [
        "This is absolutely unacceptable! ",
        "I am extremely frustrated! ",
        "This is the worst service I've ever experienced! ",
        "I am furious about this situation! ",
        "This is outrageous! ",
    ],
    "negative": [
        "I am disappointed with ",
        "I am not happy about ",
        "This is very concerning, ",
        "I'm unhappy that ",
        "",
    ],
    "neutral": [
        "I would like to report that ",
        "Please be informed that ",
        "I am writing to let you know that ",
        "Kindly note that ",
        "",
    ],
}

PRIORITY_KEYWORDS = {
    "urgent": ["immediately", "urgent", "asap", "right now", "emergency", "critical", "important"],
    "normal": [],
}

DEPARTMENTS = {
    "Billing": "billing@company.com",
    "Delivery": "delivery@company.com",
    "Technical Support": "tech-support@company.com",
    "Product Issues": "product-quality@company.com",
}

AUTO_REPLIES = {
    "Billing": "Your complaint has been forwarded to the Billing Department. Our team will review your case within 24-48 hours.",
    "Delivery": "Your complaint has been forwarded to the Delivery Team. We will track your shipment and respond within 12-24 hours.",
    "Technical Support": "Your complaint has been forwarded to Technical Support. An engineer will reach out within 4-8 hours.",
    "Product Issues": "Your complaint has been forwarded to the Product Quality Team. We will investigate and respond within 24-48 hours.",
}


def fill_template(template):
    return template.format(
        order=random.randint(10000, 99999),
        inv=random.randint(1000, 9999),
        amount=f"${random.randint(10, 500)}.{random.randint(0,99):02d}",
        amount2=f"${random.randint(5, 200)}.{random.randint(0,99):02d}",
        days=random.randint(2, 30),
    )


def generate_complaint(category, templates):
    template = random.choice(templates)
    text = fill_template(template)

    sentiment_type = random.choices(
        ["angry", "negative", "neutral"], weights=[0.25, 0.35, 0.40]
    )[0]
    prefix = random.choice(SENTIMENTS[sentiment_type])

    # Add priority keyword sometimes
    is_urgent = random.random() < 0.3
    if is_urgent:
        urgency_word = random.choice(PRIORITY_KEYWORDS["urgent"])
        text = text.rstrip(".") + f". This needs to be resolved {urgency_word}."

    full_complaint = prefix + text
    priority = "Urgent" if is_urgent or sentiment_type == "angry" else "Normal"

    return full_complaint.strip(), sentiment_type.capitalize(), priority


def generate_dataset(n=3000):
    categories = {
        "Billing": BILLING_COMPLAINTS,
        "Delivery": DELIVERY_COMPLAINTS,
        "Technical Support": TECHNICAL_COMPLAINTS,
        "Product Issues": PRODUCT_COMPLAINTS,
    }

    per_category = n // len(categories)
    rows = []

    base_date = datetime(2024, 1, 1)

    for category, templates in categories.items():
        for i in range(per_category):
            complaint, sentiment, priority = generate_complaint(category, templates)
            date = base_date + timedelta(
                days=random.randint(0, 365),
                hours=random.randint(0, 23),
                minutes=random.randint(0, 59),
            )
            ticket_id = f"TKT-{random.randint(100000, 999999)}"
            rows.append(
                {
                    "ticket_id": ticket_id,
                    "complaint_text": complaint,
                    "category": category,
                    "sentiment": sentiment,
                    "priority": priority,
                    "department": category,
                    "department_email": DEPARTMENTS[category],
                    "auto_reply": AUTO_REPLIES[category],
                    "submission_date": date.strftime("%Y-%m-%d"),
                    "submission_time": date.strftime("%H:%M"),
                    "resolved": random.choice(["Yes", "No", "In Progress"]),
                    "response_time_hrs": random.randint(1, 72),
                }
            )

    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset(3000)
    df.to_csv("complaints_dataset.csv", index=False)
    print(f"Dataset generated: {len(df)} records")
    print(df["category"].value_counts())
    print(df.head(3))
