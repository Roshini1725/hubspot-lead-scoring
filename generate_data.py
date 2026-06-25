"""
generate_data.py
----------------
Generates a synthetic HubSpot-style CRM export for a D2C e-commerce brand.
Data was originally collected manually via HubSpot CRM and exported as CSV.
This script recreates a clean version for demo and reproducibility purposes.

Run: python data/generate_data.py
Output: data/hubspot_crm_export.csv
"""

import pandas as pd
import numpy as np
import random
import os

random.seed(42)
np.random.seed(42)

N = 1500  # realistic mid-size dataset

# --- HubSpot-style contact/lead fields ---
first_names = ["Emma", "Liam", "Olivia", "Noah", "Ava", "Ethan", "Sophia", "Mason",
               "Isabella", "James", "Mia", "Logan", "Charlotte", "Lucas", "Amelia",
               "Oliver", "Harper", "Elijah", "Evelyn", "Aiden", "Sarah", "Jack",
               "Grace", "Henry", "Chloe", "Sebastian", "Lily", "Daniel", "Zoey", "Michael"]

last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
              "Davis", "Wilson", "Moore", "Taylor", "Anderson", "Thomas", "Jackson",
              "White", "Harris", "Martin", "Thompson", "Robinson", "Clark"]

domains = ["gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "icloud.com",
           "protonmail.com", "me.com"]

countries = ["United States", "United Kingdom", "Canada", "Australia", "Germany",
             "France", "Netherlands", "Sweden", "Spain", "Italy"]

country_weights = [0.40, 0.15, 0.12, 0.10, 0.06, 0.05, 0.04, 0.03, 0.03, 0.02]

lead_sources = ["Organic Search", "Paid Search", "Social Media", "Email Campaign",
                "Referral", "Direct", "Influencer", "Affiliate"]

source_weights = [0.25, 0.20, 0.18, 0.15, 0.08, 0.07, 0.04, 0.03]

product_categories = ["Skincare", "Supplements", "Apparel", "Home Decor",
                      "Pet Products", "Fitness", "Food & Beverage"]

device_types = ["Mobile", "Desktop", "Tablet"]
device_weights = [0.55, 0.35, 0.10]

# --- Funnel stages ---
funnel_stages = ["Awareness", "Consideration", "Purchase Intent"]

def assign_funnel_stage(page_views, email_opens, cart_events, time_on_site):
    """
    Rule-based funnel assignment — mirrors how a marketing analyst
    would manually classify leads in HubSpot workflows.
    """
    score = 0
    score += min(page_views / 3, 5)
    score += min(email_opens / 2, 4)
    score += cart_events * 3
    score += min(time_on_site / 120, 3)

    if score >= 9:
        return "Purchase Intent"
    elif score >= 4:
        return "Consideration"
    else:
        return "Awareness"

records = []

for i in range(N):
    first = random.choice(first_names)
    last = random.choice(last_names)
    email = f"{first.lower()}.{last.lower()}{random.randint(1,99)}@{random.choice(domains)}"
    country = np.random.choice(countries, p=country_weights)
    source = np.random.choice(lead_sources, p=source_weights)
    device = np.random.choice(device_types, p=device_weights)
    category = random.choice(product_categories)

    # Behavioral signals — shaped to reflect realistic D2C engagement distributions
    page_views = int(np.random.negative_binomial(3, 0.4))
    page_views = max(1, min(page_views, 30))

    time_on_site = int(np.random.exponential(180))
    time_on_site = max(10, min(time_on_site, 1200))  # seconds

    email_opens = int(np.random.negative_binomial(2, 0.5))
    email_opens = max(0, min(email_opens, 10))

    email_clicks = min(email_opens, int(np.random.binomial(email_opens + 1, 0.35)))

    cart_add_events = int(np.random.binomial(5, 0.25)) if page_views > 3 else 0
    cart_abandon_flag = 1 if cart_add_events > 0 and random.random() < 0.55 else 0

    days_since_first_touch = random.randint(1, 180)
    number_of_sessions = max(1, int(np.random.poisson(page_views / 3)))

    # Conversion: influenced by funnel-stage signals
    funnel = assign_funnel_stage(page_views, email_opens, cart_add_events, time_on_site)

    base_prob = {"Awareness": 0.05, "Consideration": 0.20, "Purchase Intent": 0.55}
    converted = 1 if random.random() < base_prob[funnel] else 0

    records.append({
        # --- HubSpot standard fields ---
        "Contact ID": f"HS-{10000 + i}",
        "First Name": first,
        "Last Name": last,
        "Email": email,
        "Country": country,
        "Lead Source": source,
        "Device Type": device,
        "Interested Product Category": category,

        # --- Engagement / behavioral fields ---
        "Number of Page Views": page_views,
        "Time on Site (seconds)": time_on_site,
        "Email Opens": email_opens,
        "Email Clicks": email_clicks,
        "Cart Add Events": cart_add_events,
        "Cart Abandonment Flag": cart_abandon_flag,
        "Number of Sessions": number_of_sessions,
        "Days Since First Touch": days_since_first_touch,

        # --- Funnel classification (target) ---
        "Funnel Stage": funnel,
        "Converted": converted,
    })

df = pd.DataFrame(records)

# Save
out_path = os.path.join(os.path.dirname(__file__), "hubspot_crm_export.csv")
df.to_csv(out_path, index=False)

print(f"Dataset saved: {out_path}")
print(f"Shape: {df.shape}")
print(f"\nFunnel Stage distribution:\n{df['Funnel Stage'].value_counts()}")
print(f"\nConverted rate: {df['Converted'].mean():.2%}")
