#!/usr/bin/env python3
"""
generate_dataset.py
====================
Generates a synthetic-but-realistic labeled dataset of phishing and
legitimate emails for training/testing the classifier.


"""

import csv
import random

random.seed(42)

COMPANIES = ["PayPal", "Netflix", "Amazon", "Chase Bank", "Apple",
             "Microsoft", "LinkedIn", "Bank of America", "Facebook",
             "DHL", "FedEx", "IRS", "Wells Fargo", "Dropbox", "Google"]

LEGIT_DOMAINS = {
    "PayPal": "paypal.com", "Netflix": "netflix.com", "Amazon": "amazon.com",
    "Chase Bank": "chase.com", "Apple": "apple.com", "Microsoft": "microsoft.com",
    "LinkedIn": "linkedin.com", "Bank of America": "bankofamerica.com",
    "Facebook": "facebook.com", "DHL": "dhl.com", "FedEx": "fedex.com",
    "IRS": "irs.gov", "Wells Fargo": "wellsfargo.com", "Dropbox": "dropbox.com",
    "Google": "google.com",
}

# Lookalike / suspicious domain patterns phishers commonly use
SUSPICIOUS_DOMAIN_TEMPLATES = [
    "{company}-secure-login.com", "{company}.account-verify.net",
    "secure-{company}.info", "{company}-support.co", "{company}verification.com",
    "{company}.security-alert.xyz", "login-{company}.ru", "{company}.tk",
]

FIRST_NAMES = ["John", "Sarah", "Michael", "Priya", "Wei", "Fatima", "David",
               "Elena", "Carlos", "Aisha", "Tom", "Nina"]

URGENCY_PHRASES = [
    "Your account has been suspended", "Immediate action required",
    "Unusual activity detected on your account",
    "Your payment could not be processed",
    "Your account will be permanently closed within 24 hours",
    "We could not verify your billing information",
    "Your password has expired and must be reset now",
    "Suspicious login attempt detected from a new device",
]

CREDENTIAL_ASKS = [
    "click the link below to verify your identity",
    "log in immediately to confirm your account details",
    "update your payment information to avoid suspension",
    "confirm your password to restore access",
    "verify your social security number to continue",
    "enter your login credentials to unlock your account",
]

LEGIT_SUBJECTS = [
    "Your order has shipped", "Meeting notes from today",
    "Invoice for your recent purchase", "Your monthly statement is ready",
    "Team lunch this Friday", "Project update: Q3 roadmap",
    "Your flight itinerary", "Reminder: dentist appointment tomorrow",
    "Newsletter: this month's highlights", "Your subscription receipt",
]

LEGIT_BODIES = [
    "Hi {name}, just wanted to confirm our meeting is still on for {day} at {time}. Let me know if that still works for you.",
    "Hello {name}, your order #{order} has shipped and is expected to arrive by {day}. You can track it using the link in your account dashboard.",
    "Hi {name}, attached is the invoice for last month's services. Please let us know if you have any questions about the charges.",
    "Hi team, sharing notes from today's stand-up. We're on track for the {day} release. Let me know if I missed anything.",
    "Hello {name}, thanks for subscribing! Here's a quick summary of what's new this month, along with a few articles we think you'll enjoy.",
    "Hi {name}, this is a friendly reminder about your appointment on {day} at {time}. Reply to this email if you need to reschedule.",
    "Hi {name}, your flight itinerary is confirmed for {day}. Check-in opens 24 hours before departure. Have a great trip!",
    "Hello, your monthly account statement is now available to view in your online banking portal. No action is needed unless you notice a discrepancy.",
]

PHISHING_SUBJECTS = [
    "URGENT: Your account has been suspended",
    "Action Required: Verify your account now",
    "Security Alert: Unusual sign-in activity",
    "Your payment failed - update information immediately",
    "Final Notice: Account closure in 24 hours",
    "Confirm your identity to avoid service interruption",
    "You have won a prize - claim now",
    "Unauthorized transaction detected on your card",
]


def random_ip_url():
    ip = ".".join(str(random.randint(1, 255)) for _ in range(4))
    return f"http://{ip}/login/verify"


def random_shortened_url():
    domain = random.choice(["bit.ly", "tinyurl.com", "t.co", "cutt.ly"])
    slug = "".join(random.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=7))
    return f"http://{domain}/{slug}"


def random_suspicious_url(company):
    template = random.choice(SUSPICIOUS_DOMAIN_TEMPLATES)
    domain = template.format(company=company.lower().replace(" ", ""))
    if random.random() < 0.3:
        return random_ip_url()
    if random.random() < 0.3:
        return random_shortened_url()
    return f"http://{domain}/account/verify"


def random_legit_url(company):
    domain = LEGIT_DOMAINS[company]
    path = random.choice(["account", "orders", "billing", "support", "dashboard"])
    return f"https://www.{domain}/{path}"


def make_phishing_email():
    company = random.choice(COMPANIES)
    name = random.choice(FIRST_NAMES)
    urgency = random.choice(URGENCY_PHRASES)
    ask = random.choice(CREDENTIAL_ASKS)
    url = random_suspicious_url(company)
    subject = random.choice(PHISHING_SUBJECTS)

    extra_pressure = random.choice([
        "Failure to respond within 24 hours will result in permanent suspension.",
        "This is your final warning before we restrict access to your account.",
        "For your security, we have temporarily limited what you can do with your account.",
        "",
    ])

    body = (
        f"Dear {company} Customer,\n\n"
        f"{urgency}. Please {ask}.\n\n"
        f"{extra_pressure}\n\n"
        f"Click here to resolve this issue: {url}\n\n"
        f"Sincerely,\n{company} Security Team"
    )
    sender_domain = random.choice(SUSPICIOUS_DOMAIN_TEMPLATES).format(
        company=company.lower().replace(" ", ""))
    sender = f"security@{sender_domain}"
    return {"subject": subject, "body": body, "sender": sender,
             "url_count": body.count("http"), "label": "phishing"}


def make_legit_email():
    company = random.choice(COMPANIES)
    name = random.choice(FIRST_NAMES)
    subject = random.choice(LEGIT_SUBJECTS)
    body_template = random.choice(LEGIT_BODIES)
    body = body_template.format(
        name=name,
        day=random.choice(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]),
        time=random.choice(["9:00 AM", "10:30 AM", "2:00 PM", "4:15 PM"]),
        order=random.randint(100000, 999999),
    )
    # Legit emails sometimes contain a normal, properly-domained link
    if random.random() < 0.5:
        body += f"\n\nView details: {random_legit_url(company)}"
    sender = f"no-reply@{LEGIT_DOMAINS[company]}"
    return {"subject": subject, "body": body, "sender": sender,
             "url_count": body.count("http"), "label": "legit"}


def generate_dataset(n_per_class=300):
    rows = []
    for _ in range(n_per_class):
        rows.append(make_phishing_email())
        rows.append(make_legit_email())
    random.shuffle(rows)
    return rows


if __name__ == "__main__":
    rows = generate_dataset(n_per_class=300)
    with open("emails.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subject", "body", "sender", "url_count", "label"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Generated {len(rows)} emails -> emails.csv")
    phishing_count = sum(1 for r in rows if r["label"] == "phishing")
    print(f"  phishing: {phishing_count}, legit: {len(rows) - phishing_count}")
