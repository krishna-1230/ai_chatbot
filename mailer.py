"""Forwards contact form submissions over Gmail SMTP."""
import os
import smtplib
from email.message import EmailMessage


class MailNotConfigured(RuntimeError):
    pass


def send_contact(name, email, phone, message):
    user, password = os.environ.get("GMAIL_USER"), os.environ.get("GMAIL_PASS")
    if not user or not password:
        raise MailNotConfigured("GMAIL_USER and GMAIL_PASS are not set")
    mail = EmailMessage()
    mail["From"] = user
    mail["To"] = os.environ.get("CONTACT_TO") or user
    mail["Subject"] = "Chatbot contact form"
    mail.set_content(f"Name: {name}\nEmail: {email}\nPhone: {phone}\n\n{message}\n")
    with smtplib.SMTP("smtp.gmail.com", 587, timeout=10) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(mail)
