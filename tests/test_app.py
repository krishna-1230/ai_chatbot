import smtplib
import sqlite3

import pytest
from markupsafe import escape

import mailer
from main import create_app
from nlu import FALLBACK_REPLY

CONTACT = {"name": "Asha", "email": "asha@example.com", "phone": "", "note": "Hello there"}


def test_public_pages(browser):
    for url in ("/", "/getstarted", "/login", "/signup", "/about", "/contact"):
        assert browser.get(url).status_code == 200, url


@pytest.mark.parametrize("url", ["/home", "/chatbot", "/chat_hist"])
def test_private_pages_need_login(browser, url):
    assert browser.get(url).headers["Location"] == "/login"


def test_signup_logout_login(browser, tmp_path):
    assert browser.signup().headers["Location"] == "/home"
    assert b"Hello, asha" in browser.get("/home").data
    browser.post("/logout")
    assert browser.get("/home").status_code == 302

    wrong = browser.post("/login", {"username": "asha", "password": "wrong password"})
    assert wrong.status_code == 401
    right = browser.post("/login", {"username": "asha", "password": "correct horse"})
    assert right.headers["Location"] == "/home"


def test_password_is_hashed(browser, tmp_path):
    browser.signup()
    db = sqlite3.connect(tmp_path / "chatbot.db")
    stored = db.execute("SELECT password_hash FROM users").fetchone()[0]
    db.close()
    assert stored != "correct horse" and stored.startswith(("scrypt:", "pbkdf2:"))


@pytest.mark.parametrize("form, message", [
    ({"username": "", "email": "a@b.co", "password": "long enough"}, b"Enter a username"),
    ({"username": "a", "email": "nope", "password": "long enough"}, b"valid email"),
    ({"username": "a", "email": "a@b.co", "password": "short"}, b"Use a password"),
])
def test_signup_validation(browser, form, message):
    response = browser.post("/signup", form)
    assert response.status_code == 400 and message in response.data


def test_username_is_unique_ignoring_case(browser):
    browser.signup("asha")
    browser.post("/logout")
    assert b"username is taken" in browser.signup("ASHA").data


def test_post_without_csrf_token_is_rejected(app):
    response = app.test_client().post("/signup", data={"username": "a"})
    assert response.status_code == 400 and b"Form expired" in response.data


def test_chat_and_history(browser):
    browser.signup()
    assert browser.post("/chatbot", {"user_input": "Hello"}).status_code == 302
    browser.post("/chatbot", {"user_input": "qwzx <script>"})
    page = browser.get("/chatbot").get_data(as_text=True)
    assert "Hello" in page and "&lt;script&gt;" in page and "<script>" not in page

    browser.post("/chat_clear")
    assert "No messages yet" in browser.get("/chatbot").get_data(as_text=True)
    assert "qwzx" in browser.get("/chat_hist").get_data(as_text=True)
    browser.post("/hist_clear")
    assert "Nothing here yet" in browser.get("/chat_hist").get_data(as_text=True)


def test_users_cannot_see_each_others_chats(browser):
    browser.signup("asha")
    browser.post("/chatbot", {"user_input": "zebra secret"})
    browser.post("/chat_clear")
    browser.post("/logout")
    browser.signup("ravi")
    assert b"zebra secret" not in browser.get("/chat_hist").data
    browser.post("/hist_clear")
    browser.post("/logout")
    browser.post("/login", {"username": "asha", "password": "correct horse"})
    assert b"zebra secret" in browser.get("/chat_hist").data


@pytest.mark.parametrize("text, message", [("   ", b"Type a message"), ("x" * 501, b"under 500")])
def test_bad_chat_input(browser, text, message):
    browser.signup()
    page = browser.post("/chatbot", {"user_input": text}, follow_redirects=True).data
    assert message in page and b"No messages yet" in page


def test_off_topic_chat_is_refused(browser, bot):
    browser.signup()
    page = browser.post("/chatbot", {"user_input": "qwzx"}, follow_redirects=True)
    assert str(escape(FALLBACK_REPLY)) in page.get_data(as_text=True)


def test_contact_sends_once(browser, sent):
    assert b"has been sent" in browser.post("/contact", CONTACT).data
    assert sent == [("Asha", "asha@example.com", "", "Hello there")]


def test_contact_rejects_blank_message(browser, sent):
    assert browser.post("/contact", {**CONTACT, "note": " "}).status_code == 400
    assert sent == []


@pytest.mark.parametrize("error, message", [
    (mailer.MailNotConfigured(), b"not set up"),
    (smtplib.SMTPAuthenticationError(535, b"no"), b"could not be sent"),
    (TimeoutError(), b"could not be sent"),
])
def test_contact_failures_are_reported(browser, app, error, message):
    def fail(*_args):
        raise error
    app.config["SEND_MAIL"] = fail
    response = browser.post("/contact", CONTACT)
    assert response.status_code == 503 and message in response.data
    assert b"Hello there" in response.data  # what was typed is kept


def test_real_mailer_refuses_without_credentials(monkeypatch):
    monkeypatch.delenv("GMAIL_USER", raising=False)
    monkeypatch.delenv("GMAIL_PASS", raising=False)
    monkeypatch.setattr(smtplib, "SMTP", lambda *a, **k: pytest.fail("opened a connection"))
    with pytest.raises(mailer.MailNotConfigured):
        mailer.send_contact("a", "a@b.co", "", "hi")


def test_secret_key_is_kept_between_restarts(tmp_path, bot, monkeypatch):
    monkeypatch.delenv("SECRET_KEY", raising=False)
    first = create_app({"INSTANCE_DIR": tmp_path}, bot=bot).config["SECRET_KEY"]
    assert create_app({"INSTANCE_DIR": tmp_path}, bot=bot).config["SECRET_KEY"] == first
