"""Web app. Loads the trained model and serves the chatbot.

    python main.py
"""
import functools
import logging
import os
import secrets
import smtplib
from pathlib import Path

from dotenv import load_dotenv
from flask import (Flask, current_app, flash, g, redirect, render_template, request,
                   session, url_for)
from flask_wtf.csrf import CSRFError, CSRFProtect

import mailer
from nlu import ROOT, IntentBot
from storage import Storage

MAX_MESSAGE = 500
MIN_PASSWORD = 8
log = logging.getLogger(__name__)


def _secret_key(instance):
    """SECRET_KEY if set, otherwise a random key kept in instance/ so logins survive restarts."""
    if os.environ.get("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = instance / "secret_key"
    if not path.exists():
        path.write_text(secrets.token_hex(32), encoding="utf-8")
    return path.read_text(encoding="utf-8")


def login_required(view):
    @functools.wraps(view)
    def wrapped(*args, **kwargs):
        if g.username is None:
            flash("Please log in first.")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def _sign_in(user_id):
    session.clear()
    session["user_id"] = user_id
    return redirect(url_for("home"))


def create_app(config=None, bot=None):
    app = Flask(__name__)
    app.config.update(
        INSTANCE_DIR=ROOT / "instance",
        MAX_CONTENT_LENGTH=64 * 1024,
        SESSION_COOKIE_SAMESITE="Lax",
        SEND_MAIL=mailer.send_contact,
    )
    app.config.update(config or {})
    instance = Path(app.config["INSTANCE_DIR"])
    instance.mkdir(parents=True, exist_ok=True)
    if not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = _secret_key(instance)

    CSRFProtect(app)
    store = Storage(instance / "chatbot.db")
    bot = bot or IntentBot.load()

    @app.before_request
    def load_user():
        user_id = session.get("user_id")
        g.username = store.username(user_id) if user_id else None

    @app.errorhandler(CSRFError)
    def expired_form(_error):
        return render_template("message.html", title="Form expired",
                               body="Reload the page and submit the form again."), 400

    @app.errorhandler(413)
    def too_large(_error):
        return render_template("message.html", title="Too large",
                               body="That submission is too big. Shorten it and try again."), 413

    @app.route("/")
    def first():
        return render_template("first.html")

    @app.route("/getstarted")
    def second():
        return render_template("second.html")

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if request.method == "GET":
            return render_template("signup.html")
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        error = None
        if not 1 <= len(username) <= 40:
            error = "Enter a username of at most 40 characters."
        elif "@" not in email or len(email) > 254:
            error = "Enter a valid email address."
        elif not MIN_PASSWORD <= len(password) <= 128:
            error = f"Use a password of {MIN_PASSWORD} to 128 characters."
        else:
            user_id = store.create_user(username, email, password)
            if user_id:
                return _sign_in(user_id)
            error = "That username is taken."
        flash(error)
        return render_template("signup.html", username=username, email=email), 400

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            return render_template("login.html")
        username = request.form.get("username", "").strip()
        user_id = store.authenticate(username, request.form.get("password", ""))
        if user_id:
            return _sign_in(user_id)
        flash("Wrong username or password.")
        return render_template("login.html", username=username), 401

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("first"))

    @app.route("/home")
    @login_required
    def home():
        return render_template("main1.html")

    @app.route("/about")
    def about():
        return render_template("about.html", intent_count=len(bot.classes))

    @app.route("/chatbot", methods=["GET", "POST"])
    @login_required
    def chatbot():
        if request.method == "POST":
            text = request.form.get("user_input", "").strip()
            if not text:
                flash("Type a message first.")
            elif len(text) > MAX_MESSAGE:
                flash(f"Keep messages under {MAX_MESSAGE} characters.")
            else:
                store.add_message(session["user_id"], text, bot.reply(text).text)
            # Redirect so that reloading the page does not send the message again.
            return redirect(url_for("chatbot", _anchor="latest"))
        return render_template("chatbot.html", messages=store.messages(session["user_id"]),
                               max_message=MAX_MESSAGE)

    @app.route("/chat_clear", methods=["POST"])
    @login_required
    def chat_clear():
        store.archive_chat(session["user_id"])
        return redirect(url_for("chatbot"))

    @app.route("/chat_hist")
    @login_required
    def chat_hist():
        return render_template("hist.html",
                               messages=store.messages(session["user_id"], archived=True))

    @app.route("/hist_clear", methods=["POST"])
    @login_required
    def hist_clear():
        store.clear_history(session["user_id"])
        return redirect(url_for("chat_hist"))

    @app.route("/contact", methods=["GET", "POST"])
    def contact():
        if request.method == "GET":
            return render_template("contact.html", form={})
        fields = {k: request.form.get(k, "").strip() for k in ("name", "email", "phone", "note")}
        status = 400
        if not fields["name"] or "@" not in fields["email"] or not fields["note"]:
            flash("Name, a valid email address and a message are required.")
        elif len(fields["note"]) > 5000:
            flash("Keep the message under 5000 characters.")
        else:
            status = 503
            try:
                current_app.config["SEND_MAIL"](*fields.values())
                return render_template("thankyou_contact.html")
            except mailer.MailNotConfigured:
                flash("Email is not set up on this server, so your message was not sent.")
            except (OSError, smtplib.SMTPException):
                log.exception("Contact form email failed")
                flash("Your message could not be sent. Please try again later.")
        return render_template("contact.html", form=fields), status

    return app


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    logging.basicConfig(level=logging.INFO)
    load_dotenv(ROOT / ".env")
    try:
        application = create_app()
    except (RuntimeError, LookupError) as error:
        # LookupError is NLTK's way of saying the WordNet data is missing.
        raise SystemExit(f"Could not start: {error}")
    application.run(port=int(os.environ.get("PORT", 5000)))
