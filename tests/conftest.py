import os
import re

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "3")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pytest

from main import create_app
from nlu import IntentBot


@pytest.fixture(scope="session")
def bot():
    """The model committed to the repository."""
    return IntentBot.load()


@pytest.fixture
def sent():
    return []


@pytest.fixture
def app(tmp_path, bot, sent):
    return create_app({"TESTING": True, "INSTANCE_DIR": tmp_path,
                       "SEND_MAIL": lambda *args: sent.append(args)}, bot=bot)


class Browser:
    """Test client that fills in the CSRF token the way a real form does."""

    def __init__(self, app):
        self.client = app.test_client()

    def get(self, url, **kwargs):
        return self.client.get(url, **kwargs)

    def token(self):
        page = self.client.get("/contact").get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)

    def post(self, url, data=None, **kwargs):
        return self.client.post(url, data={**(data or {}), "csrf_token": self.token()}, **kwargs)

    def signup(self, username="asha", password="correct horse"):
        return self.post("/signup", {"username": username, "password": password,
                                     "email": f"{username}@example.com"})


@pytest.fixture
def browser(app):
    return Browser(app)
