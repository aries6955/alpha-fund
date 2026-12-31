import requests
from src.config import WEBHOOK_URL


def send_webhook_card(title: str, markdown_body: str, url: str = WEBHOOK_URL) -> bool:
    if not url:
        return False
    payload = {
        "msg_type": "interactive",
        "card": {
            "header": {"title": {"tag": "plain_text", "content": title}},
            "elements": [{"tag": "markdown", "content": markdown_body}],
        },
    }
    resp = requests.post(url, json=payload, timeout=10)
    return 200 <= resp.status_code < 300
