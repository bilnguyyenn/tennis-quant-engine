"""Tiny Discord webhook helper shared by update_all.py and discord_bot.py.

Webhook URL comes from the DISCORD_WEBHOOK_URL environment variable — never
hardcode it. All functions are best-effort: they print a warning and return
False on failure, never raise into the caller.
"""

import os

import requests


def webhook_url():
    return os.environ.get("DISCORD_WEBHOOK_URL", "")


def post_webhook(message, title=None, color=3066993):
    """Post a simple embed to the configured Discord webhook. Returns bool."""
    url = webhook_url()
    if not url or "PASTE_YOUR" in url:
        return False
    embed = {"description": str(message)[:3900], "color": color}
    if title:
        embed["title"] = str(title)[:250]
    try:
        requests.post(url, json={"embeds": [embed]}, timeout=15)
        return True
    except Exception as e:
        print(f"⚠️ notify: Discord post failed ({e})")
        return False


def post_failure(step, detail=""):
    return post_webhook(f"**{step}** failed.\n{detail}".strip(),
                        title="🛑 Tennis engine: pipeline failure", color=15158332)


def post_success(summary):
    return post_webhook(summary, title="✅ Tennis engine: weekly refresh complete")
