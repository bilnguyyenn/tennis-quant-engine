import os
import requests

# export DISCORD_WEBHOOK_URL=...  (never hardcode secrets)
DISCORD_WEBHOOK_URL = os.environ.get("DISCORD_WEBHOOK_URL", "")

def format_tale_of_tape(stats):
    """Creates a clean, multiline string for the Discord embed to display advanced stats."""
    return (
        f"`Rank: {stats['Rank']:<4} | Elo: {int(stats['Elo']):<4} | YTD: {stats['YTD']:<5} | Age: {stats['Age']:.1f}`\n"
        f"`Hold: {stats['Hold']:<4.1f}% | Brk: {stats['Break']:<4.1f}% | Dom: {stats['Dom']:<4.2f} | Clt: {stats['Clutch']:+.1f}`\n"
        f"`Strk: {stats['Streak']:<+4d} | L21: {stats['L21']:<4} | 3rd: {stats['Deciding']:<4.1f}% | Min: {int(stats['Mins'])}m`"
    )

def test_alert():
    if not DISCORD_WEBHOOK_URL or "PASTE_YOUR" in DISCORD_WEBHOOK_URL:
        print("⚠️ Please paste your Discord Webhook URL into the script first!")
        return

    # Using the exact stats from the Cody Wong vs Ekaterina Yashina screenshot
    stats_wong = {
        "Rank": 723, "Elo": 1284, "YTD": "13-10", "Age": 24.2,
        "Hold": 60.6, "Break": 34.6, "Dom": 0.93, "Clutch": -6.3,
        "Streak": -1, "L21": 2, "Deciding": 100.0, "Mins": 0
    }
    
    stats_yashina = {
        "Rank": 583, "Elo": 1138, "YTD": "17-15", "Age": 32.8,
        "Hold": 67.7, "Break": 36.1, "Dom": 1.02, "Clutch": -8.7,
        "Streak": -2, "L21": 4, "Deciding": 0.0, "Mins": 0
    }

    embed = {
        "title": "🚨 OPTIMIZED EDGE DETECTED: Hong Yi Cody Wong vs Ekaterina Yashina",
        "url": "https://kalshi.com/markets/kxwtamatch",
        "color": 3066993, # Green
        "fields": [
            {"name": "👑 AI Pick", "value": "**Hong Yi Cody Wong**", "inline": True},
            {"name": "🎯 Edge", "value": "**+5.3%**", "inline": True},
            {"name": "🎾 Surface", "value": "Hard", "inline": True},
            
            {"name": "🧠 AI True Prob", "value": "71.3%", "inline": True},
            {"name": "🎰 True Implied (Vig-Free)", "value": "66.0% (Kalshi: -220)", "inline": True},
            {"name": "💰 Recommended Bet", "value": "**$20.40 (2.04%)**", "inline": True},
            
            {"name": "🥊 Tale of the Tape: Hong Yi Cody Wong", "value": format_tale_of_tape(stats_wong), "inline": False},
            {"name": "🥊 Tale of the Tape: Ekaterina Yashina", "value": format_tale_of_tape(stats_yashina), "inline": False},
            
            {"name": "⏰ Match Starts", "value": "May 31, 07:00 AM ET", "inline": True},
            {"name": "🔗 Quick Links", "value": "[Kalshi Market](https://kalshi.com) • [TennisTonic H2H](https://tennistonic.com)", "inline": True}
        ],
        "footer": {"text": "Quant Tennis Engine • Auto-Scanner (TEST MESSAGE)"}
    }
    
    payload = {"embeds": [embed]}
    
    try:
        response = requests.post(DISCORD_WEBHOOK_URL, json=payload, timeout=15)
        if response.status_code in [200, 204]:
            print("✅ Test alert successfully sent to Discord!")
        else:
            print(f"⚠️ Discord returned status code: {response.status_code}")
            print(response.text)
    except Exception as e:
        print(f"❌ Failed to send Discord alert: {e}")

if __name__ == "__main__":
    test_alert()
