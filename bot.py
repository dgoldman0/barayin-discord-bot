# sweep_bot.py
import os
import logging
from datetime import timedelta
from typing import Dict, List

import discord
from discord.ext import tasks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
log = logging.getLogger("sweep-bot")

class SweepBot(discord.Client):
    def __init__(
        self,
        *,
        monitored_channel_ids: List[int],
        sweep_interval_seconds: int = 300,          # how often to sweep
        startup_lookback_minutes: int = 10,         # how far back to look on startup
        max_messages_per_channel: int = 500,        # cap per sweep to be gentle on rate limits
        **options
    ):
        super().__init__(**options)
        self.monitored_channel_ids = monitored_channel_ids
        self.startup_lookback = timedelta(minutes=startup_lookback_minutes)
        self.max_messages_per_channel = max_messages_per_channel
        self._last_seen: Dict[int, discord.utils.utcnow().__class__] = {}

        # set initial interval; can be changed at runtime if desired
        self.sweep_recent_activity.change_interval(seconds=sweep_interval_seconds)

    async def setup_hook(self):
        # start the loop once the client is ready
        self.sweep_recent_activity.start()

    async def on_ready(self):
        log.info(f"Logged in as {self.user} (ID: {self.user.id})")
        log.info(f"Monitoring {len(self.monitored_channel_ids)} channel(s).")

    @tasks.loop(seconds=30)
    async def sweep_recent_activity(self):
        """Periodically sweep monitored channels for new messages."""
        now = discord.utils.utcnow()

        for channel_id in self.monitored_channel_ids:
            try:
                channel = self.get_channel(channel_id) or await self.fetch_channel(channel_id)

                # Only text-y places (TextChannel or Thread)
                if not isinstance(channel, (discord.TextChannel, discord.Thread)):
                    log.info(f"Skipping non-text channel {channel_id}")
                    continue

                after_ts = self._last_seen.get(channel_id, now - self.startup_lookback)
                newest_ts = after_ts
                count = 0

                # oldest_first=True ensures stable checkpointing
                async for message in channel.history(
                    limit=self.max_messages_per_channel,
                    after=after_ts,
                    oldest_first=True
                ):
                    count += 1
                    if message.created_at > newest_ts:
                        newest_ts = message.created_at

                    # 🔧 placeholder: your future processing goes here
                    # e.g., enqueue to a worker, analyze content, etc.
                    process_message(message)

                # advance checkpoint even if no messages appeared
                self._last_seen[channel_id] = newest_ts
                log.info(f"[#{channel.name}] swept {count} new messages since {after_ts.isoformat()}")

            except Exception:
                log.exception(f"Error while sweeping channel {channel_id}")

    @sweep_recent_activity.before_loop
    async def before_sweep(self):
        await self.wait_until_ready()
        log.info("Starting sweep loop…")


def parse_channel_ids(env_value: str) -> List[int]:
    parts = [p.strip() for p in env_value.split(",") if p.strip()]
    return [int(p) for p in parts]


def main():
    token = os.environ["DISCORD_TOKEN"]

    # Supply channel IDs via env or hardcode below.
    env_ids = os.getenv("MONITORED_CHANNEL_IDS", "")
    monitored_ids = parse_channel_ids(env_ids) if env_ids else [
        1410007094144405635
    ]

    intents = discord.Intents.default()
    intents.guilds = True
    intents.messages = True
    intents.message_content = True  # enable in Developer Portal for reading message content/history

    bot = SweepBot(
        monitored_channel_ids=monitored_ids,
        sweep_interval_seconds=30,        # every 5 minutes
        startup_lookback_minutes=10,       # first sweep looks back 10 minutes
        max_messages_per_channel=500,      # cap per sweep
        intents=intents,
    )

    bot.run(token)


if __name__ == "__main__":
    main()
