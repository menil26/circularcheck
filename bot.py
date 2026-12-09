import os
import asyncio
import logging
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)
from ingest import ingest_circulars
from rag import answer_question

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logging.getLogger("httpx").setLevel(logging.WARNING)

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    welcome_text = (
        "Welcome to CircularCheck!\n\n"
        "Ask me any question about college circulars (exam dates, fees, hall tickets, holidays, scholarships).\n"
        "Every answer includes the official circular name and page number."
    )
    await update.message.reply_text(welcome_text)


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    help_text = (
        "How to use CircularCheck:\n"
        "- Type your question in plain English (or Tamil).\n"
        "- Example: What is the last date to pay semester exam fees?\n"
        "- If an answer is not in official circulars, I will let you know instead of guessing."
    )
    await update.message.reply_text(help_text)


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    question = update.message.text.strip()
    print(f"Received from Telegram: {question}")
    await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

    try:
        reply = await asyncio.to_thread(answer_question, question)
    except Exception as e:
        print(f"Error answering question: {e}")
        reply = f"Temporary error processing your question: {type(e).__name__}. Please try again in a few seconds."

    await update.message.reply_text(reply)


def main() -> None:
    if not BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN is missing in .env")

    ingest_circulars()

    app = ApplicationBuilder().token(BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", help_command))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    print("CircularCheck Telegram Bot is running...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()