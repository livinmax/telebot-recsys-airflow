import os
import requests
import logging
from typing import Dict, Any, List
from telegram import Update, InlineKeyboardMarkup, InlineKeyboardButton
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes, CallbackQueryHandler

BOT_TOKEN = os.getenv("BOT_TOKEN")
REC_API_URL = os.getenv("REC_API_URL")

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO)
logger = logging.getLogger(__name__)


PAGE_SIZE = 5

def format_recommendations_text(rec_list: List[Dict[str, Any]], start_index: int = 0, count: int = PAGE_SIZE) -> str:
    recs_to_show = rec_list[start_index:end_index]
    message_parts = []
    for i, rec in enumerate(recs_to_show):
        rank = start_index + i + 1
        vote = f"{rec.get('vote_average', 0.0):.1f}"
        year = int(rec.get('release_year')) if rec.get('release_year') else 'N/A'
        genres = rec.get('genres', 'Not filled')
        film_block = (
            f"*{rank}*. *{rec['russian_title']}* ({year})\n"
            f"  ⭐ Rate: `{vote}/10`\n"
            f"  🎭 Genres: _{genres}_\n"
            f"---")
        message_parts.append(film_block)

    return "\n".join(message_parts)


def create_keyboard(current_start: int, total_count: int) -> InlineKeyboardMarkup | None:
    keyboard = []
    if current_start + PAGE_SIZE < total_count:
        new_start = current_start + PAGE_SIZE
        remaining = total_count - new_start
        callback_data = f"MORE_FILMS_{new_start}"
        button = InlineKeyboardButton(
            text=f"⬇️ More {min(PAGE_SIZE, remaining)} movies ({remaining})",
            callback_data=callback_data)
        keyboard.append([button])

    return InlineKeyboardMarkup(keyboard) if keyboard else None


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        'Hey, send me your question...')


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        'Hey, send me your question...')


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_prompt = update.message.text
    chat_id = update.message.chat_id
    logger.info(f"Get promt from {chat_id}: '{user_prompt}'")
    await update.message.reply_text(f"⏳ Get promt from: '*{user_prompt}*'. Handle via API...",
                                    parse_mode='Markdown')

    try:
        api_payload = {"prompt": user_prompt, "user_id": chat_id}
        response = requests.post(REC_API_URL, json=api_payload, timeout=10)

        if response.status_code == 200:
            api_result = response.json()
            recommendations: List[Dict[str, Any]] = api_result.get("recommendations", [])
            sorted_recs = sorted(
                recommendations,
                key=lambda x: x.get('vote_average', 0.0),
                reverse=True)
            total_count = len(sorted_recs)

            if not sorted_recs:
                final_message = "🤷‍♂️ There is no match on your request"
                await update.message.reply_text(final_message)
                return

            context.user_data['full_recs'] = sorted_recs
            context.user_data['prompt'] = user_prompt

            formatted_list = format_recommendations_text(
                sorted_recs,
                start_index=0,
                count=PAGE_SIZE)

            initial_message = (
                f"🍿 *You recommendations: _{user_prompt}_*\n\n"
                f"{formatted_list}")

            keyboard = create_keyboard(current_start=0, total_count=total_count)
            await update.message.reply_text(
                initial_message,
                reply_markup=keyboard,
                parse_mode='Markdown')

        else:
            final_message = f"❌ **Error API:**\nService returned: {response.status_code}\nMessage: {response.text}"
            await update.message.reply_text(final_message, parse_mode='Markdown')

    except requests.exceptions.RequestException as e:
        logger.error(f"Error with API: {e}")
        final_message = f"❌ **Connection error:**\nAPI service is not available: {REC_API_URL}"
        await update.message.reply_text(final_message, parse_mode='Markdown')


async def handle_callback_query(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    if query.data.startswith("MORE_FILMS_"):
        try:
            new_start_index = int(query.data.split('_')[2])
            full_recs: List[Dict[str, Any]] = context.user_data.get('full_recs', [])
            if not full_recs:
                await query.edit_message_text("Please try again later")
                return
            total_count = len(full_recs)
            formatted_list = format_recommendations_text(
                full_recs,
                start_index=new_start_index,
                count=PAGE_SIZE)

            new_keyboard = create_keyboard(
                current_start=new_start_index,
                total_count=total_count)

            await context.bot.send_message(
                chat_id=query.message.chat_id,
                text=formatted_list,
                reply_markup=new_keyboard,
                parse_mode='Markdown')

        except Exception as e:
            logger.error(f"Error with pagination: {e}")
            await context.bot.send_message(
                chat_id=query.message.chat_id,
                text="❌ Error with page loading")


def main() -> None:
    if not BOT_TOKEN:
        logger.error("!!! BOT_TOKEN has not found in environment")
        return
    if not REC_API_URL:
        logger.error("!!! REC_API_URL has not found in environment")
        return

    application = Application.builder().token(BOT_TOKEN).build()
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    application.add_handler(CallbackQueryHandler(handle_callback_query))
    logger.info("Run bot. Start Long Polling...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == '__main__':
    main()