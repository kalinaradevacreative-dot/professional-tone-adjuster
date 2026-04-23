import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
import gradio as gr

# 1. API ключа от .env файла
load_dotenv()

# 2. Настройка на Промпта
prompt_template_str = """Your task is to convert casual messages to professional tone.
Casual message: {message}
"""
prompt_template = PromptTemplate.from_template(prompt_template_str)

# 3. Инициализираме модела (използваме ChatOpenAI за по-голяма стабилност)
model = ChatOpenAI(model="gpt-4o-mini")

# 4. Функция за обработка на съобщението
def adjust_tone(message):
    try:
        # Проверка дали ключът е зареден
        if not os.getenv("OPENAI_API_KEY"):
            return "Грешка: Не е намерен OpenAI API ключ във файла .env!"
            
        prompt = prompt_template.format(message=message)
        response = model.invoke(prompt)
        return response.content
    except Exception as e:
        return f"Възникна грешка: {str(e)}"

# 5. Gradio
demo = gr.Interface(
    fn=adjust_tone,
    inputs=[gr.Textbox(label="Casual Message (Напиши нещо тук)", lines=2)],
    outputs=[gr.Textbox(label="Professional Version", lines=3)],
    flagging_mode="never",
    title="Professional Tone Adjuster",
    description="Това приложение превръща неформални съобщения в професионални с помощта на GPT-4o-mini."
)

# 6. Стартиране
if __name__ == "__main__":
    demo.launch()
