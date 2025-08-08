from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model='gemini-2.5-pro',temperature=0.5)
res = model.invoke('I want to develop a project using machine learnming') 

print(res.content)