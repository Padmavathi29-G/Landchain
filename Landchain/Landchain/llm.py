from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

llm = GoogleGenerativeAI(
    model = "gemini-2.5-pro"
)
res = llm.invoke('Intresting story in 2 lines') #Asking question

print(res)