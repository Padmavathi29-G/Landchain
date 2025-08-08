from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
load_dotenv()

documents=[
    'Narendra Modi is the prime minister',
    'Rahul gandhi is the leader of the opposition',
    'Amith shah is the unio of Home minster',
    'Malli karjun kharge is the president of india',
    'Yogi Adityanath is the cheif minister',
    'Aravind kejriwal is the cheif minister',
    'Mamatha benerjee is the cheif minister',
    'Shard pawar is the senior leader',
    'Nitish kumar is the cheif minsiter of bihar'
]

query = 'Who is narendra modi'

embeddings  = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001"
)
doc_embeddings = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)

res = cosine_similarity([query_embedding],doc_embeddings)[0]
index,score = sorted(list(enumerate(res)),key = lambda x:x[1])[-1]

print(query)
print(documents[index])
print('similarity score is:',score)