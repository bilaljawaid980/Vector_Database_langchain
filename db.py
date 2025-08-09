from langchain.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings


vector_store=Chroma(
    embedding_function=OpenAIEmbeddings(),
    persist_directory='chroma_db',
    collection_name='sample' 
)