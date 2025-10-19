
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import FAISS

import os
from dotenv import load_dotenv

load_dotenv()

mistral_key= os.getenv("MISTRAL_API_KEY_1")



video_id = "Gfr50f6ZBvo" # "Introduction to RAG"
try:
    # --- CHANGE 1: Create an instance of the class ---
    api_instance = YouTubeTranscriptApi()
    
    # --- CHANGE 2: Call the .fetch() method on the instance ---
    # This now returns a list of snippet objects
    transcript_list = api_instance.fetch(video_id)

    # Your original code for flattening the text
    # We just change chunk["text"] to chunk.text
    transcript = " ".join(chunk.text for chunk in transcript_list)
   

except TranscriptsDisabled:
    print(f"No captions available for this video (ID: {video_id}).")
except Exception as e:
    print(f"An error occurred: {e}")

splitter= RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

chunks= splitter.create_documents([transcript])

print(len(chunks))

cleaned_api_key = mistral_key.strip()
embeddings= MistralAIEmbeddings(model="mistral-embed",api_key=cleaned_api_key)


vector_store= FAISS.from_documents(chunks,embeddings)

# ---  SAVE THE VECTOR STORE ---s
vector_store.save_local("faiss_index")

print("--- Indexing complete! Vector store saved to 'faiss_index' folder. ---")