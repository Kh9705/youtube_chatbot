from langchain_mistralai import ChatMistralAI,MistralAIEmbeddings
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

mistral_key= os.getenv("MISTRAL_API_KEY_1")

llm= ChatMistralAI(model="mistral-small",api_key= mistral_key,temperature=0.2)

print("Hello")

folder_path="faiss_index"
cleaned_api_key = mistral_key.strip()
embeddings= MistralAIEmbeddings(model="mistral-embed",api_key=cleaned_api_key)


db=FAISS.load_local(
    folder_path,
    embeddings,
    allow_dangerous_deserialization=True  
)

retreiver= db.as_retriever(search_type="similarity",search_kwargs={"k":4})

print(retreiver)

prompt=PromptTemplate(
    template=""""
            You are a helpful assistant .
            Answer only from the provided transcript context.
            If the context is insufficient justt say i dont know.

            {context}
            Question:{question}

     """,
     input_variables=['context','question']
)

def format_docs(retreived_docs):
    context_text="\n\n".join(doc.page_content for doc in retreived_docs)
    return context_text

parallel_chain=RunnableParallel({
    'context':   retreiver|RunnableLambda(format_docs),
    'question':RunnablePassthrough()

})
print(parallel_chain.invoke("Who is Demus"))

parser= StrOutputParser()

main_chain= parallel_chain|prompt|llm|parser


print(main_chain.invoke("Summarize the video "))