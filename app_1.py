import os
import openai
import langchain
import pinecone 
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.document_transformers import doctran_text_extract
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Pinecone
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pinecone import Pinecone
from langchain.llms import OpenAI
from langchain_pinecone import PineconeVectorStore
from langchain.chains.question_answering import load_qa_chain
from langchain_openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()

## Lets Read the document
def read_doc(directory):
    file_loader=PyPDFDirectoryLoader(directory)
    documents=file_loader.load()
    return documents

doc=read_doc('documents/')
# print(len(doc))
# exit(1)

## Divide the docs into chunks
### https://api.python.langchain.com/en/latest/text_splitter/langchain.text_splitter.RecursiveCharacterTextSplitter.html#
def chunk_data(docs,chunk_size=1000,chunk_overlap=0):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
    doc=text_splitter.split_documents(docs)
    return doc

documents=chunk_data(docs=doc)
# documents
# print(len(documents))
# exit(1)

embeddings=OpenAIEmbeddings(api_key=os.environ['OPENAI_API_KEY'])
# print(embeddings)
# print(len(embeddings))
# exit(1)
# embeddings

vectors=embeddings.embed_query("How are you?")
# len(vectors)

## Vector Search DB In Pinecone
# pc = Pinecone(api_key="pcsk_3i9iAC_MYNoCMEucG2VUrz8cnGkcgHQhoGgjy1PWuFDXSUEU6XwAuuBcHL6GjW2tDiDyDP")
pc = Pinecone(api_key = os.environ['PINECONE_API_KEY'])
index_name = "blogbuddy"
index_info = pc.describe_index(index_name)
# print(pc.list_indexes())
# print("Environment: ", index_info)

# index = Pinecone.from_documents(doc, embeddings, index_name=index_name)
vectorstore_from_texts = PineconeVectorStore.from_documents(
    doc,
    index_name=index_name,
    embedding=embeddings
)
vectorstore_from_texts

## Cosine Similarity Retreive Results from VectorDB
def retrieve_query(query,k=2):
    matching_results=vectorstore_from_texts.similarity_search(query,k=k)
    return matching_results

# llm=OpenAI(model_name="gpt-3.5-turbo-instruct",temperature=0.5)
llm=OpenAI(model_name="gpt-3.5-turbo-instruct",temperature=0.5)
chain=load_qa_chain(llm,chain_type="stuff")

## Search answers from VectorDB
def retrieve_answers(query):
    doc_search=retrieve_query(query)
    # print(doc_search)
    response=chain.run(input_documents=doc_search,question=query)
    return response

choice = 'y'
while(choice.lower().strip(" ") != 'q'):
    os.system('cls')
    print("\n---------------------\n")
    our_query = input("\nEnter your Query:\n")
    answer = retrieve_answers(our_query)
    print(answer)
    choice = input("To Quit(q): \n")
print("\n---------------------\n")
print("\nThanks for using this LLM!")