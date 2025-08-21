import pinecone
import os
from dotenv import load_dotenv
load_dotenv()
from pinecone import Pinecone, ServerlessSpec
# Initialize Pinecone
pc = Pinecone(
        api_key=os.environ.get("PINECONE_API_KEY")
    )
index_name = "first-index"
pc.delete_collection(index_name)
# index_info = pc.describe_index(index_name)
# pinecone.init(api_key=os.environ['PINECONE_API_KEY'], environment=index_info)

# Connect to your index
index = pinecone.Index(index_name)

# Delete all records
index.delete(delete_all=True)

print("All records deleted successfully!")
