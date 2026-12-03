 #!/usr/bin/env python3

from pathlib import Path
from langchain_core.documents import Document

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from chat_agent import ChatAgent

import gradio as gr
from gradio.components import Textbox
import argparse
import file_parser

def main():


    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-file", help="Path to the batch file containing queries", required=False, action="store")
    parser.add_argument('--municipal_code_text_file', help='Path to the Chicago Municipal Code text file', required=False, action='store', default='chicago-il-1.txt')
    parser.add_argument("--vector-store-file", help="Path to the vector store file", required=False, action="store")
    parser.add_argument("--model", help="Model to use for the chat agent", required=False, action="store", default="google_genai:gemini-4-hydrogen")
    args = parser.parse_args()
    batch_file = args.batch_file
    model = args.model

    source_path = Path(__file__).with_name(args.municipal_code_text_file)
    text = source_path.read_text(encoding="utf-8", errors="ignore")

    #parse the text file using the co-pilot parser function
    sections = file_parser.parse_sections(text)
    print(f"Parsed {len(sections)} sections from the municipal code.")


    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        add_start_index=True,
    )
    docs = text_splitter.split_documents(sections)

    print(f"Parsed {len(sections)} sections into {len(docs)} chunks.")



    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2", model_kwargs={"device": "mps"}, show_progress=True)

    #query_embedding = embeddings.embed_query("What is a sentence embedding?")
    #doc_embeddings = embeddings.embed_documents([doc.page_content for doc in docs[0:100]])

    if args.vector_store_file and Path(args.vector_store_file).exists():
        vector_store = InMemoryVectorStore.load(args.vector_store_file, embeddings)
        print(f"Loaded vector store from {args.vector_store_file}")
    else:
        vector_store = InMemoryVectorStore(embeddings)
        vector_store.add_documents(docs)  # Add documents to the vector store
        print('documents loaded into vector store')
        vector_store.dump("vector_store.pkl")  # Save the vector store to a file

    #results = docsearch.similarity_search("Can i have a nuclear weapon in Chicago?", k=3)
    #for doc in results:
    #    print("--------------------")
    #    print(doc.page_content, doc.metadata)
    #    print("--------------------")

    
    chat_agent = ChatAgent(vector_store=vector_store, model=model)

    if batch_file:
        
        # Read queries from the batch file and process them
        with open(batch_file, 'r') as f:
            queries = f.readlines()

        for query in queries:
            query = query.strip()
            if query:
                answer = chat_agent.qa_interface(query)
                print(f"Answer: {answer}\n")


    else:    

        demo=gr.Interface(fn=chat_agent.qa_interface, 
                     inputs=Textbox(lines=2), 
                     outputs=Textbox(lines=10), 
                     title="Chicago Municipal Code Q&A", 
                     description="Ask questions about the Chicago Municipal Code.")

        demo.launch(server_name="127.0.0.1", server_port= 7860)
    



if __name__ == "__main__":
    main()

