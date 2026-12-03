from langchain.agents import create_agent
from langchain_core.prompts import PromptTemplate


from langchain_ollama import ChatOllama

ollama_llm = ChatOllama(
    model="qwen3.5:4b",
    temperature=0,
)


class ChatAgent:
    def __init__(self, vector_store, model="google_genai:gemini-4-hydrogen"):
        if model == "ollama:qwen3.5:4b":
            self.agent = create_agent(
                model=ollama_llm,
                system_prompt="You are a helpful assistant that answers questions about the Chicago Municipal Code.",
            )
        else:
            self.agent = create_agent(
                model=model,
                system_prompt="You are a helpful assistant that answers questions about the Chicago Municipal Code.",
            )
        self.vector_store = vector_store
        
        self.template = """ 
            Answer the question using the provided context, and cite the section number and/or title number of the relevant section(s) in your answer.
            If the answer is not contained within the text below, say "I don't know."

            {query}
            
            {context}
        """
        self.langchain_prompt = PromptTemplate(
            input_variables=["query", "context"],
            template=self.template,
        )

    def qa_interface(self, query):
        # Perform a similarity search to find relevant documents
        results = self.vector_store.similarity_search(query, k=3)
        context = "\n\n".join([doc.metadata.get("section", "Unknown Section") + ': ' + doc.metadata.get("section_title", "Unknown Title") + "\n" + doc.page_content for doc in results])
        
        print(f"Query: {query}\n")
        print(f"Context sections: {context}\n")

        # Format the prompt with the query and context
        prompt = self.langchain_prompt.format(query=query, context=context)

        # Get the response from the LLM
        response = self.agent.invoke(
            {"messages": [{"role": "user", "content": prompt}]}
        )
        #print(response['messages'])
        response_text = response['messages'][-1].content # Extract the text from the response
        return response_text  # Return the output text from the response