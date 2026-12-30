# from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
from langchain_tavily import TavilySearch 

load_dotenv()

# tavily = TavilyClient()

# @tool
# def search(query: str) -> str:
#     """
#     Tool that searches the web for the given query and responds in 1-2 sentences.
#     @param query: The query to search for
#     @return: The results of the search formatted as a readable response in 1-2 sentences.
#     """

#     # print(f"Searching for query, {query}")
#     # return "Tokyo weather is Sunny!"
#     return tavily.search(query=query)

llm = ChatOpenAI(model="gpt-6-luna")
tools = [TavilySearch()]

agent = create_agent(model=llm, tools=tools)

def main():
    # print(agent.invoke({"input": "Tokyo"}))
    print("Hello world from the main function.")
    result = agent.invoke({"messages": HumanMessage(content="What is the weather in Tokyo?")})
    # print(result)
    print(result)

main()