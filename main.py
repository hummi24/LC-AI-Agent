from dotenv import load_dotenv

#This is to read the python environment files. 
load_dotenv()
# When creating an agent we need to give it 2 minimal things: tools and LLM
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage # human message that will invoke the agent
from langchain_anthropic import ChatAnthropic
from langchain_tavily import TavilySearch

tavily = TavilySearch()

# Tool is a function that an agent can execute. Any tool implementation can be done. Gives endless possibilities of actions it can perform. 
# LLM will decide whether this tool needs to used or not based on the prompt given. 

def search(query:str) -> str:
    # This description should be explicit and unambigious so LLM has an easy time to decide whether to use it or not. 
    '''
    Tool that searches over the internet. 
    args:
        query: the to search for
    returns:
    The search result
    '''

    print(f"Searching for {query}")
    # return "Tokyo weather is sunny"
    return tavily.invoke(query)

llm = ChatAnthropic(model="claude-sonnet-4-5-20250929")
tools = [search]
agent = create_agent(model=llm, tools=tools)

def main():
    print("Hello from search-agent!")
    # result = agent.invoke({"messages":HumanMessage(content="What is the weather in Tokyo?")})
    result = agent.invoke({"messages":HumanMessage(content="Search for 3 job postings for an ai engineer using langchain in Qatar and list their details")})
    print(result)


if __name__ == "__main__":
    main()
