from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langsmith import traceable

load_dotenv()

MAX_ITERATIONS = 10
MODEL = "gpt-6-luna"

# ----------- Tools (LangChain @tool decorator) -----------

@tool
def get_product_price(product: str) -> float:
    """ Look up the price of an ecommerce product in the catalog"""
    print(f"    >> Executing get_product_price(product='{product}')")
    prices = {"laptop": 1299.99, "headphones": 149.95, "keyboard": 89.50}
    return prices.get(product, 0)

@tool
def apply_discount(price: float, discount_tier: str) -> float:
    """Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold."""
    print(f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')")
    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)




# ----------------------- Agent Loop -------------------------

@traceable(name="LangChain Agent Loop")
def run_agent(question: str):
    # STEP 1: Initialize tools and the LLM and bind tools to the LLM
    tools = [get_product_price, apply_discount]
    tools_dict = {t.name: t for t in tools}

    # Initialize the LLM and bind tools to the LLM using the bind_tools() method.
    llm = init_chat_model(f"openai:{MODEL}")
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")
    print("=" * 60)

    # STEP 2: Initialize messages (system + human) for guiding the LLM response.
    messages = [
        SystemMessage(
            content=(
                "You are a helpful shopping assistant. "
                "You have access to a product catalog tool "
                "and a discount tool.\n\n"
                "STRICT RULES — you must follow these exactly:\n"
                "1. NEVER guess or assume any product price. "
                "You MUST call get_product_price first to get the real price.\n"
                "2. Only call apply_discount AFTER you have received "
                "a price from get_product_price. Pass the exact price "
                "returned by get_product_price — do NOT pass a made-up number.\n"
                "3. NEVER calculate discounts yourself using math. "
                "Always use the apply_discount tool.\n"
                "4. If the user does not specify a discount tier, "
                "ask them which tier to use — do NOT assume one."
            )
        ),
        HumanMessage(content=question),
    ]

    # STEP 3: Main Loop (ReAct Loop)
    for iteration in range(1, MAX_ITERATIONS + 1): # start from 1 instead of 0
        print(f"\n{'='*10} ITERATION {iteration} {'='*10}")

        # Step 3.1: Invoke the LLM with the current list of messages and get either a response or a tool call.
        ai_message = llm_with_tools.invoke(messages) 
        
        # Step 3.2: If the response contains tool calls, execute them and add the results to the message history.
        tool_calls = ai_message.tool_calls

        # Step 3.3: If no tool calls, i.e If the response contains a final answer, print it and break the loop.
        if not tool_calls:
            print(f"Final Answer: {ai_message.content}")
            return ai_message.content

        # Step 3.4: Process tool calls one by one
        tool_call = tool_calls[0]
        print(f"Tool Call: {tool_call}")
        tool_name = tool_call.get("name")
        tool_args = tool_call.get("args", {})
        tool_id = tool_call.get("id")

        print(f"Tool Selected: {tool_name} with arguments {tool_args} and id {tool_id}")

        # STEP 3.4.1: Extract the tool and check if the tool exists
        tool_to_use = tools_dict.get(tool_name) # get tool from the tools_dict based on the tool_name
        if not tool_to_use:
            print(f"Error: Tool '{tool_name}' not found.")
            break

        # STEP 3.4.2: Execute the tool call using the invoke method
        observation = tool_to_use.invoke(tool_args)

        # Print the tool result
        print(f"[Tool Result]: {observation}")

        # STEP 3.5: Add the LLM's tool-call message to history FIRST (so the LLM sees its own request) and then add the tool message to the list of messages
        messages.append(ai_message) # Add the LLM's tool-call message to history FIRST (so the LLM sees its own request)
        messages.append(ToolMessage(content=str(observation), tool_call_id=tool_id)) # Add the tool message to the list of messages

    print("ERROR: Max iterations reached without a final answer")
    return None
        
        
         

    



if __name__ == "__main__":
    print("Hello LangChain Agent (.bind_tools)!")
    print()
    result = run_agent("What is the price of a laptop after applying a ghub discount?")