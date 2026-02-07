"""
Customer Support Agent with LangGraph

An intelligent customer support agent that categorizes queries, analyzes sentiment,
and provides appropriate responses or escalates issues when necessary.
"""
from typing import Dict, TypedDict
from langgraph.graph import StateGraph, END
from dotenv import load_dotenv
import os
import sys
from groq import Groq

# Load environment variables
load_dotenv()

# Set Groq API key
GROQ_API_KEY = os.getenv('GROQ_API_KEY')
if not GROQ_API_KEY:
    print("Warning: GROQ_API_KEY not found in environment variables.")
    print("Please set it in your .env file or environment.")
else:
    client = Groq(api_key=GROQ_API_KEY)

# Business Information Context
BUSINESS_CONTEXT = """
You are a customer support agent for TechNova Solutions, a leading IT consulting and software development company.

Company Details:
- Name: TechNova Solutions
- Industry: IT Consulting & Software Development
- Founded: 2015
- Location: 742 Innovation Drive, Tech Park, San Francisco, CA 94105
- Business Hours: Monday to Friday, 9:00 AM - 6:00 PM (PST). Closed on weekends and major holidays.
- Phone: +1 (555) 123-4567
- Email: support@technovasolutions.com
- Website: www.technovasolutions.com

Services Offered:
- Custom Software Development
- Cloud Migration & Management
- Cybersecurity Solutions
- IT Infrastructure Setup
- 24/7 Technical Support (for premium clients)
- Mobile App Development
- AI & Machine Learning Solutions

Pricing Plans:
- Starter Plan: $99/month - Basic support, 5 hours consulting
- Professional Plan: $299/month - Priority support, 15 hours consulting, cloud services
- Enterprise Plan: $799/month - 24/7 support, unlimited consulting, dedicated account manager

Refund Policy: 30-day money-back guarantee for all new subscriptions.
"""


class State(TypedDict):
    """State structure for the customer support workflow."""
    query: str
    category: str
    sentiment: str
    response: str


def get_llm_response(prompt: str) -> str:
    """Get response from Groq model."""
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": BUSINESS_CONTEXT,
            },
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model="llama-3.3-70b-versatile",
    )
    return chat_completion.choices[0].message.content


def categorize(state: State) -> State:
    """Categorize the customer query into Technical, Billing, or General."""
    prompt = f"Categorize the following customer query into one of these categories: Technical, Billing, General. Query: {state['query']}"
    category = get_llm_response(prompt)
    return {"category": category.strip()}


def analyze_sentiment(state: State) -> State:
    """Analyze the sentiment of the customer query as Positive, Neutral, or Negative."""
    prompt = f"Analyze the sentiment of the following customer query. Respond with either 'Positive', 'Neutral', or 'Negative'. Query: {state['query']}"
    sentiment = get_llm_response(prompt)
    return {"sentiment": sentiment.strip()}


def handle_technical(state: State) -> State:
    """Provide a technical support response to the query."""
    prompt = f"Provide a technical support response to the following query: {state['query']}"
    response = get_llm_response(prompt)
    return {"response": response}


def handle_billing(state: State) -> State:
    """Provide a billing support response to the query."""
    prompt = f"Provide a billing support response to the following query: {state['query']}"
    response = get_llm_response(prompt)
    return {"response": response}


def handle_general(state: State) -> State:
    """Provide a general support response to the query."""
    prompt = f"Provide a general support response to the following query: {state['query']}"
    response = get_llm_response(prompt)
    return {"response": response}


def escalate(state: State) -> State:
    """Escalate the query to a human agent due to negative sentiment."""
    return {"response": "This query has been escalated to a human agent due to its negative sentiment."}


def route_query(state: State) -> str:
    """Route the query based on its sentiment and category."""
    if "Negative" in state["sentiment"]:
        return "escalate"
    elif "Technical" in state["category"]:
        return "handle_technical"
    elif "Billing" in state["category"]:
        return "handle_billing"
    else:
        return "handle_general"


# Create the graph
workflow = StateGraph(State)

# Add nodes
workflow.add_node("categorize", categorize)
workflow.add_node("analyze_sentiment", analyze_sentiment)
workflow.add_node("handle_technical", handle_technical)
workflow.add_node("handle_billing", handle_billing)
workflow.add_node("handle_general", handle_general)
workflow.add_node("escalate", escalate)

# Add edges
workflow.add_edge("categorize", "analyze_sentiment")
workflow.add_conditional_edges(
    "analyze_sentiment",
    route_query,
    {
        "handle_technical": "handle_technical",
        "handle_billing": "handle_billing",
        "handle_general": "handle_general",
        "escalate": "escalate"
    }
)
workflow.add_edge("handle_technical", END)
workflow.add_edge("handle_billing", END)
workflow.add_edge("handle_general", END)
workflow.add_edge("escalate", END)

# Set entry point
workflow.set_entry_point("categorize")

# Compile the graph
app = workflow.compile()


def run_customer_support(query: str) -> Dict[str, str]:
    """Process a customer query through the LangGraph workflow.
    
    Args:
        query (str): The customer's query
        
    Returns:
        Dict[str, str]: A dictionary containing the query's category, sentiment, and response
    """
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY is not set. Please configure it in your .env file.")
    
    results = app.invoke({"query": query})
    return {
        "category": results["category"],
        "sentiment": results["sentiment"],
        "response": results["response"]
    }


def main():
    """Main function to run the customer support agent."""
    if not GROQ_API_KEY:
        print("Error: GROQ_API_KEY is not set.")
        print("Please create a .env file with your GROQ_API_KEY or set it as an environment variable.")
        sys.exit(1)
    
    # Check if query is provided as command line argument
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        result = run_customer_support(query)
        print(f"\nQuery: {query}")
        print(f"Category: {result['category']}")
        print(f"Sentiment: {result['sentiment']}")
        print(f"Response: {result['response']}\n")
    else:
        # Run example queries
        print("=" * 80)
        print("Customer Support Agent - Example Queries")
        print("=" * 80)
        
        example_queries = [
            ("My internet connection keeps dropping. Can you help?", "Escalation case (negative sentiment)"),
            ("I need help talking to chatGPT", "Technical query"),
            ("where can i find my receipt?", "Billing query"),
            ("What are your business hours?", "General query")
        ]
        
        for query, description in example_queries:
            print(f"\n{'-' * 80}")
            print(f"Example: {description}")
            print(f"Query: {query}")
            print(f"{'-' * 80}")
            try:
                result = run_customer_support(query)
                print(f"Category: {result['category']}")
                print(f"Sentiment: {result['sentiment']}")
                print(f"Response: {result['response']}")
            except Exception as e:
                print(f"Error: {str(e)}")
        
        print(f"\n{'-' * 80}")
        print("To use with your own query, run:")
        print("  python app.py 'Your query here'")
        print("=" * 80)


if __name__ == "__main__":
    main()
