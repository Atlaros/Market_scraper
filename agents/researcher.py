from typing import TypedDict, List
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, END
import os
from dotenv import load_dotenv

load_dotenv()

# --- State ---
class AgentState(TypedDict):
    task: str
    plan: List[str]
    results: List[str]
    final_report: str

class ResearcherAgent:
    """
    Autonomous agent responsible for discovering new job opportunities on the web.
    Uses LangGraph to plan, search, and synthesize findings.
    """
    
    def __init__(self, api_key: str = None):
        if not api_key:
            api_key = os.getenv("GROQ_API_KEY")
            
        self.llm = ChatGroq(
            api_key=api_key,
            model_name="llama-3.3-70b-versatile",
            temperature=0
        )
        self.search_tool = DuckDuckGoSearchRun()
        
        # Build the graph
        self.workflow = self._build_graph()

    def _build_graph(self):
        """Constructs the StateGraph for the research workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("planner", self.plan_step)
        workflow.add_node("researcher", self.research_step)
        workflow.add_node("reporter", self.summarize_step)
        
        # Define edges
        workflow.set_entry_point("planner")
        workflow.add_edge("planner", "researcher")
        workflow.add_edge("researcher", "reporter")
        workflow.add_edge("reporter", END)
        
        return workflow.compile()

    # --- Node Functions ---

    def plan_step(self, state: AgentState):
        """Generates search queries based on the task."""
        print(f"🤔 Planning research for: {state['task']}")
        
        prompt = PromptTemplate(
            template="""
            You are a Senior Technical Recruiter looking for hidden job sources.
            Task: {task}
            
            Generate 3 specific, targeted search queries to find relevant job listings or company career pages.
            Return ONLY a JSON list of strings.
            Example: ["site:greenhouse.io python developer barcelona", "top AI startups madrid careers"]
            """,
            input_variables=["task"]
        )
        
        chain = prompt | self.llm | JsonOutputParser()
        try:
            plan = chain.invoke({"task": state["task"]})
            return {"plan": plan}
        except Exception as e:
            # Fallback
            return {"plan": [f"{state['task']} jobs", f"{state['task']} careers"]}

    def research_step(self, state: AgentState):
        """Executes the search plan."""
        print(f"🕵️ Executing search plan: {state.get('plan')}")
        results = []
        
        for query in state.get("plan", []):
            try:
                # Add a small delay/politeness or just run
                print(f"   🔍 Searching: {query}")
                res = self.search_tool.run(query)
                results.append(f"Query: {query}\nResult: {res}\n---")
            except Exception as e:
                print(f"   ❌ Search failed for {query}: {e}")
        
        return {"results": results}

    def summarize_step(self, state: AgentState):
        """Synthesizes search results into a final report."""
        print("📝 Summarizing findings...")
        
        prompt = PromptTemplate(
            template="""
            You are a Market Intelligence Analyst.
            Task: {task}
            
            Research Results:
            {results}
            
            INSTRUCTIONS:
            1. Analyze the search results.
            2. Extract key findings (companies hiring, specific job portals found, trends).
            3. Provide a concise markdown report with links if available.
            4. If no relevant info found, say so.
            
            REPORT:
            """,
            input_variables=["task", "results"]
        )
        
        chain = prompt | self.llm | StrOutputParser()
        report = chain.invoke({
            "task": state["task"],
            "results": "\n".join(state["results"])
        })
        
        return {"final_report": report}

    # --- Public Methods ---

    def run(self, task: str):
        """Run the full research workflow."""
        inputs = {"task": task, "plan": [], "results": [], "final_report": ""}
        config = {"recursion_limit": 10}
        
        final_state = self.workflow.invoke(inputs, config=config)
        return final_state["final_report"]
