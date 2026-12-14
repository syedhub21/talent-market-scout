import streamlit as st
import json
import uuid
import os
from graph import build_graph
from memory import FileStore
from langgraph.types import Command

# --- Page Config ---
st.set_page_config(page_title="Talent Market Scout", layout="wide", page_icon="🕵️")

# --- Load Secrets (for Streamlit Cloud) or .env (for local) ---
from dotenv import load_dotenv
load_dotenv()

# --- Initialize Session State ---
if "graph" not in st.session_state:
    store = FileStore(os.getenv("SCOUT_STORE_PATH", ".cache/long_term_memory.json"))
    st.session_state.graph = build_graph(store=store)
    
if "thread_id" not in st.session_state:
    st.session_state.thread_id = "streamlit-demo-user"
    
if "step" not in st.session_state:
    st.session_state.step = "request" # request, clarify, plan, brief
    
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# --- Helper to run graph and handle interrupts ---
def run_graph_step(resume_payload=None):
    cfg = {"configurable": {"thread_id": st.session_state.thread_id, "user_id": st.session_state.input_user_id}}
    
    if resume_payload is None:
        # Initial run
        req = {
            "role": st.session_state.input_role,
            "location": st.session_state.input_location,
            "details": st.session_state.input_details
        }
        if st.session_state.input_currency:
            req["currency"] = st.session_state.input_currency
            
        result = st.session_state.graph.invoke({"request": req}, cfg)
    else:
        # Resume run
        result = st.session_state.graph.invoke(Command(resume=resume_payload), cfg)
        
    st.session_state.last_result = result
    
    # Check for interrupt
    if "__interrupt__" in result:
        interrupt_val = result["__interrupt__"][0].value
        # Distinguish between the two pauses based on the keys present
        if "plan" in interrupt_val:
            st.session_state.step = "plan"
        else:
            st.session_state.step = "clarify"
    else:
        st.session_state.step = "brief"

# --- Sidebar: Inputs ---
with st.sidebar:
    st.title("🕵️ Talent Market Scout")
    st.markdown("Enter a hiring request to generate an evidence-backed market brief.")
    
    st.session_state.input_role = st.text_input("Role", value="Data Analyst")
    st.session_state.input_location = st.text_input("Location", value="Bangalore")
    st.session_state.input_currency = st.text_input("Currency (Optional)", placeholder="e.g. USD")
    st.session_state.input_details = st.text_area("Details (Optional)", height=100)
    st.session_state.input_user_id = st.text_input("User ID (for memory)", value="demo-user")
    
    if st.button("Start New Search", type="primary", use_container_width=True):
        st.session_state.thread_id = uuid.uuid4().hex   # isolate each search
        st.session_state.step = "request"
        run_graph_step()
        st.rerun()

    st.divider()
    st.caption("Long-term memory is active. Preferences like currency are remembered across runs.")

# --- Main Area: Dynamic Steps ---
if st.session_state.step == "request":
    st.header("Ready to Search")
    st.info("Fill out the sidebar and click **Start New Search** to begin.")

elif st.session_state.step == "clarify":
    st.header("🔍 Clarifying Questions")
    st.warning("The agent needs a bit more detail to give you an accurate brief.")
    
    interrupt_val = st.session_state.last_result["__interrupt__"][0].value
    questions = interrupt_val.get("questions", [])
    
    for q in questions:
        st.markdown(f"- **{q}**")
        
    st.markdown("### Your Answers")
    st.caption("Please provide answers in JSON format. Example: `{\"role\": \"Software Engineer\", \"location\": \"Austin\"}`")
    
    answers_json = st.text_area("Answers", value=json.dumps({"role": "Software Engineer", "location": "Austin"}, indent=2), height=150)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Submit Answers", type="primary", use_container_width=True):
            try:
                payload = json.loads(answers_json)
                run_graph_step(resume_payload=payload)
                st.rerun()
            except json.JSONDecodeError:
                st.error("Invalid JSON. Please check your formatting.")
    with col2:
        if st.button("Skip / Use Defaults", use_container_width=True):
            run_graph_step(resume_payload={"skipped": True})
            st.rerun()

elif st.session_state.step == "plan":
    st.header("📋 Approve Search Plan")
    st.info("The agent has drafted a search plan. You can edit it or approve it as-is.")
    
    interrupt_val = st.session_state.last_result["__interrupt__"][0].value
    plan = interrupt_val.get("plan", {})
    
    plan_json = st.text_area("Edit Plan (JSON)", value=json.dumps(plan, indent=2), height=400)
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Approve & Fetch", type="primary", use_container_width=True):
            run_graph_step(resume_payload={"approved": True})
            st.rerun()
    with col2:
        if st.button("Apply Edits & Fetch", use_container_width=True):
            try:
                edited_plan = json.loads(plan_json)
                run_graph_step(resume_payload={"approved": True, "edit": edited_plan})
                st.rerun()
            except json.JSONDecodeError:
                st.error("Invalid JSON in plan editor.")

elif st.session_state.step == "brief":
    st.header("📊 Market Brief")
    result = st.session_state.last_result
    brief = result.get("brief", {})
    
    if brief:
        st.subheader(brief.get("recommendations", {}).get("suggested_title", "Market Brief"))
        st.write(brief.get("summary", ""))
        
        st.divider()
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Insights")
            for insight in brief.get("insights", []):
                conf = insight.get("confidence", "Medium")
                color = "green" if conf == "High" else ("orange" if conf == "Medium" else "red")
                st.markdown(f"<span style='color:{color}; font-weight:bold;'>[{conf}]</span> {insight.get('finding', '')}", unsafe_allow_html=True)
        
        with col2:
            st.subheader("Recommendations")
            recs = brief.get("recommendations", {})
            st.markdown(f"**Salary Band:** {recs.get('salary_band', 'N/A')}")
            st.markdown(f"**Top Skills:** {', '.join(recs.get('top_skills', []))}")
            
            st.divider()
            st.subheader("Hiring Outlook")
            st.markdown(f"**{brief.get('hiring_outlook', '')}**")
            st.write(brief.get("outlook_reason", ""))
            
        st.divider()
        st.subheader("Run Notes")
        st.caption(brief.get("run_notes", ""))
        
        with st.expander("View Raw JSON"):
            st.json(brief)
            
    if st.button("Start New Search", type="primary"):
        st.session_state.step = "request"
        st.rerun()
