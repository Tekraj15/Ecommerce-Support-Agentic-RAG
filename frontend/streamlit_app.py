import os
import re
import time
import uuid

import requests
import streamlit as st

# API configuration (environment variables; defaults suit a local run)
FLASK_API_BASE_URL = os.getenv("FLASK_API_URL", "http://localhost:5000/api").rstrip("/")
RASA_ENDPOINT = os.getenv("RASA_ENDPOINT", "http://localhost:5005/webhooks/rest/webhook")
AGENT_API_URL = os.getenv("AGENT_API_URL", "http://localhost:8000").rstrip("/")
CHAT_BACKEND = os.getenv("CHAT_BACKEND", "rasa").lower()  # "rasa" until the Phase 4 cutover, or "agent"
AUTH_MODE = os.getenv("AGENT_AUTH_MODE", "dev").lower()    # must match the agent: "dev" or "jwt"
TIMEOUT_S = 30

# Mock customers from api/utils/mock_data.py. Dev-mode identity only (AGENT_AUTH_MODE=dev).
DEV_CUSTOMERS = {
    "Not signed in": None,
    "Alice (ORD-1001)": "alice@example.com",
    "Bob (ORD-1002)": "bob@example.com",
    "Carl (ORD-1003)": "carl@example.com",
}

st.set_page_config(
    page_title="E-Commerce AI Support",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stButton>button {
        border-radius: 20px;
        padding: 8px 20px;
        background: #2563eb;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# Session state
st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("thread_id", None)
st.session_state.setdefault("customer", None)
st.session_state.setdefault("pending_options", [])  # choices offered by the agent's last question

st.title("🛒 Smart E-Commerce Support Agent")
st.markdown("---")

with st.sidebar:
    st.header("Navigation")
    action = st.radio(
        "Select Service:",
        ["AI Assistant Chat", "Order Tracking", "Product Availability"],
        index=0
    )

    st.markdown("---")
    label = st.selectbox("Signed in as (demo customers)", list(DEV_CUSTOMERS), index=1)
    customer = DEV_CUSTOMERS[label]
    if customer != st.session_state.customer:
        # Conversations belong to one customer: switching identity starts a new one.
        st.session_state.customer = customer
        st.session_state.thread_id = None
        st.session_state.chat_history = []
        st.session_state.pending_options = []
    st.caption(f"Chat backend: **{CHAT_BACKEND}**")
    if st.button("New conversation"):
        st.session_state.thread_id = None
        st.session_state.chat_history = []
        st.session_state.pending_options = []

    st.markdown("---")
    st.markdown("**Need Help?**")
    st.markdown("📞 Contact Support: support@ecom.ai")
    st.markdown("📧 Email: contact@ecom.ai")


def agent_identity_headers() -> dict:
    """How the agent learns who the customer is. In jwt mode this demo UI acts as the store's sign-in
    system: it signs a short-lived token server-side (the secret never reaches the browser)."""
    customer = st.session_state.customer
    if not customer:
        return {}
    if AUTH_MODE == "jwt":
        import jwt

        now = int(time.time())
        claims = {"sub": customer, "iat": now, "exp": now + 900}
        if os.getenv("AGENT_JWT_ISSUER"):
            claims["iss"] = os.environ["AGENT_JWT_ISSUER"]
        if os.getenv("AGENT_JWT_AUDIENCE"):
            claims["aud"] = os.environ["AGENT_JWT_AUDIENCE"]
        token = jwt.encode(claims, os.environ["AGENT_JWT_SECRET"], algorithm="HS256")
        return {"Authorization": f"Bearer {token}"}
    return {"X-Customer-Email": customer}


def identity_headers() -> dict:
    """The business API (an internal service) trusts the customer header from its callers."""
    return {"X-Customer-Email": st.session_state.customer} if st.session_state.customer else {}


def handle_api_call(endpoint, method="GET", params=None, headers=None):
    try:
        with st.spinner("Processing..."):
            if method == "GET":
                response = requests.get(endpoint, headers=headers, timeout=TIMEOUT_S)
            else:
                response = requests.post(endpoint, json=params, headers=headers, timeout=TIMEOUT_S)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None


def _agent_reply(result) -> str:
    if not result:
        st.session_state.pending_options = []
        return "Sorry, I'm having trouble connecting to the service."
    st.session_state.thread_id = result.get("thread_id")
    st.session_state.pending_options = (result.get("interrupt") or {}).get("options", [])
    return result.get("reply") or result.get("error") or "Sorry, I didn't get a reply."


def ask_agent(message: str) -> str:
    body = {"message": message}
    if st.session_state.thread_id:
        body["thread_id"] = st.session_state.thread_id
    return _agent_reply(handle_api_call(f"{AGENT_API_URL}/v1/chat", method="POST", params=body,
                                        headers=agent_identity_headers()))


def choose_option(option: dict) -> str:
    """Answer the agent's pending question with a button's structured value."""
    value = option["value"]
    if isinstance(value, dict):
        value = {**value, "label": option["label"]}  # the label is what the history shows
    return _agent_reply(handle_api_call(f"{AGENT_API_URL}/v1/threads/{st.session_state.thread_id}/resume",
                                        method="POST", params={"value": value}, headers=agent_identity_headers()))


def ask_rasa(message: str) -> str:
    sender = st.session_state.thread_id or uuid.uuid4().hex
    st.session_state.thread_id = sender
    result = handle_api_call(RASA_ENDPOINT, method="POST", params={"sender": sender, "message": message})
    if not result:
        return "Sorry, I'm having trouble connecting to the service."
    return "\n\n".join(m.get("text", "") for m in result if m.get("text")) or "I didn't understand that."


if action == "AI Assistant Chat":
    st.subheader("💬 AI Support Assistant")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    options = st.session_state.pending_options if CHAT_BACKEND == "agent" else []
    if options:
        cols = st.columns(len(options))
        chosen = next((opt for i, opt in enumerate(options)
                       if cols[i].button(opt["label"], key=f"option-{len(st.session_state.chat_history)}-{i}")), None)
        if chosen:
            st.session_state.chat_history.append({"role": "user", "content": chosen["label"]})
            st.session_state.chat_history.append({"role": "assistant", "content": choose_option(chosen)})
            st.rerun()

    if prompt := st.chat_input("How can I help you today?"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        reply = ask_agent(prompt) if CHAT_BACKEND == "agent" else ask_rasa(prompt)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()  # redraw so the reply and any offered choices (buttons) render from state

elif action == "Order Tracking":
    st.subheader("📦 Real-Time Order Tracking")

    with st.form("order_tracking_form"):
        order_id = st.text_input("Order ID:", placeholder="e.g. ORD-1001", max_chars=20)

        if st.form_submit_button("Track Order", use_container_width=True):
            order_id = order_id.strip().upper()
            if not re.fullmatch(r"ORD-\d+", order_id):
                st.error("Please enter an order ID like ORD-1001")
            else:
                result = handle_api_call(f"{FLASK_API_BASE_URL}/orders/{order_id}", headers=identity_headers())
                status = (result or {}).get("status") or {}
                if result and status.get("status") not in (None, "Not found"):
                    with st.expander("Order Details", expanded=True):
                        cols = st.columns(3)
                        cols[0].metric("Order Status", status.get("status"))
                        cols[1].metric("Estimated Delivery", status.get("eta") or "N/A")
                        cols[2].metric("Product", status.get("product_id") or "N/A")
                elif result:
                    st.warning(f"No order {order_id} found for this account.")

elif action == "Product Availability":
    st.subheader("📊 Product Stock Checker")

    with st.form("stock_check_form"):
        product_name = st.text_input("Product Name:", placeholder="e.g. Laptop Pro", key="product_input")

        if st.form_submit_button("Check Availability", use_container_width=True):
            if not product_name.strip():
                st.error("Please enter a product name")
            else:
                result = handle_api_call(f"{FLASK_API_BASE_URL}/products/{product_name.strip()}/stock")
                info = (result or {}).get("stock") or {}
                if isinstance(info.get("stock"), int):
                    cols = st.columns(3)
                    cols[0].metric("Product", info.get("product_name") or product_name)
                    cols[1].metric("Available Stock", info["stock"])
                    cols[2].metric("Restock ETA", info.get("restock_date") or "N/A")
                    st.progress(min(info["stock"] / 100, 1.0))
                elif result:
                    st.warning(f"No product matching \"{product_name}\" found.")
