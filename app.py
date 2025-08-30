import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from dateutil.relativedelta import relativedelta
from datetime import date

# ---------- SETTINGS ----------
APP_TITLE = "Personal Finance Chatbot (Hackathon MVP)"
USE_HF_NLP = False  # True chesthe small HF model use avutundi (net + time kavali)
HF_MODEL = "bert-large-uncased-whole-word-masking-finetuned-squad"

# lazy import for optional NLP
qa_pipeline = None
def load_hf():
    global qa_pipeline
    if qa_pipeline is None:
        from transformers import pipeline
        qa_pipeline = pipeline("question-answering", model=HF_MODEL)

# ---------- UTILITIES ----------
@st.cache_data
def category_defaults(user_type: str):
    if user_type == "Student":
        return {
            "Income": 8000,
            "Food": 2500, "Transport": 1200, "Mobile/Internet": 500,
            "Entertainment": 800, "Other": 700
        }
    else:
        return {
            "Income": 40000,
            "Rent": 12000, "Groceries": 6000, "Transport": 2500,
            "Utilities": 2000, "EMI/Loans": 5000, "Insurance": 1500,
            "Entertainment": 2000, "Other": 2000
        }

def calc_summary(entries: dict):
    income = float(entries.get("Income", 0))
    expense_total = sum(v for k, v in entries.items() if k != "Income")
    savings = max(income - expense_total, 0)
    save_pct = (savings / income * 100) if income else 0
    exp_pct = (expense_total / income * 100) if income else 0
    return income, expense_total, savings, save_pct, exp_pct

def rule_based_tips(user_type, income, expense_total, savings, save_pct, exp_pct):
    tips = []
    # Core rules
    if save_pct < 20:
        tips.append("Try to save at least *20%* of your income. Start with 5–10% this month and scale.")
    if exp_pct > 70:
        tips.append("Expenses >70% of income. Cut 5–10% in 1–2 big categories first.")
    if user_type == "Student":
        tips.append("Track daily spends (food/travel). Use UPI passbook weekly, set ₹50–₹100/day buffer.")
        tips.append("Build a mini emergency fund of *₹3,000–₹5,000* for sudden college/health costs.")
    else:
        tips.append("Aim for *50-30-20* rule (Needs-Wants-Savings). Move savings on payday via auto-transfer.")
        tips.append("Create a *3–6 months* emergency fund. Start SIPs for long-term goals.")
        tips.append("For tax saving (80C): PPF/ELSS/EPF; consider *NPS (80CCD(1B))* for extra ₹50k deduction.")
    # Micro suggestions by category weights
    return tips

def generate_faq_answer(q, user_type):
    ql = q.lower()
    # Quick intents
    if "save" in ql or "savings" in ql:
        return "General thumb rule: *save 20%* of income. Put it in a separate account on payday (auto-transfer)."
    if "tax" in ql:
        return "Basic idea: Use *80C* (PPF/ELSS/EPF up to ₹1.5L) + *80D* (health insurance) + *NPS 80CCD(1B)* (₹50k extra)."
    if "invest" in ql or "sip" in ql:
        return "Start with *SIP* in diversified index/flexi-cap funds for long term (≥5 years). Keep emergency fund first."
    if "budget" in ql:
        return "Follow *50-30-20* rule. Track spends weekly and cap ‘Wants’ at 30%."
    if "student" in ql and "money" in ql:
        return "Student tip: Split pocket money into weekly envelopes, avoid daily small online orders, cook/hostel mess optimally."
    if "professional" in ql and "money" in ql:
        return "Professional tip: Automate SIP + EPF; review insurance (term + health) before investing in high-risk assets."
    return None

def hf_answer(q):
    # tiny demo QA over a short context
    ctx = (
        "To save tax in India you can use Section 80C instruments like PPF, ELSS and EPF up to 1.5 lakh. "
        "You can also use Section 80D for health insurance premiums and NPS under 80CCD(1B) for an extra 50,000 deduction. "
        "A common budgeting rule is the 50-30-20 rule where 50 percent goes to needs, 30 percent to wants, and 20 percent to savings."
    )
    load_hf()
    out = qa_pipeline(question=q, context=ctx)
    return out["answer"]

# ---------- UI ----------
st.set_page_config(page_title=APP_TITLE, page_icon="💬", layout="wide")
st.title(APP_TITLE)
st.caption("Python · Streamlit · Rule-based guidance · (Optional) HuggingFace NLP")

# Sidebar: profile
with st.sidebar:
    st.header("User Profile")
    user_type = st.selectbox("I am a…", ["Student", "Professional"])
    months_plan = st.slider("Plan horizon (months)", 1, 12, 3)
    st.divider()
    st.write("💡 Toggle optional NLP (needs model download)")
    use_nlp = st.toggle("Use HuggingFace QA", value=False and USE_HF_NLP)

# Budget input
st.subheader("1) Enter Monthly Budget")
defaults = category_defaults(user_type)
cols = st.columns(2)
entries = {}
for i, (k, v) in enumerate(defaults.items()):
    with cols[i % 2]:
        entries[k] = st.number_input(k, min_value=0.0, value=float(v), step=500.0, format="%.0f")

income, expense_total, savings, save_pct, exp_pct = calc_summary(entries)

# Summary cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Income (₹)", f"{income:,.0f}")
c2.metric("Expenses (₹)", f"{expense_total:,.0f}")
c3.metric("Savings (₹)", f"{savings:,.0f}")
c4.metric("Savings %", f"{save_pct:.1f}%")

# Chart
st.subheader("2) Budget Breakdown")
if income > 0:
    df = pd.DataFrame(
        {"Category": [k for k in entries if k != "Income"],
         "Amount": [entries[k] for k in entries if k != "Income"]}
    )
    fig = plt.figure()
    plt.pie(df["Amount"], labels=df["Category"], autopct="%1.0f%%")
    plt.title("Expense Split")
    st.pyplot(fig)

# Plan projection
st.subheader("3) Savings Projection")
if savings > 0:
    future_date = date.today() + relativedelta(months=months_plan)
    st.write(
        f"If you continue saving *₹{savings:,.0f}/month, by **{future_date.strftime('%b %Y')}* "
        f"you could have *₹{(savings*months_plan):,.0f}* (without returns)."
    )
else:
    st.info("No savings left. Let's trim 5–10% from top expense categories first.")

# Suggestions
st.subheader("4) Personalized Suggestions")
for tip in rule_based_tips(user_type, income, expense_total, savings, save_pct, exp_pct):
    st.write("• " + tip)

st.divider()

# Chatbot
st.subheader("5) Chat with the Bot")
if "chat" not in st.session_state:
    st.session_state.chat = []

for role, msg in st.session_state.chat:
    st.chat_message(role).markdown(msg)

prompt = st.chat_input("Ask about savings, taxes, investments, budgeting…")
if prompt:
    st.session_state.chat.append(("user", prompt))
    st.chat_message("user").markdown(prompt)

    # 1) quick rule/FAQ
    ans = generate_faq_answer(prompt, user_type)
    # 2) optional HF fallback
    if ans is None and use_nlp:
        try:
            ans = hf_answer(prompt)
        except Exception as e:
            ans = "NLP model not available right now. Using rule-based tips."

    # 3) final fallback
    if ans is None:
        ans = "Here’s a general tip: follow *50-30-20* rule and automate a fixed monthly saving on payday."

    st.session_state.chat.append(("assistant", ans))
    st.chat_message("assistant").markdown(ans)

st.caption("⚙ Future scope: IBM Watson Assistant integration, voice I/O, bank SMS parsers, investment risk profiling.")