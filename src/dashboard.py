import ast
import hashlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.association_rules import generate_association_rules, filter_strong_rules
from src.encoding import encode_transactions
from src.mining import mine_itemsets
from src.preprocessing import preprocess_transactions

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_transactions.csv"
OUTPUTS = ROOT / "outputs"

st.set_page_config(page_title="RetailIQ | Market Basket Intelligence", page_icon="🛍️", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root { --ink:#132b3a; --muted:#70828d; --line:#e6edf0; --teal:#087f8c; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#f5f8f9; color:var(--ink); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#102a3a 0%,#173c4c 100%); }
[data-testid="stSidebar"] * { color:#edf6f6 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:7px 9px; border-radius:9px; }
[data-testid="stSidebar"] [aria-checked="true"] { background:#ffffff20; }
h1,h2,h3 { font-family:'Manrope',sans-serif; color:#132b3a; letter-spacing:-.03em; }
.block-container { padding-top:2rem; max-width:1440px; }
.hero { background:linear-gradient(115deg,#123448,#0c7580); padding:27px 30px; border-radius:18px; color:white; margin-bottom:20px; box-shadow:0 12px 28px #13344418; }
.hero h1 { color:white; font-size:32px; margin:0 0 5px; }
.hero p { margin:0; color:#d9eeee; font-size:15px; }
.eyebrow { color:#9fe3da; font-weight:700; font-size:11px; letter-spacing:.15em; text-transform:uppercase; margin-bottom:8px; }
.kpi { background:white; border:1px solid var(--line); border-radius:15px; padding:17px 19px; min-height:112px; box-shadow:0 4px 18px #102c3c08; }
.kpi-label { color:var(--muted); font-size:12px; font-weight:600; }
.kpi-value { color:var(--ink); font-family:'Manrope',sans-serif; font-weight:800; font-size:27px; margin-top:8px; }
.kpi-note { color:#82939b; font-size:11px; margin-top:2px; }
.panel { background:white; border:1px solid var(--line); border-radius:15px; padding:18px 20px; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)


def parse_baskets(frame):
    if "items" not in frame.columns:
        raise ValueError("The CSV needs an 'items' column containing a list of products for each transaction.")
    parsed = []
    for value in frame["items"].dropna():
        try:
            basket = ast.literal_eval(value) if isinstance(value, str) else value
        except (ValueError, SyntaxError) as exc:
            raise ValueError("Could not read the 'items' column. Use Python-style lists such as ['milk', 'bread'].") from exc
        if not isinstance(basket, (list, tuple, set)):
            raise ValueError("Each 'items' value must be a list of products, for example ['milk', 'bread'].")
        if basket:
            parsed.append(basket)
    transactions = preprocess_transactions(parsed)
    if not transactions:
        raise ValueError("No valid non-empty transactions were found.")
    return transactions


@st.cache_data(show_spinner=False)
def load_default_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Sample data was not found at {DATA_PATH.relative_to(ROOT)}. Run python run_pipeline.py to generate it.")
    frame = pd.read_csv(DATA_PATH)
    return frame, parse_baskets(frame)


def mine_for_view(transactions, min_support=0.01, min_confidence=0.30, algorithm="fpgrowth"):
    basket_df = encode_transactions(transactions)
    itemsets = mine_itemsets(basket_df, algorithm=algorithm, min_support=min_support, max_len=3)
    rules = generate_association_rules(itemsets, min_confidence=min_confidence)
    strong = filter_strong_rules(rules, min_support=min_support, min_confidence=min_confidence, min_lift=1.0)
    if not itemsets.empty:
        itemsets = itemsets.copy()
        itemsets["items"] = itemsets["itemsets"].apply(lambda values: " · ".join(sorted(values)))
        itemsets["item_count"] = itemsets["itemsets"].apply(len)
    if not strong.empty:
        strong = strong.copy()
        for field in ("antecedents", "consequents"):
            strong[field] = strong[field].apply(frozenset)
    return basket_df, itemsets, strong


def display_rules(rules):
    frame = rules.copy()
    for field in ("antecedents", "consequents"):
        frame[field] = frame[field].apply(lambda values: " + ".join(sorted(values)) if isinstance(values, (set, frozenset)) else str(values).replace("|", " + "))
    return frame


def kpi(label, value, note):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)


def hero(section, title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">{section}</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def get_pairs(rules):
    rows = []
    for _, rule in rules.iterrows():
        left, right = rule["antecedents"], rule["consequents"]
        if len(left) == 1 and len(right) == 1:
            a, b = next(iter(left)), next(iter(right))
            rows.append({"source": a, "target": b, "lift": float(rule["lift"]), "confidence": float(rule["confidence"]), "support": float(rule["support"])})
    if not rows:
        return pd.DataFrame(columns=["source", "target", "lift", "confidence", "support"])
    return pd.DataFrame(rows).sort_values(["lift", "confidence"], ascending=False).drop_duplicates(["source", "target"]).reset_index(drop=True)


def render_overview(tx, basket_df, itemsets, rules):
    hero("Retail intelligence / overview", "See what belongs together.", "A clear view of product affinities discovered from transaction baskets.")
    products = len(basket_df.columns)
    avg_lift = rules["lift"].mean() if not rules.empty else 0
    cols = st.columns(4)
    for col, args in zip(cols, [("Transactions", f"{len(tx):,}", "Receipt-level baskets"), ("Products", f"{products:,}", "Distinct items observed"), ("Frequent combinations", f"{len(itemsets):,}", "FP-Growth · max 3 items"), ("Strong rules", f"{len(rules):,}", f"Average lift {avg_lift:.2f}")]):
        with col: kpi(*args)
    st.write("")
    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Most frequently purchased products")
        singles = itemsets[itemsets["item_count"] == 1].copy() if not itemsets.empty else pd.DataFrame()
        if not singles.empty:
            singles["product"] = singles["itemsets"].apply(lambda values: next(iter(values)))
            fig = px.bar(singles.nlargest(10, "support").sort_values("support"), x="support", y="product", orientation="h", color="support", color_continuous_scale=["#b5e4df", "#087f8c"], labels={"support":"Share of transactions", "product":""})
            fig.update_layout(height=360, coloraxis_showscale=False, margin=dict(l=4,r=10,t=15,b=0), plot_bgcolor="white", paper_bgcolor="white")
            fig.update_xaxes(tickformat=".0%", gridcolor="#edf1f3")
            st.plotly_chart(fig, width="stretch")
        else: st.info("No frequent product itemsets are available at the current threshold.")
    with right:
        st.subheader("Strongest product associations")
        if not rules.empty:
            st.dataframe(display_rules(rules.sort_values("lift", ascending=False).head(8))[ ["antecedents","consequents","support","confidence","lift"] ].style.format({"support":"{:.1%}","confidence":"{:.1%}","lift":"{:.2f}"}), hide_index=True, width="stretch")
        else: st.info("No strong association rules matched the current settings.")
        st.caption("Lift above 1 indicates the items co-occur more often than expected under independence. These are associations, not causal effects.")
    st.markdown("<div class='panel'><b>Data scope</b><br><span style='color:#70828d'>This dataset contains transaction IDs and product lists. The dashboard reports basket and association metrics only; it does not estimate revenue, customer segments, or time trends.</span></div>", unsafe_allow_html=True)


def render_recommendations(products, rules):
    hero("Explore / cross-sell", "Build a basket.", "Select products already in a basket to discover associated items, with the supporting rule metrics.")
    if not products:
        st.info("No product vocabulary is available yet."); return
    selected = st.multiselect("Products already in the basket", products, default=products[:1], help="Choose one or more products. Recommendations use association rules whose full antecedent is contained in this basket.")
    limit = st.slider("Recommendations to show", 3, 15, 8)
    rows = []
    basket = set(selected)
    for _, rule in rules.iterrows():
        if rule["antecedents"] and rule["antecedents"].issubset(basket):
            for product in rule["consequents"] - basket:
                rows.append({"product":product,"support":rule["support"],"confidence":rule["confidence"],"lift":rule["lift"],"rule":" + ".join(sorted(rule["antecedents"]))+" → "+" + ".join(sorted(rule["consequents"]))})
    if not rows:
        st.info("No matching recommendation rules for this basket. Try a different combination or lower the thresholds when you run the pipeline."); return
    recs = pd.DataFrame(rows).sort_values(["confidence","lift","support"],ascending=False).drop_duplicates("product").head(limit).reset_index(drop=True)
    recs.insert(0,"rank",range(1,len(recs)+1))
    cols=st.columns(3)
    for i,row in recs.head(3).iterrows():
        with cols[i]:
            st.markdown(f"<div class='kpi'><div class='kpi-label'>RECOMMENDATION #{i+1}</div><div class='kpi-value'>{row['product'].title()}</div><div class='kpi-note'>Confidence {row['confidence']:.0%} · Lift {row['lift']:.2f}</div></div>",unsafe_allow_html=True)
    st.subheader("Why these items?")
    st.dataframe(recs.style.format({"support":"{:.1%}","confidence":"{:.1%}","lift":"{:.2f}"}),hide_index=True,width="stretch")
    st.caption("Ranked by confidence, then lift and support. Metrics describe observed historical co-occurrence in the supplied baskets.")


def render_associations(rules):
    hero("Explore / association rules", "Inspect the rules.", "Filter and compare antecedents, consequents, support, confidence, and lift.")
    if rules.empty: st.info("No rules available for this dataset and threshold."); return
    c1,c2,c3=st.columns(3)
    min_lift=c1.slider("Minimum lift",float(1.0),float(max(1.01,rules.lift.max())),float(1.0),0.1)
    min_conf=c2.slider("Minimum confidence",0.0,1.0,0.0,0.05,format="%0.0f%%")
    search=c3.text_input("Find a product")
    filtered=rules[(rules.lift>=min_lift)&(rules.confidence>=min_conf)]
    view=display_rules(filtered)
    if search: view=view[view.antecedents.str.contains(search,case=False)|view.consequents.str.contains(search,case=False)]
    st.caption(f"Showing {len(view):,} of {len(rules):,} strong rules")
    st.dataframe(view.sort_values("lift",ascending=False).style.format({"support":"{:.1%}","confidence":"{:.1%}","lift":"{:.2f}","antecedent support":"{:.1%}","consequent support":"{:.1%}"}),hide_index=True,width="stretch",height=520)


def render_network(rules):
    hero("Explore / product network", "Map product affinities.", "Each edge links a single-product antecedent to a single-product consequent; thicker lines indicate higher lift.")
    pairs=get_pairs(rules)
    if pairs.empty: st.info("The current rules do not contain single-product pairs to draw."); return
    count=st.slider("Associations to display",1,min(60,len(pairs)),min(25,len(pairs)),1)
    edges=pairs.head(count); nodes=sorted(set(edges.source)|set(edges.target)); n=len(nodes)
    positions={name:(__import__("math").cos(2*__import__("math").pi*i/n),__import__("math").sin(2*__import__("math").pi*i/n)) for i,name in enumerate(nodes)}
    fig=go.Figure()
    max_lift=max(float(edges.lift.max()),1.0)
    for _,edge in edges.iterrows():
        x0,y0=positions[edge.source]; x1,y1=positions[edge.target]
        fig.add_trace(go.Scatter(x=[x0,x1],y=[y0,y1],mode="lines",line=dict(width=1+4*(edge.lift-1)/(max_lift-1+1e-9),color="#69aaa8"),hovertemplate=f"{edge.source} ↔ {edge.target}<br>Lift {edge.lift:.2f}<br>Confidence {edge.confidence:.1%}<extra></extra>",showlegend=False))
    fig.add_trace(go.Scatter(x=[positions[x][0] for x in nodes],y=[positions[x][1] for x in nodes],mode="markers+text",text=[x.title() for x in nodes],textposition="top center",marker=dict(size=25,color="#087f8c",line=dict(color="white",width=2)),hovertemplate="%{text}<extra>Product</extra>",showlegend=False))
    fig.update_layout(height=590,showlegend=False,plot_bgcolor="white",paper_bgcolor="white",margin=dict(l=10,r=10,t=20,b=10),xaxis=dict(visible=False),yaxis=dict(visible=False,scaleanchor="x",scaleratio=1))
    st.plotly_chart(fig,width="stretch")
    st.dataframe(edges[["source","target","support","confidence","lift"]].style.format({"support":"{:.1%}","confidence":"{:.1%}","lift":"{:.2f}"}),hide_index=True,width="stretch")


def render_algorithm_lab():
    hero("Compare / algorithm lab", "Measure the mining process.", "Compare Apriori and FP-Growth using the saved runtime and itemset benchmark results.")
    path=OUTPUTS/"algorithm_comparison.csv"
    if not path.exists(): st.info("Run python run_pipeline.py to create algorithm benchmark results."); return
    bench=pd.read_csv(path)
    if not {"Algorithm","Execution_Time","Frequent_Itemsets"}.issubset(bench.columns): st.error("The algorithm comparison file has an unexpected format."); return
    a,b=st.columns(2)
    with a:
        st.subheader("Execution time")
        fig=px.bar(bench,x="Algorithm",y="Execution_Time",color="Algorithm",color_discrete_sequence=["#087f8c","#e2a24b"],labels={"Execution_Time":"Seconds"},text_auto=".3f")
        fig.update_layout(showlegend=False,height=330,plot_bgcolor="white",paper_bgcolor="white",margin=dict(l=0,r=0,t=15,b=0)); st.plotly_chart(fig,width="stretch")
    with b:
        st.subheader("Frequent itemsets found")
        fig=px.bar(bench,x="Algorithm",y="Frequent_Itemsets",color="Algorithm",color_discrete_sequence=["#087f8c","#e2a24b"],text_auto=True)
        fig.update_layout(showlegend=False,height=330,plot_bgcolor="white",paper_bgcolor="white",margin=dict(l=0,r=0,t=15,b=0)); st.plotly_chart(fig,width="stretch")
    st.dataframe(bench.rename(columns={"Algorithm":"Algorithm","Execution_Time":"Runtime (seconds)","Frequent_Itemsets":"Frequent itemsets"}).style.format({"Runtime (seconds)":"{:.4f}"}),hide_index=True,width="stretch")
    support=OUTPUTS/"support_benchmark.csv"; size=OUTPUTS/"size_benchmark.csv"
    if support.exists():
        st.subheader("Support threshold sensitivity")
        sf=pd.read_csv(support)
        fig=px.line(sf,x="min_support",y=["apriori_sec","fpgrowth_sec"],markers=True,labels={"min_support":"Minimum support","value":"Seconds","variable":"Algorithm"},color_discrete_sequence=["#087f8c","#e2a24b"])
        fig.update_layout(height=330,plot_bgcolor="white",paper_bgcolor="white"); st.plotly_chart(fig,width="stretch")
    if size.exists():
        st.subheader("Transaction volume sensitivity")
        df=pd.read_csv(size)
        fig=px.line(df,x="receipts",y=["apriori_sec","fpgrowth_sec"],markers=True,labels={"receipts":"Transactions","value":"Seconds","variable":"Algorithm"},color_discrete_sequence=["#087f8c","#e2a24b"])
        fig.update_layout(height=330,plot_bgcolor="white",paper_bgcolor="white"); st.plotly_chart(fig,width="stretch")
    st.caption("These are single-run timings from this project's benchmark, not universal performance guarantees. Hardware, package versions, and dataset shape affect runtime.")


def render_data_explorer(frame, tx, itemsets):
    hero("Data / explorer", "Understand the input.", "Inspect receipt-level rows or upload a transaction CSV to analyze during this session.")
    c1,c2,c3=st.columns(3)
    with c1:kpi("Valid transactions",f"{len(tx):,}","Non-empty product baskets")
    with c2:kpi("Distinct products",f"{len(set(x for basket in tx for x in basket)):,}","After trimming and lowercasing")
    with c3:kpi("Average basket size",f"{sum(map(len,tx))/len(tx):.2f}","Unique products per transaction")
    st.subheader("Transaction preview")
    st.dataframe(frame.head(30),hide_index=True,width="stretch")
    st.subheader("Use another dataset")
    uploaded=st.file_uploader("Upload CSV with an 'items' column",type=["csv"],help="Each row should represent one basket, such as ['milk', 'bread']. Uploads are processed in memory for this session.")
    if uploaded is not None:
        try:
            new_frame=pd.read_csv(uploaded); new_tx=parse_baskets(new_frame)
            support=st.slider("Minimum support for this upload",0.01,0.30,0.05,0.01)
            confidence=st.slider("Minimum confidence for this upload",0.10,0.90,0.30,0.05)
            upload_id = hashlib.sha256(uploaded.getvalue()).hexdigest()
            if st.button("Analyze uploaded transactions",type="primary"):
                with st.spinner("Mining associations…"):
                    _,new_itemsets,new_rules=mine_for_view(new_tx,support,confidence)
                st.session_state["uploaded_analysis"]={"upload_id":upload_id,"support":support,"confidence":confidence,"frame":new_frame,"tx":new_tx,"itemsets":new_itemsets,"rules":new_rules}
            result=st.session_state.get("uploaded_analysis")
            if result and result["upload_id"]==upload_id and result["support"]==support and result["confidence"]==confidence:
                st.success(f"Analysis complete · {len(result['tx']):,} valid transactions · {len(result['rules']):,} strong rules")
                st.dataframe(display_rules(result["rules"]).head(20),hide_index=True,width="stretch")
        except (ValueError,pd.errors.ParserError) as exc: st.error(str(exc))


def render_reports(frame, itemsets, rules):
    hero("Share / reports", "Package the findings.", "Download the current association rules, frequent itemsets, or a concise project report.")
    rule_export=display_rules(rules)
    item_export=itemsets.drop(columns=["itemsets"],errors="ignore").copy()
    if "support" in item_export: item_export["support"] = item_export["support"].round(5)
    c1,c2=st.columns(2)
    with c1: st.download_button("Download association rules (CSV)",rule_export.to_csv(index=False).encode("utf-8"),"retailiq_association_rules.csv","text/csv",width="stretch")
    with c2: st.download_button("Download frequent itemsets (CSV)",item_export.to_csv(index=False).encode("utf-8"),"retailiq_frequent_itemsets.csv","text/csv",width="stretch")
    benchmark=OUTPUTS/"algorithm_comparison.csv"
    if benchmark.exists(): st.download_button("Download algorithm benchmark (CSV)",benchmark.read_bytes(),"retailiq_algorithm_benchmark.csv","text/csv")
    mean_confidence = rules.confidence.mean() if not rules.empty else 0
    mean_lift = rules.lift.mean() if not rules.empty else 0
    report = f"""# RetailIQ market basket analysis

## Dataset
- Transactions analyzed: {len(frame):,}
- Distinct products: {len(set(p for basket in parse_baskets(frame) for p in basket)):,}

## Association results
- Frequent itemsets: {len(itemsets):,}
- Strong association rules: {len(rules):,}
- Mean confidence: {mean_confidence:.1%}
- Mean lift: {mean_lift:.2f}

## Interpretation
Association rules summarize co-occurrence in the supplied transaction baskets. Lift above 1 indicates greater co-occurrence than expected under independence. These patterns do not establish causality or estimate revenue, customer-level behavior, or future sales.
"""
    st.download_button("Download project summary (Markdown)",report,"retailiq_analysis_summary.md","text/markdown")
    st.subheader("Preview of the report")
    st.markdown(report)


def main():
    st.sidebar.markdown("<div style='font-family:Manrope,sans-serif;font-size:22px;font-weight:800;color:white'>◈ RetailIQ</div><div style='color:#acd0d2;font-size:12px;margin:3px 0 20px'>MARKET BASKET INTELLIGENCE</div>",unsafe_allow_html=True)
    try: frame,tx=load_default_data()
    except (FileNotFoundError,ValueError,pd.errors.ParserError) as exc:
        st.error(str(exc)); st.info("Check that the project data folder is present, or restore the original data from the backup archive."); st.stop()
    _,itemsets,rules=mine_for_view(tx,0.01,0.30)
    products=sorted(set(product for basket in tx for product in basket))
    page=st.sidebar.radio("WORKSPACE",["Overview","Recommendations","Association rules","Product network","Algorithm lab","Data explorer","Reports"],label_visibility="visible")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"{len(tx):,} transactions · {len(products)} products")
    st.sidebar.caption("Model: FP-Growth · min support 1% · max itemset size 3")
    st.sidebar.markdown("---")
    st.sidebar.caption("Association patterns support exploration; they are not causal or revenue forecasts.")
    if page=="Overview":render_overview(tx,encode_transactions(tx),itemsets,rules)
    elif page=="Recommendations":render_recommendations(products,rules)
    elif page=="Association rules":render_associations(rules)
    elif page=="Product network":render_network(rules)
    elif page=="Algorithm lab":render_algorithm_lab()
    elif page=="Data explorer":render_data_explorer(frame,tx,itemsets)
    elif page=="Reports":render_reports(frame,itemsets,rules)
    st.markdown("---")
    st.caption("RetailIQ · Market Basket & Cross-Sell Recommendation Engine · Built with Streamlit, Plotly and mlxtend")


if __name__ == "__main__":
    main()




