"""Urban Company AI Discovery Engine — Streamlit app.

Run locally:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import collect
import engine

st.set_page_config(page_title="UC discovery engine", page_icon=":material/travel_explore:", layout="wide")
st.title("Urban Company AI Discovery Engine")
st.markdown("##### Why do some customers book another service within 90 days, and others don't?")
st.caption("Analyses public reviews and comments with AI · Independent student project, not affiliated with Urban Company")


@st.cache_data(ttl=600)
def load(version=None):
    reviews = engine.load_reviews()
    df = engine.joined(reviews, engine.load_analysis())
    return reviews, df


def data_version():
    """Changes whenever the data files change, so the cache refreshes automatically."""
    return tuple(f.stat().st_mtime if f.exists() else 0 for f in (engine.REVIEWS_PATH, engine.ANALYSIS_PATH))


reviews, df = load(data_version())
pct = st.column_config.NumberColumn(format="percent")

with st.container(horizontal=True, vertical_alignment="center"):
    last = reviews.fetched_at.max() if "fetched_at" in reviews and len(reviews) else "never"
    st.caption(f"Data last fetched: **{last}** · {len(reviews)} reviews collected · {len(df)} analysed. "
               "Refreshes automatically every day.")
    if st.button("Fetch latest", icon=":material/refresh:", key="refresh"):
        with st.status("Fetching new reviews…", expanded=True) as status:
            new = collect.update(log=st.write)
            status.update(label="Analysing new reviews…")
            try:
                analysed = engine.run_all(limit=60, log=st.write)
            except RuntimeError as e:
                st.write(str(e))
                analysed = 0
            status.update(label=f"Added {new} new reviews, analysed {analysed}.", state="complete")
        load.clear()
        st.rerun()

view = st.segmented_control(
    "View", ["Summary", "Findings", "Evidence", "Try it", "Add reviews", "Validation", "How it works"],
    default="Summary", key="view", label_visibility="collapsed",
)

VIEW_HEADINGS = {
    "Summary": ("Summary", "Returners vs non-returners, the main opportunity area, the target segment and the major issue"),
    "Findings": ("Detailed findings", "Every theme compared across sources, categories, ratings and customer groups"),
    "Evidence": ("Evidence", "The customer quotes behind every number, linked to the original post"),
    "Try it": ("Try it", "Paste any review and see how the engine analyses it"),
    "Add reviews": ("Add reviews", "Add Reddit, Trustpilot or forum excerpts collected by hand"),
    "Validation": ("Validation", "How often the engine agrees with hand labels, and where it fails"),
    "How it works": ("How it works", "Data sources, method and how the engine handles bias"),
}
if view:
    heading, description = VIEW_HEADINGS[view]
    st.header(heading, divider="gray")
    st.caption(description)

if df.empty and view in ("Summary", "Findings", "Evidence", "Validation"):
    st.info("No analysed reviews yet. Run `python engine.py` with an LLM_API_KEY set.")
    st.stop()

# ----------------------------------------------------------------------------------------
if view == "Summary":
    rel = df[df.relevant]
    ranking = engine.opportunity_ranking(df)
    top = ranking.iloc[0]
    segments = engine.segment_profile(df, top.theme)
    seg = segments.iloc[0] if len(segments) else None

    st.subheader("What the engine concludes")
    with st.container(horizontal=True):
        st.metric("Main opportunity area", top.theme, border=True,
                  help=f"{top.description}. Highest opportunity score: most common among non-returners, addressable from the customer side.")
        st.metric("Non-returners vs returners mentioning it",
                  f"{top.share_non_returners:.0%} vs {top.share_returners:.0%}", border=True)
        if seg is not None:
            st.metric("Candidate target segment", seg.category, border=True,
                      help=f"{seg.theme_share:.0%} of {seg.category} reviews mention {top.theme}; "
                           f"{seg.non_returner_share:.0%} are non-returners.")
        st.metric("Reviews behind this", f"{len(rel):,}", border=True)
    st.caption("These are hypotheses from public reviews, to be validated in user interviews. "
               "Silent non-returners never post, and here 'non-returner' overlaps heavily with 1–2★ reviews.")

    st.subheader("Returners vs non-returners: what each group talks about")
    compare = ranking.set_index("theme")[["share_non_returners", "share_returners"]].rename(
        columns={"share_non_returners": "non-returners", "share_returners": "returners"})
    compare = compare.loc[(compare["non-returners"] - compare["returners"]).sort_values().index]
    st.bar_chart(compare * 100, horizontal=True, stack=False, x_label="% of reviews in group", y_label="",
                 alt="Theme share among returners vs non-returners")
    left, right = st.columns(2)
    gap = (compare["non-returners"] - compare["returners"])
    with left:
        st.markdown("**Pushes people away** (more common among non-returners)")
        for theme, g in gap.sort_values(ascending=False).head(4).items():
            st.markdown(f"- **{theme}**: +{g * 100:.0f} pts. {engine.THEMES[theme][0]}")
    with right:
        st.markdown("**Keeps people coming back** (more common among returners)")
        for theme, g in gap.sort_values().head(3).items():
            st.markdown(f"- **{theme}**: {g * 100:.0f} pts. {engine.THEMES[theme][0]}")

    st.subheader("Opportunity ranking")
    st.dataframe(
        ranking[["theme", "score", "share_balanced", "share_non_returners", "share_returners", "gap",
                 "customer_side_lever", "reviews"]],
        hide_index=True, alt="Opportunity ranking",
        column_config={"score": st.column_config.ProgressColumn("score", min_value=0, max_value=100, format="%d"),
                       "share_balanced": pct, "share_non_returners": pct, "share_returners": pct, "gap": pct})
    st.caption("Score = reach (star-balanced share) × separation (non-returner share − returner share) × "
               "addressability (1 customer-side fix allowed, 0.5 partly, 0 excluded such as pricing). Scaled to 100.")

    left, right = st.columns(2)
    with left:
        st.subheader(f"Where {top.theme} hits hardest")
        st.dataframe(segments, hide_index=True, alt="Segments for the top theme",
                     column_config={"theme_share": pct, "non_returner_share": pct, "returner_share": pct})
        st.caption(f"Categories with at least {engine.MIN_SEGMENT} reviews.")
    with right:
        st.subheader("Where non-returners go instead")
        alts = engine.alternatives_by_group(df)
        if alts.empty:
            st.write("No alternatives mentioned.")
        else:
            st.dataframe(alts, alt="Alternatives mentioned by group")

    st.subheader("The major issue, in customers' words")
    for q in engine.top_quotes(df, top.theme).to_dict("records")[:6]:
        st.markdown(f"> {q['quote']}  \n> — {q['source']}, {q['category']}"
                    + (f", {int(q['rating'])}★" if pd.notna(q["rating"]) else ""))

    st.subheader("AI-written brief")
    if engine.SUMMARY_PATH.exists():
        st.markdown(engine.SUMMARY_PATH.read_text(encoding="utf-8"))
    else:
        st.info("No brief generated yet.")
    if st.button("Generate brief from current data", icon=":material/auto_awesome:", key="synth"):
        try:
            with st.spinner("Writing brief…"):
                engine.synthesize(engine.make_client(), df)
            st.rerun()
        except Exception as e:
            st.error(f"Could not generate the brief ({type(e).__name__}). Try again in a minute.")

# ----------------------------------------------------------------------------------------
elif view == "Findings":
    rel = df[df.relevant]
    with st.container(horizontal=True):
        st.metric("Reviews analysed", len(df), border=True)
        st.metric("Relevant", len(rel), border=True)
        st.metric("Sources", rel.source.nunique(), border=True)
        st.metric("Stated returners", int((rel.group == "returner").sum()), border=True)
        st.metric("Stated non-returners", int((rel.group == "non-returner").sum()), border=True)

    st.subheader("Coverage by source")
    analysed_ids = set(df.id)
    coverage = (reviews.assign(analysed=reviews.id.isin(analysed_ids))
                .groupby("source").agg(collected=("id", "size"), analysed=("analysed", "sum")))
    coverage["relevant"] = rel.groupby("source").size().reindex(coverage.index).fillna(0).astype(int)
    st.dataframe(coverage.sort_values("collected", ascending=False), alt="Collected and analysed items per source")
    if (coverage.analysed < coverage.collected).any():
        st.caption("Some sources are still waiting for analysis; they appear in the findings once analysed.")

    st.subheader("Opportunity areas")
    table = engine.theme_table(df)
    st.dataframe(
        table, hide_index=True, alt="Theme comparison",
        column_config={
            "share_balanced": pct, "share_non_returners": pct, "share_returners": pct, "share_raw": pct,
            "reviews": st.column_config.NumberColumn("reviews"),
        },
    )
    st.caption(
        "**share_balanced**: share of reviews mentioning the theme, with every star rating (1–5★) weighted "
        "equally so the pile of 1★ and 5★ reviews doesn't dominate. **share_raw**: unweighted share; the gap "
        "shows how much negative-review bias would distort a theme. **non-returners vs returners**: themes far more common "
        "among people who say they stopped/won't return point to what separates the two groups. "
        "**customer_side_lever**: whether the brief's constraints allow a customer-side fix."
    )

    st.subheader("How themes differ by segment")
    by = st.segmented_control("Compare by", ["category", "rating_band", "source", "group"], default="category", key="by")
    if by:
        segment_table = engine.breakdown(df, by)
        st.dataframe(segment_table, alt=f"Theme share by {by}",
                     column_config={c: pct for c in segment_table.columns})
        st.caption("Cells are share of reviews in that segment mentioning the theme. Segments with n < 20 are anecdotal.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Alternatives customers mention")
        alts = pd.DataFrame([a for row in rel.alternatives for a in row], columns=["type", "quote"])
        if alts.empty:
            st.write("None mentioned.")
        else:
            st.dataframe(alts.type.value_counts().rename("reviews"), alt="Alternatives mentioned")
    with col2:
        st.subheader("What triggers a need")
        triggers = pd.DataFrame([t for t in rel.need_trigger if t], columns=["summary", "quote"])
        if triggers.empty:
            st.write("None mentioned.")
        else:
            st.dataframe(triggers, hide_index=True, alt="Need triggers")

# ----------------------------------------------------------------------------------------
elif view == "Evidence":
    st.subheader("Every finding traces back to a quote")
    m = engine.mentions(df)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        theme = st.selectbox("Theme", list(engine.THEMES), key="ev_theme")
        kind = st.segmented_control("Type", ["barrier", "enabler"], selection_mode="multi",
                                    default=["barrier", "enabler"], key="ev_type")
        group = st.segmented_control("Group", ["returner", "non-returner", "unknown"], selection_mode="multi",
                                     default=["returner", "non-returner", "unknown"], key="ev_group")
        sources = st.multiselect("Source", sorted(m.source.unique()), key="ev_source",
                                 placeholder="All sources")
    st.caption(engine.THEMES[theme][0])
    sel = m[(m.theme == theme) & m.type.isin(kind or []) & m.group.isin(group or [])
            & (m.source.isin(sources) if sources else True)]
    st.write(f"{sel.id.nunique()} reviews")
    st.dataframe(
        sel[["quote", "type", "rating", "category", "group", "source", "text", "url"]],
        hide_index=True, alt="Supporting quotes",
        column_config={"url": st.column_config.LinkColumn("source link", display_text="open"),
                       "text": st.column_config.TextColumn("full review", width="large")},
    )

# ----------------------------------------------------------------------------------------
elif view == "Try it":
    st.subheader("Analyse any review or comment")
    st.write("Paste a public review, Reddit comment or YouTube comment about booking a home service.")
    with st.form("try"):
        text = st.text_area("Review text", height=150,
                            placeholder="e.g. Got my AC serviced before summer. Worked fine for a week, then it "
                                        "started leaking again. Couldn't reach anyone, so I called our local guy.")
        submitted = st.form_submit_button("Analyse", type="primary")
    if submitted and text.strip():
        try:
            with st.spinner("Analysing…"):
                result = engine.analyze(engine.make_client(), [{"id": "live", "text": text}]).get("live")
        except Exception as e:
            st.error(f"Analysis failed ({type(e).__name__}). The API key may be missing or rate-limited — try again in a minute.")
            result = None
        if result:
            with st.container(horizontal=True):
                st.metric("Category", result["category"], border=True)
                st.metric("Repeat signal", result["repeat_signal"], border=True)
                st.metric("Quotes rejected", result["dropped_quotes"], border=True)
            st.dataframe(pd.DataFrame(result["themes"], columns=["theme", "type", "quote"]),
                         hide_index=True, alt="Themes found")
            if result["alternatives"]:
                st.dataframe(pd.DataFrame(result["alternatives"]), hide_index=True, alt="Alternatives")
            if result["need_trigger"]:
                st.write(f"**Need trigger:** {result['need_trigger']['summary']} — “{result['need_trigger']['quote']}”")
            with st.expander("Raw model output (before quote verification)"):
                st.json(result["raw"])

# ----------------------------------------------------------------------------------------
elif view == "Add reviews":
    st.subheader("Add Reddit, Trustpilot or forum excerpts")
    st.write("Reddit and Trustpilot block automated collection, so excerpts are added by hand: read the public "
             "page in your browser, paste relevant comments and the link. They are analysed straight away.")
    with st.form("add", clear_on_submit=True):
        with st.container(horizontal=True):
            source = st.selectbox("Source", ["reddit", "trustpilot", "consumer_forum", "twitter_x", "other"], key="add_source")
            rating = st.selectbox("Star rating (Trustpilot only)", [None, 1, 2, 3, 4, 5],
                                  format_func=lambda x: "none" if x is None else f"{x}★", key="add_rating")
            date = st.text_input("Post date (optional)", placeholder="2026-11-20", key="add_date")
        url = st.text_input("Link to the post or thread", placeholder="https://www.reddit.com/r/bangalore/comments/…", key="add_url")
        text = st.text_area("Excerpt(s): separate several comments from the same thread with a blank line", height=200, key="add_text")
        add = st.form_submit_button("Add and analyse", type="primary")
    if add:
        texts = [t for t in text.split("\n\n") if t.strip()]
        if not url.startswith("http") or not texts:
            st.error("Add a link starting with http and at least one excerpt.")
        else:
            ids = collect.add_manual(source, url, texts, date, rating)
            if not ids:
                st.warning("Nothing new added (excerpts under 40 characters or already in the dataset).")
            else:
                try:
                    with st.spinner(f"Analysing {len(ids)} excerpt(s)…"):
                        engine.run_all(ids=set(ids), pause=0, log=lambda *_: None)
                    st.success(f"Added and analysed {len(ids)} excerpt(s).")
                except Exception as e:
                    st.warning(f"Saved {len(ids)} excerpt(s); analysis will run later ({type(e).__name__}).")
                load.clear()
    manual = reviews[~reviews.source.isin(["play_store", "app_store", "youtube"])]
    st.caption(f"{len(manual)} hand-collected excerpts so far")
    st.dataframe(manual[["source", "date", "text", "url"]], hide_index=True, alt="Hand-collected excerpts",
                 column_config={"url": st.column_config.LinkColumn("link", display_text="open")})

# ----------------------------------------------------------------------------------------
elif view == "Validation":
    st.subheader("Golden set: engine vs. hand labels")
    if not engine.GOLDEN_PATH.exists():
        st.info("No golden set yet. Label `data/golden_to_label.csv` by hand and save it as `data/golden.csv`.")
    else:
        summary, detail = engine.evaluate_golden(df, pd.read_csv(engine.GOLDEN_PATH, dtype={"id": str}))
        if not summary:
            st.warning("No labelled rows matched analysed reviews.")
        else:
            with st.container(horizontal=True):
                st.metric("Items", summary["items"], border=True)
                st.metric("Theme precision", f"{summary['theme_precision']:.0%}", border=True)
                st.metric("Theme recall", f"{summary['theme_recall']:.0%}", border=True)
                st.metric("Repeat-signal agreement", f"{summary['repeat_signal_agreement']:.0%}", border=True)
                st.metric("Category agreement", f"{summary['category_agreement']:.0%}", border=True)
            only_misses = st.toggle("Show only disagreements", value=True)
            shown = detail[~(detail.themes_match & detail.repeat_match & detail.category_match)] if only_misses else detail
            st.dataframe(shown, hide_index=True, alt="Golden set comparison")

    st.subheader("Quote verification")
    st.metric("Model quotes rejected as not found in the review", int(df.dropped_quotes.sum()), border=True)
    st.caption("Any theme, alternative or trigger whose quote is not in the original text is dropped before counting.")

# ----------------------------------------------------------------------------------------
else:
    st.subheader("How it works")
    st.markdown("""
1. **Collect** public data only: Google Play and App Store reviews (public endpoints), YouTube comments
   (official API), plus hand-collected Trustpilot, consumer-forum and Reddit excerpts. No logged-in Urban Company pages or app scraping.
2. **Refresh** automatically every day: only new, unseen reviews are fetched and analysed.
3. **Analyse** each review with an LLM against a fixed codebook of 10 themes. It also tags service category,
   a repeat signal (returned / will return / won't return / stopped / unknown), alternatives used
   (local provider, neighbour/family, WhatsApp, other app, DIY) and what triggered the need.
4. **Verify** every tag: the model must give a verbatim quote, and tags whose quote isn't in the review are dropped.
5. **Compare** themes across returners vs non-returners, categories, ratings and sources, and flag whether
   each theme can be addressed from the customer side under the brief's constraints.
6. **Validate** against a hand-labelled golden set of ~20 reviews.
""")
    st.subheader("Handling the two biases")
    st.markdown("""
- **Negative-review bias.** Public reviews over-represent bad experiences. The engine weights every star rating
  equally and shows theme shares both ways (balanced vs. raw), so you can see what the bias does to each theme.
- **Silent non-returners.** Customers who simply never came back leave no review. Public data cannot see them,
  so the engine treats its output as *hypotheses*. They are tested in user interviews that deliberately include
  people who did not book again, including those who had nothing go wrong.
- A stated "won't return" is an intention, not a measured 90-day outcome; no review proves the metric.
""")
    st.subheader("What was collected")
    with st.container(horizontal=True):
        st.bar_chart(reviews.source.value_counts(), horizontal=True, x_label="Reviews", y_label="",
                     alt="Collected items by source")
        st.bar_chart(reviews.rating.dropna().astype(int).value_counts().sort_index(), x_label="Star rating",
                     y_label="Reviews", alt="Star rating distribution of collected reviews")
    st.caption("The U-shaped star distribution is the negative (and positive) review bias the weighting corrects for.")
